from __future__ import annotations

import csv
import difflib
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ...config.constants import (
    REPEATED_RUN_PYTHON_ABORT_COUNT,
    RUN_PYTHON_CODE_CHAR_LIMIT,
    RUN_PYTHON_CODE_LINE_CHAR_LIMIT,
    RUN_PYTHON_CODE_LINE_LIMIT,
    RUN_PYTHON_FAILURE_ABORT_COUNT,
    RUN_PYTHON_STREAM_CHAR_LIMIT,
)
from ...core.paths import PACKAGE_DIR
from ...core.text import fenced_text
from ...memory.execution_history import ExecutionHistoryStore, record_code_execution
from ..deps import AgentDeps

_ARTIFACT_RETURN_LIMIT = 4
_ARTIFACT_SCAN_LIMIT = 12
_ARTIFACT_FIELD_LIMIT = 12
_INTERNAL_ARTIFACT_DIRS = {"attempt_state", "execution_history", "reviews", "semantic_memory"}


class RepeatedRunPythonAbort(RuntimeError):
    """同一の分析コードを繰り返す attempt を中断する。"""


def run_python(
    deps: AgentDeps,
    *,
    title: str,
    intent: str,
    code: str,
    phase: str = "analysis",
) -> dict[str, Any]:
    work_dir = deps.resolved_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)
    if phase == "analysis":
        repeated_code_count = _consecutive_same_code_count(deps, code) + 1
        if repeated_code_count >= 2:
            attempt_abort = repeated_code_count >= REPEATED_RUN_PYTHON_ABORT_COUNT
            previous_result = _previous_executed_result_for_same_code(deps, code)
            repeated_stdout = _format_previous_run_python_result(previous_result)
            result: dict[str, Any] = {
                "kind": "warning",
                "warning_type": "RepeatedIdenticalCode",
                "message": _repeated_run_python_message(
                    repeated_code_count,
                    attempt_abort=attempt_abort,
                    has_previous_result=previous_result is not None,
                ),
                "repeated_code_count": repeated_code_count,
                "stdout": repeated_stdout,
                "stderr": "",
            }
            if previous_result is not None:
                result["repeated_previous_execution_id"] = previous_result.get("id")
            if attempt_abort:
                result["attempt_abort_required"] = True
            return _record_python_result(deps, title=title, intent=intent, code=code, phase=phase, result=result)
        oversized_code_result = _oversized_analysis_code_result(code)
        if oversized_code_result is not None:
            return _record_python_result(
                deps,
                title=title,
                intent=intent,
                code=code,
                phase=phase,
                result=oversized_code_result,
            )
        document_profile_gate_result = _document_profile_gate_result(deps, code)
        if document_profile_gate_result is not None:
            return _record_python_result(
                deps,
                title=title,
                intent=intent,
                code=code,
                phase=phase,
                result=document_profile_gate_result,
            )
        prior_failure_count = _consecutive_run_python_failure_count(deps)
    env = os.environ.copy()
    env.update(
        {
            "CONTEXT_DIR": str(deps.context_dir.resolve()),
            "TASK_DIR": str(deps.task_dir.resolve()),
            "OUTPUT_DIR": str(work_dir.resolve()),
            "PREDICTION_DIR": str(deps.output_dir.resolve()),
        }
    )
    # NOTE: dataagent_helper をモデル生成コードから import できるよう実験パッケージ root を PYTHONPATH に積む。
    env["PYTHONPATH"] = _prepend_pythonpath(PACKAGE_DIR, env.get("PYTHONPATH"))
    artifact_snapshot_before = _snapshot_output_artifacts(work_dir)
    # NOTE: shell を使わず、cwd と環境変数だけを固定してモデル生成コードを実行する。
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=deps.context_dir,
            env=env,
            text=True,
            capture_output=True,
            timeout=deps.python_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        stdout, stdout_metadata = _compact_run_python_stream(error.stdout if isinstance(error.stdout, str) else "")
        stderr, stderr_metadata = _compact_run_python_stream(
            error.stderr if isinstance(error.stderr, str) else "", key="stderr"
        )
        result = {
            "kind": "error",
            "error_type": "TimeoutExpired",
            "message": f"run_python exceeded {deps.python_timeout_seconds}s timeout",
            "stdout": stdout,
            "stderr": stderr,
            **stdout_metadata,
            **stderr_metadata,
        }
        if phase == "analysis":
            _mark_attempt_abort_after_repeated_failures(result, prior_failure_count=prior_failure_count)
        return _record_python_result(deps, title=title, intent=intent, code=code, phase=phase, result=result)
    except OSError as error:
        result = {
            "kind": "error",
            "error_type": type(error).__name__,
            "message": str(error) or type(error).__name__,
        }
        if phase == "analysis":
            _mark_attempt_abort_after_repeated_failures(result, prior_failure_count=prior_failure_count)
        return _record_python_result(deps, title=title, intent=intent, code=code, phase=phase, result=result)
    stdout, stdout_metadata = _compact_run_python_stream(completed.stdout)
    stderr, stderr_metadata = _compact_run_python_stream(completed.stderr, key="stderr")
    artifacts, artifacts_omitted = _changed_output_artifacts(
        root=work_dir,
        before=artifact_snapshot_before,
        after=_snapshot_output_artifacts(work_dir),
    )
    result = {
        "returncode": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        **stdout_metadata,
        **stderr_metadata,
    }
    if artifacts:
        result["artifacts"] = artifacts
    if artifacts_omitted:
        result["artifacts_omitted"] = artifacts_omitted
    if phase == "analysis":
        _mark_attempt_abort_after_repeated_failures(result, prior_failure_count=prior_failure_count)
    if completed.returncode != 0:
        _attach_sqlite_identifier_hint(result, deps)
    return _record_python_result(deps, title=title, intent=intent, code=code, phase=phase, result=result)


def render_run_python_markdown(result: dict[str, object]) -> str:
    status = run_python_status(result)
    lines = [
        "## Python Result",
        "",
        f"- status: {status}",
    ]
    returncode = result.get("returncode")
    if returncode not in {None, 0}:
        lines.append(f"- returncode: `{returncode}`")
    if result.get("error_type"):
        lines.append(f"- error_type: `{result.get('error_type')}`")
    if result.get("stdout_truncated") or result.get("stderr_truncated"):
        lines.append("- result_truncated: output was compacted")

    message = str(result.get("message") or "").strip()
    if message:
        lines.extend(["", "### message", fenced_text(message)])

    lines.extend(["", "### result", fenced_text(_combined_terminal_result(result))])

    next_action = _run_python_next_action(result)
    if next_action and (status != "success" or result.get("stdout_truncated") or result.get("stderr_truncated")):
        lines.extend(["", "### next_action", next_action])
    return "\n".join(lines)


def run_python_status(result: dict[str, object]) -> str:
    kind = result.get("kind")
    if kind == "error":
        return "error"
    if kind == "warning":
        return "warning"
    returncode = result.get("returncode")
    if isinstance(returncode, int):
        return "success" if returncode == 0 else "failed"
    return "unknown"


def _run_python_next_action(result: dict[str, object]) -> str:
    if result.get("warning_type") == "OversizedAnalysisCode":
        return (
            "The submitted analysis script was not executed because it is too large for a reliable tool call. Split it "
            "into a short schema/sample check, a compact candidate-artifact writer, and a separate join/finalization "
            "step. Avoid long raw text literals, giant parser blocks, and all-fields-in-one parsers."
        )
    if result.get("warning_type") == "DocumentProfilerRequired":
        return (
            "The submitted analysis script was not executed because document helper extraction should first go through "
            "`profile_document_source`. Call `profile_document_source` with the exact document source and target fields "
            "from the question/task knowledge, then inspect or finalize from the generated artifacts with a focused "
            "run_python call."
        )
    truncated_stream = bool(result.get("stdout_truncated") or result.get("stderr_truncated"))
    if truncated_stream:
        return (
            "The result was truncated. Do not rerun the same broad print. If the omitted content matters, write "
            "the full query result or extracted candidates to a JSONL/CSV file under OUTPUT_DIR, then print only the "
            "artifact path, row count, compact samples, and unresolved parse counts."
        )
    status = run_python_status(result)
    if status == "failed":
        explicit_hint = str(result.get("next_action_hint") or "").strip()
        if explicit_hint:
            return explicit_hint
        sqlite_missing_identifier_hint = _sqlite_missing_identifier_next_action(result)
        if sqlite_missing_identifier_hint:
            return sqlite_missing_identifier_hint
        guidance = [
            "The Python process failed. Read the result, identify the wrong assumption, and",
            "retry with corrected code. Do not repeat the same code unchanged.",
            "For SQLite identifier errors, inspect the exact table and column names, then quote identifiers with",
            "double quotes or backticks; SQL parameters can bind values but not table or column names.",
            "If two fixes fail with the same premise, switch to a simpler schema/sample query before continuing.",
        ]
        return " ".join(guidance)
    if status == "error":
        return "The tool failed before normal completion. Read `message`, fix the code or arguments, and retry with a changed approach."
    if status == "warning":
        if result.get("warning_type") == "RepeatedIdenticalCode":
            return (
                "Use the prior result now. Do not continue unchanged. Use grep_task/read_task to inspect a different "
                "source, commit the finding, or call complete_task if the final table is known."
            )
        return "Use the prior result, commit the decision if it resolved the current task, or write different code for a new unresolved question."
    return ""


def _attach_sqlite_identifier_hint(result: dict[str, Any], deps: AgentDeps) -> None:
    if result.get("returncode") == 0:
        return
    terminal_text = _combined_terminal_result(result)
    missing_column = _missing_sqlite_identifier(terminal_text, kind="column")
    if missing_column:
        hint = _sqlite_missing_column_hint(deps, terminal_text, missing_column)
        if hint:
            result["next_action_hint"] = hint
            return
    missing_table = _missing_sqlite_identifier(terminal_text, kind="table")
    if missing_table:
        hint = _sqlite_missing_table_hint(deps, missing_table)
        if hint:
            result["next_action_hint"] = hint


def _document_profile_gate_result(deps: AgentDeps, code: str) -> dict[str, Any] | None:
    if _has_document_profile_artifacts(deps):
        return None
    if not _looks_like_manual_document_helper_extraction(code):
        return None
    return {
        "kind": "warning",
        "warning_type": "DocumentProfilerRequired",
        "message": (
            "Document helper extraction is gated until profile_document_source creates source-record and "
            "field-candidate artifacts. This prevents broad parser loops and keeps document field binding evidence "
            "reviewable."
        ),
        "stdout": "",
        "stderr": "",
    }


def _has_document_profile_artifacts(deps: AgentDeps) -> bool:
    profile_dir = deps.resolved_work_dir() / "doc_profile"
    return profile_dir.is_dir() and any(profile_dir.glob("*_profile.json"))


def _looks_like_manual_document_helper_extraction(code: str) -> bool:
    markers = (
        "bundle_doc_records_by_key",
        "reconstruct_doc_field_vector",
        "extract_doc_number_candidates",
        "extract_doc_label_value_candidates",
        "_doc_records",
        "_doc_numbers",
        "_doc_key_values",
        "_doc_paragraphs",
    )
    return any(marker in code for marker in markers)


def _missing_sqlite_identifier(text: str, *, kind: str) -> str:
    match = re.search(rf"no such {kind}:\s*([^\s,;'\"]+)", text, flags=re.IGNORECASE)
    return match.group(1).strip('`"[]') if match else ""


def _sqlite_missing_column_hint(deps: AgentDeps, terminal_text: str, missing_column: str) -> str:
    table_name = _sql_table_name_from_failed_query(terminal_text)
    if not table_name:
        return (
            f"SQLite reported `no such column: {missing_column}`. Inspect the exact table schema and replace the "
            "missing column with an exact column name from `PRAGMA table_info`; do not rerun unchanged code."
        )
    columns = _sqlite_columns_for_table(deps.context_dir, table_name)
    if not columns:
        return (
            f"SQLite reported `no such column: {missing_column}` in table `{table_name}`. Re-inspect the exact schema "
            "for that table and change the code before retrying."
        )
    parenthesized_matches = _columns_with_embedded_missing_identifier(columns, missing_column)
    if parenthesized_matches:
        suggestion = ", ".join(f"`{column}`" for column in parenthesized_matches[:5])
        quoted_example = _quote_identifier(parenthesized_matches[0])
        return (
            f"SQLite reported `no such column: {missing_column}` in table `{table_name}`. The schema contains column "
            f"{suggestion}, so the failed SQL likely used a column with parentheses, units, spaces, or punctuation "
            "without quoting it. Rewrite the query with exact quoted identifiers in every SELECT, WHERE, GROUP BY, "
            f"ORDER BY, or aggregate expression, for example {quoted_example}; or import `quote_identifier` from "
            "`dataagent_helper` and build the identifier from the inspected schema. Do not rerun the unquoted query."
        )
    close_columns = difflib.get_close_matches(missing_column.casefold(), [column.casefold() for column in columns], n=5)
    close_original = [column for column in columns if column.casefold() in set(close_columns)]
    if close_original:
        suggestion = ", ".join(f"`{column}`" for column in close_original)
        return (
            f"SQLite reported `no such column: {missing_column}` in table `{table_name}`. Close schema columns are "
            f"{suggestion}. Change the literal SQL to use an exact schema column before retrying; do not repeat the "
            "same query unchanged."
        )
    column_preview = ", ".join(f"`{column}`" for column in columns[:12])
    return (
        f"SQLite reported `no such column: {missing_column}` in table `{table_name}`. Available columns include "
        f"{column_preview}. Use an exact schema column and change the code before retrying."
    )


def _columns_with_embedded_missing_identifier(columns: list[str], missing_column: str) -> list[str]:
    missing = missing_column.casefold()
    if not missing:
        return []
    matches: list[str] = []
    for column in columns:
        folded = column.casefold()
        if folded == missing or missing not in folded:
            continue
        if _identifier_needs_sql_quoting(column):
            matches.append(column)
    return matches


def _identifier_needs_sql_quoting(identifier: str) -> bool:
    return any(not (character == "_" or character.isalnum()) for character in identifier)


def _sqlite_missing_table_hint(deps: AgentDeps, missing_table: str) -> str:
    tables = _sqlite_table_names_in_context(deps.context_dir)
    close_tables = difflib.get_close_matches(missing_table.casefold(), [table.casefold() for table in tables], n=5)
    close_original = [table for table in tables if table.casefold() in set(close_tables)]
    document_sources = _sqlite_document_source_matches(deps.context_dir, missing_table)
    document_hint = ""
    if document_sources:
        document_hint = (
            " Document-backed source matches: "
            + "; ".join(f"`{item['doc_path']}` table_hint=`{item['table_hint']}`" for item in document_sources[:5])
            + ". Query `_doc_files`, `_doc_records`, `_doc_key_values`, and `_doc_numbers`, or use "
            "`inspect_source_availability(...)` / `reconstruct_doc_field_vector(...)` from dataagent_helper."
        )
    if close_original:
        suggestion = ", ".join(f"`{table}`" for table in close_original)
        return (
            f"SQLite reported `no such table: {missing_table}`. Close table names are {suggestion}. If the missing "
            "name came from the question, task knowledge, or a document source hint, call `grep_task` with scopes=['source'] "
            "and the exact missing source name before substituting a near match."
            f"{document_hint}"
        )
    if document_hint:
        return (
            f"SQLite reported `no such table: {missing_table}`, but the source appears to be document-backed."
            f"{document_hint} Do not substitute a semantically similar SQLite table unless task-local evidence proves "
            "the same source owner, row grain, and field mapping."
        )
    return ""


def _sql_table_name_from_failed_query(text: str) -> str:
    match = re.search(r"\bfrom\s+([`\"\[]?[\w\u4e00-\u9fff_]+[`\"\]]?)", text, flags=re.IGNORECASE)
    return match.group(1).strip('`"[]') if match else ""


def _sqlite_columns_for_table(context_dir: Path, table_name: str) -> list[str]:
    for db_path in _sqlite_databases(context_dir):
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
                if not _sqlite_has_table(connection, table_name):
                    continue
                rows = connection.execute(f"pragma table_info({_quote_identifier(table_name)})").fetchall()
        except sqlite3.Error:
            continue
        return [str(row[1]) for row in rows if len(row) > 1 and row[1]]
    return []


def _sqlite_table_names_in_context(context_dir: Path) -> list[str]:
    tables: list[str] = []
    for db_path in _sqlite_databases(context_dir):
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
                rows = connection.execute("select name from sqlite_master where type in ('table', 'view')").fetchall()
        except sqlite3.Error:
            continue
        tables.extend(str(row[0]) for row in rows if row and row[0])
    return sorted(set(tables))


def _sqlite_document_source_matches(context_dir: Path, source_name: str) -> list[dict[str, str]]:
    matches: list[dict[str, str]] = []
    needle = _normalize_lookup_text(source_name)
    if not needle:
        return matches
    for db_path in _sqlite_databases(context_dir):
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
                if not _sqlite_has_table(connection, "_doc_files"):
                    continue
                rows = connection.execute(
                    """
                    select doc_path, table_hint
                    from _doc_files
                    order by doc_path
                    """
                ).fetchall()
        except sqlite3.Error:
            continue
        for doc_path, table_hint in rows:
            haystack = _normalize_lookup_text(f"{doc_path} {table_hint}")
            if needle in haystack:
                matches.append({"doc_path": str(doc_path or ""), "table_hint": str(table_hint or "")})
    return matches


def _normalize_lookup_text(value: object) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


def _sqlite_databases(context_dir: Path) -> list[Path]:
    if not context_dir.is_dir():
        return []
    return sorted(
        path
        for path in context_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}
    )


def _sqlite_has_table(connection: sqlite3.Connection, table_name: str) -> bool:
    return (
        connection.execute(
            "select 1 from sqlite_master where type in ('table', 'view') and lower(name) = lower(?)",
            (table_name,),
        ).fetchone()
        is not None
    )


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _sqlite_missing_identifier_next_action(result: dict[str, object]) -> str:
    terminal_text = _combined_terminal_result(result).casefold()
    if "no such table" in terminal_text:
        return (
            "SQLite reported `no such table`. If this table/source name came from the question, task "
            "knowledge, or a document hint, do not keep probing semantically similar table names. First inspect the "
            "available schemas, then call `grep_task` with scopes=['source'] and the exact missing source name, then "
            "`read_task` for any "
            "returned ref. Also check `_doc_files.table_hint` and `doc_path` matches; if found, reconstruct the "
            "requested vector from `_doc_records`, `_doc_key_values`, and `_doc_numbers` rather than substituting a "
            "near-match SQLite table. If no exact or literal source entry appears, treat it as a missing-source "
            "decision point: use only complete source-backed values already visible, or commit the "
            "missing-source/partial-evidence conflict."
        )
    if "no such column" in terminal_text:
        return (
            "SQLite reported `no such column`. Inspect the exact schema for the chosen table and verify whether the "
            "requested field exists at that source grain. Do not switch to a same-named or near-named field from a "
            "different source unless task-local evidence proves it owns the requested value."
        )
    return ""


def _combined_terminal_result(result: dict[str, object]) -> str:
    chunks = [str(result.get(key) or "").strip() for key in ("stdout", "stderr")]
    output = "\n".join(chunk for chunk in chunks if chunk)
    return output or "(empty)"


def _oversized_analysis_code_result(code: str) -> dict[str, Any] | None:
    total_chars = len(code)
    total_lines = len(code.splitlines())
    longest_line = max((len(line) for line in code.splitlines()), default=0)
    if (
        total_chars <= RUN_PYTHON_CODE_CHAR_LIMIT
        and total_lines <= RUN_PYTHON_CODE_LINE_LIMIT
        and longest_line <= RUN_PYTHON_CODE_LINE_CHAR_LIMIT
    ):
        return None

    reasons: list[str] = []
    if total_chars > RUN_PYTHON_CODE_CHAR_LIMIT:
        reasons.append(f"code has {total_chars} chars; limit is {RUN_PYTHON_CODE_CHAR_LIMIT}")
    if total_lines > RUN_PYTHON_CODE_LINE_LIMIT:
        reasons.append(f"code has {total_lines} lines; limit is {RUN_PYTHON_CODE_LINE_LIMIT}")
    if longest_line > RUN_PYTHON_CODE_LINE_CHAR_LIMIT:
        reasons.append(f"longest line has {longest_line} chars; limit is {RUN_PYTHON_CODE_LINE_CHAR_LIMIT}")
    reason_text = "; ".join(reasons)
    return {
        "kind": "warning",
        "warning_type": "OversizedAnalysisCode",
        "message": (
            f"The run_python analysis script was not executed because {reason_text}. Large scripts often indicate a "
            "broad parser, pasted raw source text, or a fragile parser block. Use shorter single-purpose tool calls "
            "and persist intermediate CSV/JSONL artifacts under OUTPUT_DIR."
        ),
        "stdout": "",
        "stderr": "",
        "code_chars": total_chars,
        "code_lines": total_lines,
        "longest_line_chars": longest_line,
    }


def _compact_run_python_stream(text: str, *, key: str = "stdout") -> tuple[str, dict[str, object]]:
    original_chars = len(text)
    if original_chars <= RUN_PYTHON_STREAM_CHAR_LIMIT:
        return text, {
            f"{key}_truncated": False,
            f"{key}_original_chars": original_chars,
        }

    edge_chars = RUN_PYTHON_STREAM_CHAR_LIMIT // 2
    omitted = original_chars - (edge_chars * 2)
    compact = "\n".join(
        [
            text[:edge_chars].rstrip(),
            f"... [truncated {omitted} chars; write large outputs to OUTPUT_DIR files and print only path/count/sample] ...",
            text[-edge_chars:].lstrip(),
        ]
    )
    return compact, {
        f"{key}_truncated": True,
        f"{key}_original_chars": original_chars,
    }


def _snapshot_output_artifacts(root: Path) -> dict[str, dict[str, int]]:
    if not root.exists():
        return {}
    snapshot: dict[str, dict[str, int]] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative_path = path.relative_to(root).as_posix()
        except ValueError:
            continue
        if relative_path.split("/", 1)[0] in _INTERNAL_ARTIFACT_DIRS:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        snapshot[relative_path] = {
            "mtime_ns": stat.st_mtime_ns,
            "size_bytes": stat.st_size,
        }
    return snapshot


def _changed_output_artifacts(
    *,
    root: Path,
    before: dict[str, dict[str, int]],
    after: dict[str, dict[str, int]],
) -> tuple[list[dict[str, object]], int]:
    artifacts: list[dict[str, object]] = []
    for relative_path, metadata in sorted(after.items()):
        previous = before.get(relative_path)
        if previous == metadata:
            continue
        status = "created" if previous is None else "modified"
        artifacts.append(
            {
                "path": relative_path,
                "status": status,
                "size_bytes": metadata["size_bytes"],
                "summary": _summarize_output_artifact(root=root, relative_path=relative_path),
            }
        )
    omitted = max(len(artifacts) - _ARTIFACT_SCAN_LIMIT, 0)
    return artifacts[:_ARTIFACT_SCAN_LIMIT], omitted


def _summarize_output_artifact(*, root: Path, relative_path: str) -> str:
    path = (root / relative_path).resolve()
    base = root.resolve()
    if base != path and base not in path.parents:
        return ""
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return _summarize_csv_artifact(path)
        if suffix == ".json":
            return _summarize_json_artifact(path)
        if suffix in {".jsonl", ".ndjson"}:
            return _summarize_jsonl_artifact(path)
    except Exception:
        return ""
    return ""


def _summarize_csv_artifact(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace", newline="") as file:
        reader = csv.reader(file)
        columns = next(reader, [])
    if not columns:
        return ""
    return "columns=" + _format_artifact_fields(columns)


def _summarize_json_artifact(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(payload, dict):
        parts = ["keys=" + _format_artifact_fields(payload.keys())]
        records = payload.get("records")
        if isinstance(records, list) and records and isinstance(records[0], dict):
            parts.append("record_keys=" + _format_artifact_fields(records[0].keys()))
        return "; ".join(parts)
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            return "record_keys=" + _format_artifact_fields(payload[0].keys())
        return f"array_length={len(payload)}"
    return f"type={type(payload).__name__}"


def _summarize_jsonl_artifact(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                return "record_keys=" + _format_artifact_fields(payload.keys())
            return f"record_type={type(payload).__name__}"
    return ""


def _format_artifact_fields(fields: Iterable[object]) -> str:
    values = [str(field) for field in fields]
    displayed = values[:_ARTIFACT_FIELD_LIMIT]
    suffix = f", ... +{len(values) - len(displayed)}" if len(values) > len(displayed) else ""
    return "[" + ", ".join(displayed) + suffix + "]"


def recent_artifact_records(deps: AgentDeps) -> list[dict[str, Any]]:
    """Load the most recent analysis executions that produced output artifacts."""
    try:
        store = ExecutionHistoryStore.from_deps(deps)
        index = store.read_index()
    except Exception:
        return []

    records: list[dict[str, Any]] = []
    for entry in reversed(index):
        execution_id = str(entry.get("id") or "")
        if not execution_id.startswith("analysis-code"):
            continue
        try:
            record = store.load_record(
                execution_id,
                keys=["id", "title", "intent", "artifacts", "artifacts_omitted"],
            )
        except Exception:
            continue
        if isinstance(record.get("artifacts"), list) and record["artifacts"]:
            records.append(record)
        if len(records) >= _ARTIFACT_RETURN_LIMIT:
            break
    return records


def _prepend_pythonpath(path: Path, existing: str | None) -> str:
    parts = [str(path)]
    if existing:
        parts.append(existing)
    return os.pathsep.join(parts)


def _repeated_run_python_message(
    repeated_code_count: int,
    *,
    attempt_abort: bool,
    has_previous_result: bool,
) -> str:
    lead = (
        f"This is the {repeated_code_count} consecutive run_python call with identical code. "
        "The Python code was not executed again because the exact same code already ran."
    )
    actions = [
        "Treat this as a hard stop for the current code path: the prior result is now the evidence.",
        "Do not call this exact code again.",
        "Do not run another broad inspection or parser with the same premise.",
        (
            "The result block below is the correct prior execution result for this exact code. Interpret that result "
            "directly; do not rerun the same code to check it."
            if has_previous_result
            else "Use the previous run_python result if it already contains the needed facts."
        ),
        "Your next assistant action must be one of: call complete_task if the final rows are known, call commit if this settled a semantic decision, use grep_task/read_task for a different lookup, or write visibly different code for a new source/field/candidate/parsing strategy.",
        "If the prior execution failed, fix the specific error shown below before any new run_python call; do not resubmit the same imports, SQL, or parser.",
        "For markdown/text parsing failures, first inspect raw keys, delimiters, and a few original lines instead of rerunning the same extractor.",
    ]
    if attempt_abort:
        actions.insert(
            1,
            "The current attempt is being aborted so the next attempt can continue from prior evidence instead of spending retries on the same tool call.",
        )
    return lead + " " + " ".join(actions)


def _previous_executed_result_for_same_code(deps: AgentDeps, code: str) -> dict[str, object] | None:
    try:
        store = ExecutionHistoryStore.from_deps(deps)
        index = store.read_index()
    except Exception:
        return None

    normalized_code = _normalize_python_code_for_repeat_check(code)
    fallback: dict[str, object] | None = None
    for entry in reversed(index):
        execution_id = str(entry.get("id") or "")
        if not execution_id.startswith("analysis-code"):
            break
        try:
            record = store.load_record(
                execution_id,
                keys=[
                    "id",
                    "title",
                    "code",
                    "returncode",
                    "kind",
                    "warning_type",
                    "error_type",
                    "message",
                    "stdout",
                    "stderr",
                ],
            )
        except Exception:
            break
        if _normalize_python_code_for_repeat_check(str(record.get("code") or "")) != normalized_code:
            break
        if fallback is None:
            fallback = record
        if record.get("warning_type") != "RepeatedIdenticalCode":
            return record
    return fallback


def _format_previous_run_python_result(record: dict[str, object] | None) -> str:
    if record is None:
        return ""
    status = run_python_status(record)
    lines = [
        "Correct prior execution result for this exact code:",
        f"- status: {status}",
    ]
    returncode = record.get("returncode")
    if returncode not in {None, 0}:
        lines.append(f"- returncode: {returncode}")
    if record.get("error_type"):
        lines.append(f"- error_type: {record.get('error_type')}")
    message = str(record.get("message") or "").strip()
    if message:
        lines.extend(["", "message:", message])
    prior_output = _combined_terminal_result(record)
    if prior_output != "(empty)":
        lines.extend(["", "output:", prior_output])
    else:
        lines.extend(["", "output: (empty)"])
    return "\n".join(lines)


def _consecutive_same_code_count(deps: AgentDeps, code: str) -> int:
    try:
        store = ExecutionHistoryStore.from_deps(deps)
        index = store.read_index()
    except Exception:
        return 0

    normalized_code = _normalize_python_code_for_repeat_check(code)
    count = 0
    for entry in reversed(index):
        execution_id = str(entry.get("id") or "")
        if not execution_id.startswith("analysis-code"):
            break
        try:
            record = store.load_record(execution_id, keys=["code"])
        except Exception:
            break
        prior_code = str(record.get("code") or "")
        if _normalize_python_code_for_repeat_check(prior_code) != normalized_code:
            break
        count += 1
    return count


def _consecutive_run_python_failure_count(deps: AgentDeps) -> int:
    try:
        store = ExecutionHistoryStore.from_deps(deps)
        index = store.read_index()
    except Exception:
        return 0

    count = 0
    for entry in reversed(index):
        execution_id = str(entry.get("id") or "")
        if not execution_id.startswith("analysis-code"):
            break
        try:
            record = store.load_record(execution_id, keys=["returncode", "kind", "warning_type", "error_type"])
        except Exception:
            break
        if not _run_python_record_is_execution_failure(record):
            break
        count += 1
    return count


def _run_python_record_is_execution_failure(record: dict[str, object]) -> bool:
    returncode = record.get("returncode")
    if isinstance(returncode, int):
        return returncode != 0
    return record.get("kind") == "error"


def _mark_attempt_abort_after_repeated_failures(result: dict[str, Any], *, prior_failure_count: int) -> None:
    if not _run_python_record_is_execution_failure(result):
        return
    failure_count = prior_failure_count + 1
    result["execution_failure_count"] = failure_count
    if failure_count < RUN_PYTHON_FAILURE_ABORT_COUNT:
        return
    result["attempt_abort_required"] = True
    result["message"] = (
        f"This is the {failure_count} consecutive run_python execution failure. "
        "The current attempt is being aborted so the next attempt can continue with a changed approach. "
        "On the next attempt, start from the last successful evidence, use a smaller schema/sample query, and avoid "
        "the failed SQL or parser premise."
    )


def _normalize_python_code_for_repeat_check(code: str) -> str:
    return code.strip()


def _record_python_result(
    deps: AgentDeps,
    *,
    title: str,
    intent: str,
    code: str,
    phase: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    try:
        entry = record_code_execution(
            deps,
            phase=phase,
            title=title,
            intent=intent,
            code=code,
            result=result,
        )
    except Exception as error:
        result = {**result, "execution_history_error": f"{type(error).__name__}: {error}"}
    else:
        result = {
            **result,
            "execution_id": entry["id"],
            "execution_title": entry["title"],
            "execution_record_path": f"records/{entry['id']}.json",
        }
    return result
