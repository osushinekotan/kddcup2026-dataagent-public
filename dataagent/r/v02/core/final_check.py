from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from ..agent.deps import AgentDeps
from ..reviewers.base import FinalCheckReviewInput
from ..reviewers.shape import review_shape
from .tables import TableOutput, canonicalize_final_answer_table, write_prediction

FINAL_CHECK_FILENAME = "final_check.json"


class FinalCheckMismatchError(RuntimeError):
    pass


def render_final_csv_retry_guidance(relative_path: str | None = None) -> str:
    final_csv_path = relative_path or "final.csv"
    return (
        "Next action: call complete_task again with code that writes the final CSV inside the "
        "complete_task finalization process. Do not use run_python to create this file, and do "
        "not write to PREDICTION_DIR or paths.prediction_path(...).\n\n"
        "Use this pattern in the complete_task code:\n"
        "from dataagent_helper import load_paths\n"
        "paths = load_paths()\n"
        f"final_csv_path = {final_csv_path!r}\n"
        "# build the final DataFrame as df from source data, or reload a differently named candidate artifact\n"
        "df.to_csv(paths.output_path(final_csv_path), index=False)\n\n"
        "If prior analysis, a previous attempt handoff, or a saved candidate artifact already settled the final rows, "
        "columns, and values, preserve those semantic decisions and retry complete_task only. A path, import, SQL, "
        "connection, or CSV-writing error is a mechanical finalization issue; do not switch to run_python, run_task, "
        "or broad source discovery unless the error proves the accepted source-backed decision was false.\n\n"
        "When SQLite reports no such column, inspect the exact schema only enough to fix the finalization code. Use "
        "ASCII SQL syntax and quote identifiers explicitly; if one reported column name visually looks like multiple "
        "intended columns or contains comma-like punctuation, rewrite the SELECT list as separately quoted identifiers "
        "joined by ASCII commas.\n\n"
        "The finalization process removes any stale file at final_csv_path before running code. Do not read "
        "final_csv_path as the input artifact inside complete_task; recompute the final DataFrame or load a different "
        "artifact name created earlier under OUTPUT_DIR.\n\n"
        f"Pass final_csv_path={final_csv_path!r} to complete_task."
    )


def load_final_check_table(deps: AgentDeps, *, require_exists: bool = False) -> TableOutput:
    """Load the saved final table produced by complete_task."""
    final_check_path = deps.resolved_work_dir() / FINAL_CHECK_FILENAME
    if not final_check_path.exists():
        if require_exists:
            raise FinalCheckMismatchError(
                "complete_task is required before task completion. "
                "Call complete_task with deterministic Python code that writes the final CSV under OUTPUT_DIR.\n\n"
                f"{render_final_csv_retry_guidance()}"
            )
        return TableOutput(columns=[], rows=[])

    payload = json.loads(final_check_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise FinalCheckMismatchError(
            "The saved final check is invalid. Call complete_task again with corrected final CSV code."
        )

    expected_columns = _string_list(payload.get("columns"), field="columns")
    expected_rows = _string_matrix(payload.get("rows"), field="rows")
    return TableOutput(columns=expected_columns, rows=expected_rows)


def read_work_csv_table(deps: AgentDeps, relative_path: str) -> tuple[TableOutput, str]:
    path = _resolve_work_path(deps, relative_path)
    if not path.is_file():
        raise FinalCheckMismatchError(
            f"Final CSV does not exist under OUTPUT_DIR: {relative_path}\n\n"
            f"{render_final_csv_retry_guidance(relative_path)}"
        )
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        try:
            raw_columns = next(reader)
        except StopIteration as error:
            raise FinalCheckMismatchError(
                "Final CSV is empty. Write a header row and zero or more data rows."
            ) from error
        columns = [str(column) for column in raw_columns]
        rows = [[str(cell) for cell in row] for row in reader]
    return canonicalize_final_answer_table(TableOutput(columns=columns, rows=rows)), _sha256_file(path)


def read_work_csv_as_prediction_candidate(deps: AgentDeps, relative_path: str) -> tuple[TableOutput, str, Path]:
    table, final_csv_sha256 = read_work_csv_table(deps, relative_path)
    prediction_path = save_prediction_candidate(deps, table)
    return table, final_csv_sha256, prediction_path


def save_prediction_candidate(deps: AgentDeps, table: TableOutput) -> Path:
    """Persist a complete_task candidate as the task prediction."""
    return write_prediction(deps.output_dir, table)


def write_final_check(
    deps: AgentDeps,
    *,
    columns: list[str],
    rows: list[list[str]],
    source_files: list[str],
    calculation_summary: str,
    column_justifications: list[str],
    alternative_decisions: list[str] | None = None,
    final_title: str = "",
    final_intent: str = "",
    reasoning_summary: str = "",
    warning_resolution: str | None = None,
    final_csv_path: str | None = None,
    final_csv_sha256: str | None = None,
    warnings: list[str] | None = None,
) -> dict[str, object]:
    if len(column_justifications) != len(columns):
        raise FinalCheckMismatchError(
            f"column_justifications must contain exactly one entry per column. "
            f"Got {len(column_justifications)} justifications for {len(columns)} columns."
        )
    review = review_shape(
        FinalCheckReviewInput(
            question=deps.question,
            knowledge=deps.knowledge,
            schema_profile=None,
            columns=columns,
            rows=rows,
            source_files=source_files,
            final_title=final_title,
            final_intent=final_intent,
            calculation_summary=calculation_summary,
            column_justifications=column_justifications,
            alternative_decisions=[str(decision) for decision in alternative_decisions or []],
            reasoning_summary=reasoning_summary,
            warning_resolution=warning_resolution,
            expected_output_goal=deps.output_goal,
        )
    )
    if not review.passed:
        raise FinalCheckMismatchError(review.retry_message())

    final_check_path = deps.resolved_work_dir() / FINAL_CHECK_FILENAME
    final_check_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "columns": [str(column) for column in columns],
        "rows": [[str(cell) for cell in row] for row in rows],
        "source_files": [str(source_file) for source_file in source_files],
        "final_title": final_title,
        "final_intent": final_intent,
        "calculation_summary": calculation_summary,
        "column_justifications": [str(justification) for justification in column_justifications],
        "alternative_decisions": [str(decision) for decision in alternative_decisions or []],
        "reasoning_summary": reasoning_summary,
        "warning_resolution": warning_resolution,
        "final_csv_path": final_csv_path,
        "final_csv_sha256": final_csv_sha256,
        "warnings": [str(warning) for warning in warnings or []],
    }
    final_check_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "columns": payload["columns"],
        "row_count": len(payload["rows"]),
        "preview_rows": payload["rows"][:5],
        "column_justifications": payload["column_justifications"],
        "alternative_decisions": payload["alternative_decisions"],
        "final_csv_path": final_csv_path,
        "final_csv_sha256": final_csv_sha256,
        "warnings": payload["warnings"],
    }


def _resolve_work_path(deps: AgentDeps, relative_path: str) -> Path:
    base = deps.resolved_work_dir().resolve()
    path = (base / relative_path).resolve()
    if base != path and base not in path.parents:
        raise FinalCheckMismatchError(f"Final CSV path escapes OUTPUT_DIR: {relative_path}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _string_list(value: Any, *, field: str) -> list[str]:
    if not isinstance(value, list):
        raise FinalCheckMismatchError(f"The saved final check field {field!r} must be a list")
    return [str(item) for item in value]


def _string_matrix(value: Any, *, field: str) -> list[list[str]]:
    if not isinstance(value, list):
        raise FinalCheckMismatchError(f"{FINAL_CHECK_FILENAME}.{field} must be a list")
    rows: list[list[str]] = []
    for index, row in enumerate(value):
        if not isinstance(row, list):
            raise FinalCheckMismatchError(f"The saved final check row {field}[{index}] must be a list")
        rows.append([str(item) for item in row])
    return rows
