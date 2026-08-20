from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path

from ..context.sqlite_store import quote_identifier
from ..memory.semantic import semantic_ledger_path
from .deps import AgentDeps


def document_index_entries(deps: AgentDeps) -> list[dict[str, object]]:
    """List documents indexed into SQLite helper tables across context databases."""
    if not deps.context_dir.is_dir():
        return []

    entries: list[dict[str, object]] = []
    for path in sorted(deps.context_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            continue
        try:
            with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
                has_doc_files = connection.execute(
                    "select 1 from sqlite_master where type = 'table' and name = '_doc_files'"
                ).fetchone()
                if not has_doc_files:
                    continue
                database_path = path.relative_to(deps.context_dir).as_posix()
                has_doc_records = connection.execute(
                    "select 1 from sqlite_master where type = 'table' and name = '_doc_records'"
                ).fetchone()
                for row in connection.execute(
                    """
                    select doc_path, table_hint, line_count, section_count, paragraph_count
                    from _doc_files
                    order by doc_path
                    """
                ):
                    record_count = 0
                    if has_doc_records:
                        record_row = connection.execute(
                            """
                            select count(*)
                            from _doc_records
                            where doc_path = ?
                            """,
                            (str(row[0]),),
                        ).fetchone()
                        record_count = int(record_row[0] or 0) if record_row else 0
                    entries.append(
                        {
                            "database_path": database_path,
                            "doc_path": str(row[0]),
                            "table_hint": str(row[1]),
                            "line_count": int(row[2]),
                            "section_count": int(row[3]),
                            "paragraph_count": int(row[4]),
                            "record_count": record_count,
                        }
                    )
        except (OSError, sqlite3.Error, ValueError):
            continue
    return entries


def context_file_manifest(deps: AgentDeps, *, max_files: int = 120) -> str:
    if not deps.context_dir.is_dir():
        return "(context directory is not available)"

    lines: list[str] = []
    try:
        for path in sorted(deps.context_dir.rglob("*")):
            if not path.is_file():
                continue
            relative_path = path.relative_to(deps.context_dir).as_posix()
            lines.append(f"- {relative_path}")
            if len(lines) >= max_files:
                lines.append(f"- ... truncated after {max_files} files; use run_python to inspect more if needed.")
                break
    except OSError as error:
        return f"(could not list context files: {type(error).__name__}: {error})"

    return "\n".join(lines) if lines else "(no files found)"


def context_overview(deps: AgentDeps, *, max_files: int = 80) -> str:
    if not deps.context_dir.is_dir():
        return "(context directory is not available)"

    lines: list[str] = []
    indexed_documents = {str(entry["doc_path"]): entry for entry in document_index_entries(deps)}
    seen_indexed_documents: set[str] = set()
    try:
        for path in sorted(deps.context_dir.rglob("*")):
            if not path.is_file():
                continue
            if _is_task_knowledge_file(path, deps.context_dir):
                continue
            relative_path = path.relative_to(deps.context_dir).as_posix()
            if relative_path in indexed_documents:
                summary = _summarize_indexed_document_profile(indexed_documents[relative_path])
                seen_indexed_documents.add(relative_path)
            else:
                summary = _summarize_context_file(path)
            lines.append(f"- {relative_path}: {summary}")
            if len(lines) >= max_files:
                lines.append(f"- ... truncated after {max_files} files; use run_python to inspect more if needed.")
                break
        if len(lines) < max_files:
            for relative_path, entry in sorted(indexed_documents.items()):
                if relative_path in seen_indexed_documents:
                    continue
                summary = _summarize_indexed_document_profile(entry)
                lines.append(f"- {relative_path}: {summary}")
                if len(lines) >= max_files:
                    lines.append(f"- ... truncated after {max_files} files; use run_python to inspect more if needed.")
                    break
    except OSError as error:
        return f"(could not inspect context files: {type(error).__name__}: {error})"

    return "\n".join(lines) if lines else "(no files found)"


def reviewer_schema_profile(deps: AgentDeps, *, max_files: int = 80, max_chars: int = 6_000) -> str:
    if not deps.context_dir.is_dir():
        return "(context directory is not available)"

    lines: list[str] = []
    try:
        for path in sorted(deps.context_dir.rglob("*")):
            if not path.is_file():
                continue
            if _is_task_knowledge_file(path, deps.context_dir):
                continue
            summary = _schema_profile_for_file(path)
            if not summary:
                continue
            relative_path = path.relative_to(deps.context_dir).as_posix()
            if not _append_schema_profile_line(
                lines,
                f"- {relative_path}: {summary}",
                max_chars=max_chars,
            ):
                break
            if len(lines) >= max_files:
                lines.append(f"- ... truncated after {max_files} files.")
                break
    except OSError as error:
        return f"(could not inspect context files: {type(error).__name__}: {error})"

    return "\n".join(lines) if lines else "(no structured schema found)"


def reviewer_evidence_profile(
    deps: AgentDeps,
    *,
    focus_terms: list[str] | None = None,
    max_chars: int = 5_000,
) -> str:
    """Summarize task-local evidence that final reviewers should not lose."""
    _ = focus_terms
    sections: list[str] = []
    _append_profile_section(
        sections,
        "generated_movie_context",
        _generated_movie_context_lines(deps, max_lines=28),
        max_chars=max_chars,
    )
    _append_profile_section(
        sections,
        "semantic_commits",
        _semantic_commit_evidence_lines(deps, max_lines=10),
        max_chars=max_chars,
    )
    return "\n".join(sections)


def _append_schema_profile_line(lines: list[str], line: str, *, max_chars: int) -> bool:
    current_chars = sum(len(existing) + 1 for existing in lines)
    if current_chars + len(line) <= max_chars:
        lines.append(line)
        return True

    notice = "- ... schema profile truncated; use run_python to inspect complete schemas if needed."
    remaining = max_chars - current_chars - len(notice) - 1
    if remaining > 80:
        lines.append(f"{line[:remaining].rstrip()}...")
    lines.append(notice)
    return False


def _append_profile_section(sections: list[str], title: str, lines: list[str], *, max_chars: int) -> None:
    if not lines:
        return
    candidate = f"[{title}]\n" + "\n".join(f"- {line}" for line in lines)
    current_chars = sum(len(section) + 1 for section in sections)
    remaining = max_chars - current_chars
    if remaining <= 120:
        return
    if len(candidate) > remaining:
        candidate = candidate[:remaining].rstrip() + "\n- ... truncated"
    sections.append(candidate)


def _generated_movie_context_lines(deps: AgentDeps, *, max_lines: int) -> list[str]:
    doc_root = deps.context_dir / "doc" / "_generated_video"
    if not doc_root.is_dir():
        return []

    lines: list[str] = []
    for path in sorted(doc_root.glob("*.md")):
        try:
            text_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        relative_path = path.relative_to(deps.context_dir).as_posix()
        for line in _interesting_movie_context_lines(text_lines):
            lines.append(f"{relative_path}: {line}")
            if len(lines) >= max_lines:
                return lines
    return lines


def _interesting_movie_context_lines(text_lines: list[str]) -> list[str]:
    selected: list[str] = []
    for raw_line in text_lines:
        line = " ".join(raw_line.strip().split())
        if not line:
            continue
        selected.append(line)
        if len(selected) >= 28:
            break
    return _dedupe_preserve_order(selected)


def _semantic_commit_evidence_lines(deps: AgentDeps, *, max_lines: int) -> list[str]:
    ledger_path = semantic_ledger_path(deps)
    if not ledger_path.is_file():
        return []

    lines: list[str] = []
    try:
        raw_records = ledger_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for raw_record in raw_records[-8:]:
        try:
            payload = json.loads(raw_record)
        except json.JSONDecodeError:
            continue
        for key in ("message", "ambiguous"):
            value = str(payload.get(key) or "").strip()
            if value and (_is_reviewer_evidence_line(value) or key == "ambiguous"):
                lines.append(_compact_profile_line(value))
                if len(lines) >= max_lines:
                    return lines
    return _dedupe_preserve_order(lines)


def _is_reviewer_evidence_line(line: str) -> bool:
    lowered = line.lower()
    markers = (
        "target output",
        "report template",
        "output preview",
        "displayed aggregate",
        "histogram",
        "bin table",
        "candidate_id",
        "target_likelihood",
        "caution_or_exclusion",
        "record count",
        "row count",
        "count(*)",
        "distinct",
        "unique",
        "deduplicat",
        "non-target",
        "wrong source",
        "wrong unit",
        "partial",
        "excluded",
        "source/document",
        "final state",
        "汇报模板",
        "最终输出",
        "记录数",
        "独立",
        "唯一",
        "去重",
        "排除",
        "不纳入",
        "低于门槛",
    )
    return any(marker in lowered for marker in markers)


def _compact_profile_line(value: str, *, limit: int = 420) -> str:
    text = " ".join(value.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _dedupe_preserve_order(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for line in lines:
        if line in seen:
            continue
        seen.add(line)
        result.append(line)
    return result


def _summarize_indexed_document_profile(entry: dict[str, object]) -> str:
    summary = (
        "document, indexed in SQLite helper tables, "
        f"database={entry['database_path']}, "
        f"table_hint={entry['table_hint']}, "
        f"lines~{entry['line_count']}, "
        f"sections={entry['section_count']}, "
        f"paragraphs={entry['paragraph_count']}"
    )
    record_value = entry.get("record_count")
    record_count = record_value if isinstance(record_value, int) else 0
    if record_count:
        summary += f", records={record_count}"
    return summary


def _is_task_knowledge_file(path: Path, context_dir: Path) -> bool:
    return path.name == "knowledge.md" and path.parent.resolve() == context_dir.resolve()


def _schema_profile_for_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".csv":
            return f"columns={_format_limited_list(_read_csv_header(file_path), limit=80)}"
        if suffix == ".json":
            fields = _json_record_fields(file_path)
            return f"fields={_format_limited_list(fields, limit=80)}" if fields else ""
        if suffix in {".db", ".sqlite", ".sqlite3"}:
            table_columns = _sqlite_table_columns(file_path)
            if not table_columns:
                return ""
            parts = [f"{table}({_format_limited_list(columns, limit=80)})" for table, columns in table_columns.items()]
            ordering_hints = _sqlite_numeric_ordering_candidate_summary_safe(file_path)
            suffix_text = f"; numeric_ordering_candidates={ordering_hints}" if ordering_hints else ""
            return f"tables={'; '.join(parts)}{suffix_text}"
        return _summarize_document_profile(file_path)
    except Exception as error:
        return f"unavailable ({type(error).__name__}: {error})"


def _summarize_context_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".csv":
            columns = _read_csv_header(file_path)
            row_count = _count_text_rows(file_path, subtract_header=True)
            visible_columns = _format_limited_list(columns, limit=40)
            return f"csv, shape~({row_count}, {len(columns)}), columns={visible_columns}"
        if suffix == ".json":
            return f"json, {_summarize_json_file(file_path)}"
        if suffix in {".db", ".sqlite", ".sqlite3"}:
            table_columns = _sqlite_table_columns(file_path)
            if not table_columns:
                return "sqlite, tables=(none)"
            parts = [f"{table}({_format_limited_list(columns, limit=60)})" for table, columns in table_columns.items()]
            ordering_hints = _sqlite_numeric_ordering_candidate_summary_safe(file_path)
            suffix_text = f"; numeric_ordering_candidates={ordering_hints}" if ordering_hints else ""
            return f"sqlite, tables={'; '.join(parts)}{suffix_text}"
        return _summarize_document_profile(file_path)
    except Exception as error:
        return f"unavailable ({type(error).__name__}: {error})"


def _format_limited_list(values: list[str], *, limit: int) -> str:
    visible = values[:limit]
    text = ",".join(visible)
    if len(values) > limit:
        text += f",...(+{len(values) - limit} more)"
    return text or "(none)"


def _read_csv_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as file:
        return next(csv.reader(file), [])


def _json_record_fields(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        records = data.get("records")
        if isinstance(records, list):
            for record in records:
                if isinstance(record, dict):
                    return [str(key) for key in record]
        return [str(key) for key in data]
    if isinstance(data, list):
        for record in data:
            if isinstance(record, dict):
                return [str(key) for key in record]
    return []


def _count_text_rows(path: Path, *, subtract_header: bool = False) -> int:
    with path.open(encoding="utf-8", errors="replace") as file:
        count = sum(1 for _ in file)
    if subtract_header:
        return max(count - 1, 0)
    return count


def _summarize_json_file(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    structure = _summarize_json_structure(data)
    if isinstance(data, dict):
        parts = [f"structure={structure}"]
        records = data.get("records")
        if isinstance(records, list):
            parts.append(f"records=array length~{len(records)}")
        return "; ".join(parts)
    if isinstance(data, list):
        return f"structure={structure}; array length~{len(data)}"
    return f"structure={structure}"


def _summarize_json_structure(data: object, *, max_depth: int = 3, max_keys: int = 20) -> str:
    if max_depth <= 0:
        return type(data).__name__
    if isinstance(data, dict):
        parts: list[str] = []
        for index, (key, value) in enumerate(data.items()):
            if index >= max_keys:
                parts.append(f"...(+{len(data) - max_keys} keys)")
                break
            parts.append(f"{key}: {_summarize_json_structure(value, max_depth=max_depth - 1, max_keys=max_keys)}")
        return "{" + ", ".join(parts) + "}"
    if isinstance(data, list):
        if not data:
            return "[]"
        return f"[{_summarize_json_structure(data[0], max_depth=max_depth - 1, max_keys=max_keys)}] len~{len(data)}"
    return type(data).__name__


def _summarize_document_profile(file_path: Path) -> str:
    line_count = _count_text_rows(file_path)
    section_index = _read_document_section_index(file_path)
    return f"document, lines~{line_count}, section_index:\n{section_index}"


def _read_document_section_index(path: Path, *, limit: int = 8, max_title_chars: int = 80) -> str:
    sections: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            text = line.strip()
            if not text:
                continue
            marker = _document_section_marker(text)
            if not marker:
                continue
            if len(marker) > max_title_chars:
                marker = marker[: max_title_chars - 3] + "..."
            sections.append(f"  - {marker}")
            if len(sections) >= limit:
                break
    return "\n".join(sections) if sections else "  - (none)"


def _document_section_marker(text: str) -> str | None:
    stripped = text.lstrip("#")
    if text.startswith("#") and len(text) - len(stripped) <= 3 and stripped.startswith(" "):
        level = len(text) - len(stripped)
        return f"h{level}: {stripped.strip()}"
    return None


def _sqlite_object_names(connection: sqlite3.Connection) -> list[str]:
    return [
        str(row[0])
        for row in connection.execute(
            """
            select name
            from sqlite_master
            where type in ('table', 'view')
              and name not like 'sqlite_%'
            order by name
            """
        )
    ]


def _sqlite_table_columns(path: Path) -> dict[str, list[str]]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        table_columns: dict[str, list[str]] = {}
        for object_name in _sqlite_object_names(connection):
            # NOTE: オブジェクト名は sqlite_master 由来で、モデルやユーザー入力ではない。
            rows = connection.execute(f"pragma table_info({quote_identifier(object_name)})")
            table_columns[object_name] = [str(row[1]) for row in rows]
        return table_columns


def _sqlite_has_doc_tables(path: Path) -> bool:
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
            return "_doc_files" in _sqlite_object_names(connection)
    except sqlite3.Error:
        return False


def _sqlite_numeric_ordering_candidate_summary(path: Path, *, limit: int = 6) -> str:
    candidates = _sqlite_numeric_ordering_candidates(path)
    if not candidates:
        return ""
    return "; ".join(candidates[:limit])


def _sqlite_numeric_ordering_candidate_summary_safe(path: Path) -> str:
    if not _sqlite_has_doc_tables(path):
        return ""
    try:
        return _sqlite_numeric_ordering_candidate_summary(path)
    except sqlite3.Error:
        # NOTE: 壊れたTEXT値で補助ヒントが落ちても、テーブルスキーマはreviewerに渡す。
        return ""


def _sqlite_numeric_ordering_candidates(path: Path) -> list[str]:
    candidates: list[str] = []
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        for object_name in _sqlite_object_names(connection):
            columns = [
                (str(row[1]), str(row[2] or ""))
                for row in connection.execute(f"pragma table_info({quote_identifier(object_name)})")
            ]
            for column_name, column_type in columns:
                if not _is_text_like_sql_type(column_type):
                    continue
                values = _sqlite_distinct_text_values(connection, object_name, column_name)
                candidate = _numeric_ordering_candidate(object_name, column_name, values)
                if candidate:
                    candidates.append(candidate)
    return candidates


def _sqlite_distinct_text_values(
    connection: sqlite3.Connection,
    object_name: str,
    column_name: str,
    *,
    limit: int = 500,
) -> list[str]:
    rows = connection.execute(
        f"""
        select distinct cast({quote_identifier(column_name)} as text) as value
        from {quote_identifier(object_name)}
        where {quote_identifier(column_name)} is not null
          and cast({quote_identifier(column_name)} as text) != ''
        order by value
        limit ?
        """,
        (limit,),
    ).fetchall()
    return [str(row[0]).strip() for row in rows if str(row[0]).strip()]


def _is_text_like_sql_type(column_type: str) -> bool:
    normalized = column_type.strip().upper()
    if not normalized:
        return True
    return any(token in normalized for token in ("CHAR", "CLOB", "TEXT", "VARCHAR"))


def _numeric_ordering_candidate(table_name: str, column_name: str, values: list[str]) -> str:
    grouped: dict[str, list[tuple[str, int]]] = {}
    matched = 0
    for value in values:
        if len(value) > 80:
            continue
        match = re.fullmatch(r"(.*?)(\d+)", value)
        if not match:
            continue
        matched += 1
        grouped.setdefault(match.group(1), []).append((value, int(match.group(2))))
    if matched < 3 or matched / max(len(values), 1) < 0.8:
        return ""

    for prefix, group in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(group) < 3:
            continue
        by_text = [value for value, _ in sorted(group, key=lambda item: item[0])]
        by_number = [value for value, _ in sorted(group, key=lambda item: (item[1], item[0]))]
        if by_text == by_number:
            continue
        examples = f"text_order={','.join(by_text[:3])} vs numeric_order={','.join(by_number[:3])}"
        kind = "numeric text" if prefix == "" else "prefix+numeric suffix"
        return (
            f"{table_name}.{column_name} ({kind}; {examples}; "
            "for Nth/rank/order, consider numeric sort rather than raw text sort)"
        )
    return ""
