from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ...core.text import compact_one_line, truncate_middle
from ..deps import AgentDeps

DEFAULT_MAX_HITS = 20
MAX_HITS_LIMIT = 80
DEFAULT_MAX_CHARS = 4_000
MAX_READ_CHARS = 20_000


@dataclass(frozen=True)
class SourceEntry:
    source_type: str
    source: str
    where: str
    text: str
    database_path: str = ""
    table_name: str = ""
    doc_path: str = ""


def grep_sources(
    deps: AgentDeps,
    *,
    query: str,
    source_types: list[str] | None = None,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> str:
    rendered_query = " ".join(str(query).split())
    if not rendered_query:
        return _json({"hits": []})

    entries = _selected_entries(deps, source_types)
    if not entries:
        return _json({"hits": []})

    needle = rendered_query if case_sensitive else rendered_query.casefold()
    hit_limit = max(1, min(int(max_hits or DEFAULT_MAX_HITS), MAX_HITS_LIMIT))
    hits: list[dict[str, str]] = []
    for index, entry in entries:
        haystack = entry.text if case_sensitive else entry.text.casefold()
        if needle not in haystack:
            continue
        hits.append(
            {
                "ref": _make_ref(index),
                "source_type": entry.source_type,
                "source": entry.source,
                "where": entry.where,
                "text": compact_one_line(entry.text, limit=500),
            }
        )
        if len(hits) >= hit_limit:
            return _json({"hits": hits})
    return _json({"hits": hits})


def read_source(
    deps: AgentDeps,
    *,
    ref: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    index = _parse_ref(ref)
    if index is None:
        return _json({"error": "Invalid ref. Use a ref returned by grep_sources, such as source:3."})

    entries = _source_entries(deps.context_dir)
    if index < 1 or index > len(entries):
        return _json({"error": f"Unknown source ref: {ref}"})

    entry = entries[index - 1]
    char_limit = max(200, min(int(max_chars or DEFAULT_MAX_CHARS), MAX_READ_CHARS))
    return _json(
        {
            "ref": _make_ref(index),
            "source_type": entry.source_type,
            "source": entry.source,
            "where": entry.where,
            "text": truncate_middle(_entry_details(deps.context_dir, entry), limit=char_limit),
        }
    )


def _selected_entries(deps: AgentDeps, source_types: list[str] | None) -> list[tuple[int, SourceEntry]]:
    entries = list(enumerate(_source_entries(deps.context_dir), start=1))
    if not source_types:
        return entries
    requested = {str(source_type).strip() for source_type in source_types if str(source_type).strip()}
    return [(index, entry) for index, entry in entries if entry.source_type in requested]


def _source_entries(context_dir: Path) -> list[SourceEntry]:
    entries: list[SourceEntry] = []
    for db_path in _sqlite_databases(context_dir):
        database_path = _relative_path(db_path, context_dir)
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
                for table_name in _sqlite_table_names(connection):
                    columns = _table_columns(connection, table_name)
                    columns_text = ", ".join(columns[:40])
                    if len(columns) > 40:
                        columns_text += ", ..."
                    entries.append(
                        SourceEntry(
                            source_type="sqlite_table",
                            source=f"{database_path}:{table_name}",
                            where="sqlite table/view",
                            text=f"sqlite_table database={database_path} table={table_name} columns={columns_text}",
                            database_path=database_path,
                            table_name=table_name,
                        )
                    )
                entries.extend(_document_source_entries(connection, database_path))
        except sqlite3.Error:
            continue
    return sorted(entries, key=_source_entry_sort_key)


def _document_source_entries(connection: sqlite3.Connection, database_path: str) -> list[SourceEntry]:
    if not _has_table(connection, "_doc_files"):
        return []
    columns = _table_columns(connection, "_doc_files")
    select_columns = ["doc_path"]
    if "table_hint" in columns:
        select_columns.append("table_hint")
    if "paragraph_count" in columns:
        select_columns.append("paragraph_count")
    sql = "select " + ", ".join(_quote(column) for column in select_columns) + " from _doc_files"
    entries: list[SourceEntry] = []
    for row in connection.execute(sql).fetchall():
        doc_path = str(row[0] or "")
        if not doc_path:
            continue
        table_hint = ""
        paragraph_count = 0
        next_index = 1
        if "table_hint" in columns:
            table_hint = str(row[next_index] or "")
            next_index += 1
        if "paragraph_count" in columns and len(row) > next_index:
            paragraph_count = int(row[next_index] or 0)
        role = _document_source_role(doc_path)
        role_text = f" role={role}" if role else ""
        text = (
            f"document_source database={database_path} doc_path={doc_path} "
            f"table_hint={table_hint} paragraphs={paragraph_count}{role_text}"
        )
        entries.append(
            SourceEntry(
                source_type="document_source",
                source=f"{database_path}:doc_path={doc_path}",
                where=f"table_hint={table_hint} {role_text}".strip() if table_hint else role or "doc_path",
                text=text,
                database_path=database_path,
                doc_path=doc_path,
            )
        )
    return entries


def _entry_details(context_dir: Path, entry: SourceEntry) -> str:
    db_path = context_dir / entry.database_path
    if entry.source_type == "sqlite_table":
        return _sqlite_table_details(db_path, entry)
    if entry.source_type == "document_source":
        return _document_source_details(context_dir, db_path, entry)
    return entry.text


def _source_entry_sort_key(entry: SourceEntry) -> tuple[str, int, str]:
    return (entry.source_type, 0, entry.source)


def _document_source_role(doc_path: str) -> str:
    if "/_generated_pdf/" in doc_path:
        return "generated_pdf_context"
    if "/_generated_video/" in doc_path:
        return "generated_movie_context"
    return "primary_document_source"


def _sqlite_table_details(db_path: Path, entry: SourceEntry) -> str:
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
            columns = _table_info(connection, entry.table_name)
    except sqlite3.Error as error:
        return f"{entry.text}\nerror: {error}"
    lines = [
        f"source_type: {entry.source_type}",
        f"database: {entry.database_path}",
        f"table: {entry.table_name}",
        "columns:",
    ]
    for column in columns:
        lines.append(f"- {column}")
    return "\n".join(lines)


def _document_source_details(context_dir: Path, db_path: Path, entry: SourceEntry) -> str:
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
            stats = {
                "paragraphs": _row_count_for_doc_path(connection, "_doc_paragraphs", entry.doc_path),
                "records": _row_count_for_doc_path(connection, "_doc_records", entry.doc_path),
                "key_values": _row_count_for_doc_path(connection, "_doc_key_values", entry.doc_path),
                "numbers": _row_count_for_doc_path(connection, "_doc_numbers", entry.doc_path),
            }
            record_shapes = _document_record_shape_lines(connection, entry.doc_path)
    except sqlite3.Error as error:
        return f"{entry.text}\nerror: {error}"
    lines = [
        f"source_type: {entry.source_type}",
        f"database: {entry.database_path}",
        f"doc_path: {entry.doc_path}",
        f"where: {entry.where}",
        f"role: {_document_source_role(entry.doc_path)}",
        f"file_available: {'yes' if (context_dir / entry.doc_path).is_file() else 'no'}",
        "helper_rows:",
        f"- _doc_paragraphs: {stats['paragraphs']}",
        f"- _doc_records: {stats['records']}",
        f"- _doc_key_values: {stats['key_values']}",
        f"- _doc_numbers: {stats['numbers']}",
    ]
    if record_shapes:
        lines.append("record_shapes:")
        lines.extend(record_shapes)
    return "\n".join(lines)


def _document_record_shape_lines(connection: sqlite3.Connection, doc_path: str, *, limit: int = 12) -> list[str]:
    if not _has_table(connection, "_doc_records"):
        return []
    rows = connection.execute(
        """
        select section_title, record_label, count(*) as row_count, count(distinct record_key) as distinct_keys
        from _doc_records
        where doc_path = ?
        group by section_title, record_label
        order by row_count desc, section_title, record_label
        limit ?
        """,
        (doc_path, limit),
    ).fetchall()
    lines: list[str] = []
    for section_title, record_label, row_count, distinct_keys in rows:
        title = compact_one_line(str(section_title or ""), limit=90)
        label = compact_one_line(str(record_label or ""), limit=60)
        lines.append(f"- records={row_count}, distinct_keys={distinct_keys}, label={label}, section={title}")
    return lines


def _sqlite_databases(context_dir: Path) -> list[Path]:
    if not context_dir.is_dir():
        return []
    return sorted(
        path
        for path in context_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}
    )


def _sqlite_table_names(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute("select name from sqlite_master where type in ('table', 'view') order by name").fetchall()
    return [str(row[0]) for row in rows if row and row[0]]


def _table_info(connection: sqlite3.Connection, table_name: str) -> list[str]:
    rows = connection.execute(f"pragma table_info({_quote(table_name)})").fetchall()
    return [f"{row[1]} {row[2]}".strip() for row in rows if len(row) > 2 and row[1]]


def _table_columns(connection: sqlite3.Connection, table_name: str) -> list[str]:
    rows = connection.execute(f"pragma table_info({_quote(table_name)})").fetchall()
    return [str(row[1]) for row in rows if len(row) > 1 and row[1]]


def _has_table(connection: sqlite3.Connection, table_name: str) -> bool:
    return (
        connection.execute(
            "select 1 from sqlite_master where type in ('table', 'view') and name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


def _row_count_for_doc_path(connection: sqlite3.Connection, table_name: str, doc_path: str) -> int:
    if not _has_table(connection, table_name) or "doc_path" not in _table_columns(connection, table_name):
        return 0
    row = connection.execute(
        f"select count(*) from {_quote(table_name)} where doc_path = ?",
        (doc_path,),
    ).fetchone()
    return int(row[0] or 0) if row else 0


def _relative_path(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return str(path)


def _make_ref(index: int) -> str:
    return f"source:{index}"


def _parse_ref(ref: str) -> int | None:
    match = re.fullmatch(r"source:(\d+)", str(ref).strip())
    if match is None:
        return None
    return int(match.group(1))


def _quote(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
