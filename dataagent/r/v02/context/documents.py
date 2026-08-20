from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from liteparse import LiteParse

from .sqlite_store import sanitize_identifier, write_table


@dataclass(frozen=True)
class DocumentIndexSummary:
    source_path: str
    table_hint: str
    line_count: int
    section_count: int
    paragraph_count: int


@dataclass(frozen=True)
class DocumentSource:
    path: Path
    source_path: str


@dataclass(frozen=True)
class DocumentSection:
    section_id: int
    doc_id: int
    section_index: int
    heading_level: int
    heading_path: str
    title: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class DocumentParagraph:
    paragraph_id: int
    doc_id: int
    section_id: int | None
    doc_path: str
    paragraph_index: int
    source_page: int | None
    start_line: int
    end_line: int
    heading_path: str
    section_title: str
    text: str
    char_count: int
    contains_number: int


@dataclass(frozen=True)
class DocumentRecord:
    record_id: int
    paragraph_id: int
    doc_id: int
    doc_path: str
    source_page: int | None
    section_title: str
    start_line: int
    end_line: int
    record_label: str
    record_key: str
    numbers_json: str
    text: str


@dataclass(frozen=True)
class DocumentKeyValue:
    key_value_id: int
    doc_id: int
    doc_path: str
    section_id: int | None
    section_title: str
    source_kind: str
    source_index: int
    source_page: int | None
    line_number: int
    key: str
    value: str
    context: str


def index_document_files(context_dir: Path, paths: list[Path], sqlite_path: Path) -> list[DocumentIndexSummary]:
    return index_document_sources(
        [DocumentSource(path=path, source_path=path.relative_to(context_dir).as_posix()) for path in paths],
        sqlite_path,
    )


def index_document_sources(sources: list[DocumentSource], sqlite_path: Path) -> list[DocumentIndexSummary]:
    document_rows: list[dict[str, Any]] = []
    section_rows: list[dict[str, Any]] = []
    paragraph_rows: list[dict[str, Any]] = []
    record_rows: list[DocumentRecord] = []
    key_value_records: list[DocumentKeyValue] = []
    summaries: list[DocumentIndexSummary] = []
    next_section_id = 1
    next_paragraph_id = 1
    next_record_id = 1
    next_key_value_id = 1

    for doc_id, source in enumerate(sources, start=1):
        parsed = _parse_document_index(
            source.path,
            doc_id=doc_id,
            doc_path=source.source_path,
            first_section_id=next_section_id,
            first_paragraph_id=next_paragraph_id,
            first_key_value_id=next_key_value_id,
        )
        next_section_id += len(parsed["sections"])
        next_paragraph_id += len(parsed["paragraphs"])
        document_records = _document_record_rows(parsed["paragraphs"], first_record_id=next_record_id)
        next_record_id += len(document_records)
        next_key_value_id += len(parsed["key_values"])
        document_rows.append(parsed["document"])
        section_rows.extend(parsed["sections"])
        paragraph_rows.extend(parsed["paragraphs"])
        record_rows.extend(document_records)
        key_value_records.extend(parsed["key_values"])
        summaries.append(
            DocumentIndexSummary(
                source_path=source.source_path,
                table_hint=str(parsed["document"]["table_hint"]),
                line_count=int(parsed["document"]["line_count"]),
                section_count=len(parsed["sections"]),
                paragraph_count=len(parsed["paragraphs"]),
            )
        )

    with sqlite3.connect(sqlite_path) as connection:
        write_table(
            connection,
            "_doc_files",
            ["doc_id", "doc_path", "table_hint", "line_count", "section_count", "paragraph_count"],
            document_rows,
        )
        write_table(
            connection,
            "_doc_sections",
            [
                "section_id",
                "doc_id",
                "section_index",
                "heading_level",
                "heading_path",
                "title",
                "start_line",
                "end_line",
            ],
            section_rows,
        )
        _write_document_paragraphs_table(connection, paragraph_rows)
        write_table(
            connection,
            "_doc_records",
            [
                "record_id",
                "paragraph_id",
                "doc_id",
                "doc_path",
                "source_page",
                "section_title",
                "start_line",
                "end_line",
                "record_label",
                "record_key",
                "numbers_json",
                "text",
            ],
            [row.__dict__ for row in record_rows],
            column_type_overrides={
                "doc_path": "TEXT",
                "section_title": "TEXT",
                "record_label": "TEXT",
                "record_key": "TEXT",
                "numbers_json": "TEXT",
                "text": "TEXT",
            },
        )
        write_table(
            connection,
            "_doc_key_values",
            [
                "key_value_id",
                "doc_id",
                "doc_path",
                "section_id",
                "section_title",
                "source_kind",
                "source_index",
                "source_page",
                "line_number",
                "key",
                "value",
                "context",
            ],
            [row.__dict__ for row in key_value_records],
            column_type_overrides={
                "doc_path": "TEXT",
                "section_title": "TEXT",
                "source_kind": "TEXT",
                "key": "TEXT",
                "value": "TEXT",
                "context": "TEXT",
            },
        )
        write_table(
            connection,
            "_doc_numbers",
            [
                "number_mention_id",
                "paragraph_id",
                "doc_id",
                "doc_path",
                "source_page",
                "section_title",
                "raw_value",
                "numeric_value",
                "unit",
                "start_char",
                "end_char",
                "left_context",
                "right_context",
            ],
            _document_number_rows(paragraph_rows),
            column_type_overrides={
                "raw_value": "TEXT",
                "numeric_value": "REAL",
                "unit": "TEXT",
                "left_context": "TEXT",
                "right_context": "TEXT",
            },
        )
    return summaries


def _parse_document_index(
    path: Path,
    *,
    doc_id: int,
    doc_path: str,
    first_section_id: int,
    first_paragraph_id: int,
    first_key_value_id: int,
) -> dict[str, Any]:
    lines = _read_document_lines(path)
    source_pages_by_line = _source_pages_by_line(lines)
    sections = _parse_document_sections(lines, doc_id=doc_id, first_section_id=first_section_id)
    paragraphs = _parse_document_paragraphs(
        lines,
        sections=sections,
        source_pages_by_line=source_pages_by_line,
        doc_id=doc_id,
        doc_path=doc_path,
        first_paragraph_id=first_paragraph_id,
    )
    table_key_values = _parse_document_table_key_values(
        lines,
        sections=sections,
        source_pages_by_line=source_pages_by_line,
        doc_id=doc_id,
        doc_path=doc_path,
        first_key_value_id=first_key_value_id,
    )
    inline_key_values = _parse_document_inline_key_values(
        lines,
        sections=sections,
        source_pages_by_line=source_pages_by_line,
        doc_id=doc_id,
        doc_path=doc_path,
        first_key_value_id=first_key_value_id + len(table_key_values),
    )
    return {
        "document": {
            "doc_id": doc_id,
            "doc_path": doc_path,
            "table_hint": sanitize_identifier(Path(doc_path).stem),
            "line_count": len(lines),
            "section_count": len(sections),
            "paragraph_count": len(paragraphs),
        },
        "sections": [section.__dict__ for section in sections],
        "paragraphs": [paragraph.__dict__ for paragraph in paragraphs],
        "key_values": [*table_key_values, *inline_key_values],
    }


def _read_document_lines(path: Path) -> list[str]:
    if path.suffix.lower() == ".pdf":
        return _read_pdf_lines(path)
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _source_pages_by_line(lines: list[str]) -> dict[int, int]:
    pages: dict[int, int] = {}
    current_page: int | None = None
    for line_number, line in enumerate(lines, start=1):
        marker = _parse_source_page_marker(line)
        if marker is not None:
            current_page = marker
            continue
        if current_page is not None:
            pages[line_number] = current_page
    return pages


def _parse_source_page_marker(line: str) -> int | None:
    match = re.fullmatch(r"\s*<!--\s*source_page:\s*(\d+)\s*-->\s*", line)
    if match is None:
        return None
    return int(match.group(1))


def _read_pdf_lines(path: Path) -> list[str]:
    try:
        result = LiteParse(output_format="markdown", ocr_enabled=False, quiet=True).parse(path)
    except Exception:
        return []

    lines: list[str] = []
    for page in result.pages:
        page_lines = _normalized_pdf_text_lines(str(page.text or ""))
        if not page_lines:
            continue
        lines.append(f"<!-- source_page: {int(page.page_num)} -->")
        lines.extend(page_lines)
        lines.append("")
    return lines


def _normalized_pdf_text_lines(text: str) -> list[str]:
    normalized = text.replace("\x00", " ").replace("\xa0", " ")
    lines: list[str] = []
    for raw_line in normalized.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if line:
            lines.append(line)
    return lines


def _parse_document_sections(lines: list[str], *, doc_id: int, first_section_id: int) -> list[DocumentSection]:
    heading_records: list[tuple[int, int, str, str]] = []
    active_by_level: dict[int, str] = {}
    for line_number, line in enumerate(lines, start=1):
        heading = _parse_markdown_heading(line)
        if heading is None:
            continue
        level, title = heading
        active_by_level = {
            active_level: value for active_level, value in active_by_level.items() if active_level < level
        }
        active_by_level[level] = title
        heading_path = " > ".join(active_by_level[key] for key in sorted(active_by_level))
        heading_records.append((line_number, level, title, heading_path))

    sections: list[DocumentSection] = []
    for index, (start_line, level, title, heading_path) in enumerate(heading_records):
        end_line = heading_records[index + 1][0] - 1 if index + 1 < len(heading_records) else len(lines)
        sections.append(
            DocumentSection(
                section_id=first_section_id + index,
                doc_id=doc_id,
                section_index=index + 1,
                heading_level=level,
                heading_path=heading_path,
                title=title,
                start_line=start_line,
                end_line=end_line,
            )
        )
    return sections


def _parse_document_paragraphs(
    lines: list[str],
    *,
    sections: list[DocumentSection],
    source_pages_by_line: dict[int, int],
    doc_id: int,
    doc_path: str,
    first_paragraph_id: int,
) -> list[DocumentParagraph]:
    paragraphs: list[DocumentParagraph] = []
    start_line: int | None = None
    buffer: list[str] = []

    def flush(end_line: int) -> None:
        nonlocal start_line, buffer
        if start_line is None or not buffer:
            return
        text = " ".join(buffer).strip()
        if text and not _is_document_noise_paragraph(text):
            section = _section_for_line(sections, start_line)
            paragraphs.append(
                DocumentParagraph(
                    paragraph_id=first_paragraph_id + len(paragraphs),
                    doc_id=doc_id,
                    section_id=section.section_id if section else None,
                    doc_path=doc_path,
                    paragraph_index=len(paragraphs) + 1,
                    source_page=source_pages_by_line.get(start_line),
                    start_line=start_line,
                    end_line=end_line,
                    heading_path=section.heading_path if section else "",
                    section_title=section.title if section else "",
                    text=text,
                    char_count=len(text),
                    contains_number=int(re.search(r"\d", text) is not None),
                )
            )
        start_line = None
        buffer = []

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if (
            not stripped
            or _parse_markdown_heading(stripped) is not None
            or _parse_source_page_marker(stripped) is not None
            or _is_document_divider(stripped)
        ):
            flush(line_number - 1)
            continue
        if start_line is None:
            start_line = line_number
        buffer.append(stripped)
    flush(len(lines))
    return paragraphs


def _document_record_rows(paragraph_rows: list[dict[str, Any]], *, first_record_id: int) -> list[DocumentRecord]:
    records: list[DocumentRecord] = []
    for paragraph in paragraph_rows:
        text = str(paragraph["text"])
        if _is_generated_context_metadata_text(text):
            continue
        numbers = _record_numbers(text)
        if not numbers:
            continue
        record_label, record_key = _record_key(paragraph)
        records.append(
            DocumentRecord(
                record_id=first_record_id + len(records),
                paragraph_id=int(paragraph["paragraph_id"]),
                doc_id=int(paragraph["doc_id"]),
                doc_path=str(paragraph["doc_path"]),
                source_page=paragraph.get("source_page"),
                section_title=str(paragraph["section_title"]),
                start_line=int(paragraph["start_line"]),
                end_line=int(paragraph["end_line"]),
                record_label=record_label,
                record_key=record_key,
                numbers_json=json.dumps(numbers, ensure_ascii=False, separators=(",", ":")),
                text=text,
            )
        )
    return records


def _record_key(paragraph: dict[str, Any]) -> tuple[str, str]:
    return "paragraph", str(paragraph["paragraph_index"])


def _is_generated_context_metadata_text(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("- source_pdf:"):
        return True
    return stripped.startswith("{") and '"source_pdf"' in stripped and '"strategy"' in stripped


def _record_numbers(text: str) -> list[dict[str, str | float | int | None]]:
    rows: list[dict[str, str | float | int | None]] = []
    seen: set[tuple[str, int, int]] = set()
    for raw_value, numeric_value, unit, start, end in _iter_document_number_mentions(text):
        key = (raw_value, start, end)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "raw_value": raw_value,
                "numeric_value": numeric_value,
                "unit": unit,
                "start": start,
                "end": end,
            }
        )
    return rows[:64]


def _parse_document_table_key_values(
    lines: list[str],
    *,
    sections: list[DocumentSection],
    source_pages_by_line: dict[int, int],
    doc_id: int,
    doc_path: str,
    first_key_value_id: int,
) -> list[DocumentKeyValue]:
    key_values: list[DocumentKeyValue] = []
    table_index = 0
    line_index = 0
    while line_index < len(lines):
        if not _is_markdown_table_line(lines[line_index]):
            line_index += 1
            continue

        block_start = line_index
        block: list[str] = []
        while line_index < len(lines) and _is_markdown_table_line(lines[line_index]):
            block.append(lines[line_index].strip())
            line_index += 1

        if len(block) < 2 or not _is_markdown_table_separator_row(block[1]):
            continue

        headers = [_clean_markdown_cell(cell) for cell in _split_markdown_table_row(block[0])]
        if not headers:
            continue
        table_index += 1
        key_value_table = _is_key_value_table(headers)
        for row_index, row_line in enumerate(block[2:], start=1):
            if _is_markdown_table_separator_row(row_line):
                continue
            cells = [_clean_markdown_cell(cell) for cell in _split_markdown_table_row(row_line)]
            if not any(cells):
                continue
            normalized_headers = _unique_table_headers(headers, len(cells))
            normalized_cells = [*cells, *([""] * max(0, len(normalized_headers) - len(cells)))]
            row_map = dict(zip(normalized_headers, normalized_cells, strict=False))
            line_number = block_start + row_index + 2
            section = _section_for_line(sections, line_number)
            row_text = " | ".join(f"{key}: {value}" for key, value in row_map.items() if value)
            if key_value_table and len(cells) >= 2 and cells[0] and cells[1]:
                key_values.append(
                    DocumentKeyValue(
                        key_value_id=first_key_value_id + len(key_values),
                        doc_id=doc_id,
                        doc_path=doc_path,
                        section_id=section.section_id if section else None,
                        section_title=section.title if section else "",
                        source_kind="markdown_table",
                        source_index=table_index,
                        source_page=source_pages_by_line.get(line_number),
                        line_number=line_number,
                        key=cells[0],
                        value=cells[1],
                        context=row_text,
                    )
                )
    return key_values


def _parse_document_inline_key_values(
    lines: list[str],
    *,
    sections: list[DocumentSection],
    source_pages_by_line: dict[int, int],
    doc_id: int,
    doc_path: str,
    first_key_value_id: int,
) -> list[DocumentKeyValue]:
    rows: list[DocumentKeyValue] = []
    seen: set[tuple[int, str, str]] = set()
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if (
            not stripped
            or _parse_markdown_heading(stripped) is not None
            or _parse_source_page_marker(stripped) is not None
            or _is_markdown_table_line(stripped)
        ):
            continue
        parsed = _parse_inline_key_value(stripped)
        if parsed is None:
            continue
        key, value = parsed
        if not key or not value:
            continue
        dedupe_key = (line_number, key, value)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        section = _section_for_line(sections, line_number)
        rows.append(
            DocumentKeyValue(
                key_value_id=first_key_value_id + len(rows),
                doc_id=doc_id,
                doc_path=doc_path,
                section_id=section.section_id if section else None,
                section_title=section.title if section else "",
                source_kind="inline",
                source_index=0,
                source_page=source_pages_by_line.get(line_number),
                line_number=line_number,
                key=key,
                value=value,
                context=stripped,
            )
        )
    return rows


def _is_markdown_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3


def _split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_markdown_table_separator_row(line: str) -> bool:
    cells = _split_markdown_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.strip()) is not None for cell in cells)


def _clean_markdown_cell(value: str) -> str:
    cleaned = value.replace("\xa0", " ")
    cleaned = re.sub(r"<br\s*/?>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = cleaned.strip("*_")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _unique_table_headers(headers: list[str], cell_count: int) -> list[str]:
    values = [header or f"column_{index + 1}" for index, header in enumerate(headers)]
    while len(values) < cell_count:
        values.append(f"column_{len(values) + 1}")
    seen: dict[str, int] = {}
    result: list[str] = []
    for value in values:
        count = seen.get(value, 0) + 1
        seen[value] = count
        result.append(value if count == 1 else f"{value}_{count}")
    return result


def _is_key_value_table(headers: list[str]) -> bool:
    if len(headers) < 2:
        return False
    first = headers[0].lower()
    second = headers[1].lower()
    first_terms = ("label", "key", "setting", "field", "parameter", "component", "item", "term", "属性", "字段", "设置")
    second_terms = ("value", "selection", "description", "table", "field", "取值", "值", "说明")
    return any(term in first for term in first_terms) and any(term in second for term in second_terms)


def _parse_inline_key_value(line: str) -> tuple[str, str] | None:
    stripped = re.sub(r"^\s*[-*]\s+", "", line.strip())
    stripped = re.sub(r"^\d+[.)]\s+", "", stripped)
    match = re.match(r"^(?:\*\*)?(?P<key>[^:：]{1,90}?)(?:\*\*)?\s*[:：]\s*(?P<value>.+)$", stripped)
    if match is None:
        return None
    key = _clean_markdown_cell(match.group("key"))
    value = _clean_markdown_cell(match.group("value"))
    if not key or not value:
        return None
    return key, value


def _parse_markdown_heading(line: str) -> tuple[int, str] | None:
    match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line.strip())
    if not match:
        return None
    title = re.sub(r"[*_`]+", "", match.group(2)).strip()
    return len(match.group(1)), title


def _section_for_line(sections: list[DocumentSection], line_number: int) -> DocumentSection | None:
    for section in reversed(sections):
        if section.start_line <= line_number <= section.end_line:
            return section
    return None


def _is_document_noise_paragraph(text: str) -> bool:
    return _is_document_divider(text) or text in {"*"}


def _is_document_divider(text: str) -> bool:
    return re.fullmatch(r"[-*_]{3,}", text.strip()) is not None


def _write_document_paragraphs_table(connection: sqlite3.Connection, paragraph_rows: list[dict[str, Any]]) -> None:
    connection.execute('drop table if exists "_doc_paragraphs"')
    connection.execute(
        """
        create virtual table "_doc_paragraphs" using fts5(
            paragraph_id unindexed,
            doc_id unindexed,
            section_id unindexed,
            doc_path unindexed,
            paragraph_index unindexed,
            source_page unindexed,
            start_line unindexed,
            end_line unindexed,
            heading_path,
            section_title,
            text,
            char_count unindexed,
            contains_number unindexed,
            tokenize = 'unicode61'
        )
        """
    )
    if not paragraph_rows:
        return

    connection.executemany(
        """
        insert into "_doc_paragraphs" (
            rowid,
            paragraph_id,
            doc_id,
            section_id,
            doc_path,
            paragraph_index,
            source_page,
            start_line,
            end_line,
            heading_path,
            section_title,
            text,
            char_count,
            contains_number
        ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                int(row["paragraph_id"]),
                int(row["paragraph_id"]),
                int(row["doc_id"]),
                row.get("section_id"),
                str(row.get("doc_path") or ""),
                int(row["paragraph_index"]),
                row.get("source_page"),
                int(row["start_line"]),
                int(row["end_line"]),
                str(row.get("heading_path") or ""),
                str(row.get("section_title") or ""),
                str(row.get("text") or ""),
                int(row["char_count"]),
                int(row["contains_number"]),
            )
            for row in paragraph_rows
        ],
    )


def _document_number_rows(paragraph_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for paragraph in paragraph_rows:
        text = str(paragraph["text"])
        for raw_value, numeric_value, unit, start, end in _iter_document_number_mentions(text):
            left, right = _context_window(text, start, end)
            rows.append(
                {
                    "number_mention_id": len(rows) + 1,
                    "paragraph_id": int(paragraph["paragraph_id"]),
                    "doc_id": int(paragraph["doc_id"]),
                    "doc_path": str(paragraph["doc_path"]),
                    "source_page": paragraph.get("source_page"),
                    "section_title": str(paragraph["section_title"]),
                    "raw_value": raw_value,
                    "numeric_value": numeric_value,
                    "unit": unit,
                    "start_char": start,
                    "end_char": end,
                    "left_context": left,
                    "right_context": right,
                }
            )
    return rows


def _iter_document_number_mentions(text: str) -> list[tuple[str, float, str, int, int]]:
    mentions: list[tuple[str, float, str, int, int]] = []
    number_pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?P<value>[+-]?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])\s*(?P<unit>[A-Za-z%]+)?"
    )
    for match in number_pattern.finditer(text):
        raw_value = match.group("value")
        try:
            numeric_value = float(raw_value.replace(",", ""))
        except ValueError:
            continue
        mentions.append((raw_value, numeric_value, match.group("unit") or "", match.start("value"), match.end("value")))
    return mentions


def _context_window(text: str, start: int, end: int, *, chars: int = 70) -> tuple[str, str]:
    left = text[max(0, start - chars) : start].strip()
    right = text[end : min(len(text), end + chars)].strip()
    return left, right
