from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .documents import DocumentIndexSummary
    from .movie import MovieDocumentSummary
    from .prepare import RestoredTable


def render_manifest(
    sqlite_path: Path,
    restored_tables: list[RestoredTable],
    document_indexes: list[DocumentIndexSummary],
    movie_documents: list[MovieDocumentSummary] | None = None,
) -> str:
    movie_documents = movie_documents or []
    lines = [
        "# Source Database",
        "",
        f"SQLite database: `{sqlite_path.as_posix()}`",
        "",
        "Original structured sources from the task context were loaded into SQLite before analysis.",
        "Markdown documents from `doc/` are indexed directly from the original source text.",
        "PDF documents from `doc/` are converted to parser-friendly generated Markdown before indexing.",
        "Movie files from `video/` are converted to generated Markdown context notes before document indexing.",
        "`doc_path` values are source labels for indexed documents; use the listed source labels when filtering helper tables.",
        "",
    ]
    for table in restored_tables:
        columns = ", ".join(table.columns) if table.columns else "(none)"
        lines.extend(
            [
                f"## {table.table_name}",
                "",
                f"- source: `{table.source_path}`",
                f"- rows: {table.row_count}",
                f"- columns: {columns}",
                "",
            ]
        )
    if document_indexes:
        lines.extend(
            [
                "## Document helper tables",
                "",
                "- `_doc_files`: one row per indexed document, with `doc_path`, `table_hint`, and counts.",
                "- `_doc_sections`: headings or generated context sections with line spans.",
                "- `_doc_paragraphs`: FTS5-searchable non-heading paragraphs with section metadata, optional `source_page`, and text.",
                "- `_doc_records`: record-like document paragraphs with `record_label`, `record_key`, `source_page`, number JSON, and source text.",
                "- `_doc_key_values`: parser-friendly key/value pairs parsed from Markdown tables and inline `Key: Value` lines, with optional `source_page`.",
                "- `_doc_numbers`: deterministic numeric mentions with nearby text and unit hints.",
                "- These helper tables do not infer primary keys or restore a full original table; use `_doc_records`, `_doc_key_values`, and `_doc_numbers` to build task-specific evidence tables.",
                "",
            ]
        )
        if movie_documents:
            lines.extend(
                [
                    "## Generated movie context notes",
                    "",
                    "Raw movie and image files are not given to the main agent. Use these generated Markdown notes as movie context.",
                    "",
                ]
            )
            for movie in movie_documents:
                lines.extend(
                    [
                        f"### {movie.transcript_source_path}",
                        "",
                        f"- source_video: `{movie.source_path}`",
                        f"- frame_context: `{movie.frame_transcript_source_path}`",
                        f"- extracted_frames: {movie.frame_count}",
                        f"- raw_candidates: {movie.raw_candidate_count}",
                        f"- skipped_near_duplicates: {movie.skipped_near_duplicate_count}",
                        "",
                    ]
                )
        for document in document_indexes:
            lines.extend(
                [
                    f"### {document.source_path}",
                    "",
                    f"- table_hint: `{document.table_hint}`",
                    f"- lines: {document.line_count}",
                    f"- sections: {document.section_count}",
                    f"- paragraphs: {document.paragraph_count}",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"
