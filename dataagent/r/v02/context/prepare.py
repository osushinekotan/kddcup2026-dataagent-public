from __future__ import annotations

import csv
import json
import os
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.tasks import TaskSpec
from .document_vectors import build_document_vector_store
from .documents import DocumentIndexSummary, DocumentSource, index_document_sources
from .manifest import render_manifest
from .movie import MovieDocumentSummary, is_movie_path, parse_movie_documents
from .pdf_vision import PdfDocumentSummary, parse_pdf_documents
from .sqlite_store import existing_table_names, sanitize_identifier, unique_table_name, write_table

RESTORED_DB_RELATIVE_PATH = Path("db/source.db")
RESTORED_MANIFEST_FILENAME = "source_manifest.md"
STRUCTURED_SUFFIXES = {".csv", ".json"}
SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
DOCUMENT_SUFFIXES = {".md", ".pdf"}
BUILD_DOCUMENT_VECTOR_STORE_ENV = "DATAAGENT_BUILD_DOCUMENT_VECTOR_STORE"


@dataclass(frozen=True)
class PreparedTaskContext:
    task_dir: Path
    context_dir: Path
    restored_db_path: Path | None
    manifest_path: Path | None


@dataclass(frozen=True)
class RestoredTable:
    source_path: str
    table_name: str
    row_count: int
    columns: list[str]


def prepare_task_context(task: TaskSpec, target_task_dir: Path) -> PreparedTaskContext:
    if target_task_dir.exists():
        shutil.rmtree(target_task_dir)

    target_context_dir = target_task_dir / "context"
    target_context_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(task.task_dir / "task.json", target_task_dir / "task.json")

    structured_files: list[Path] = []
    sqlite_files: list[Path] = []
    document_files: list[Path] = []
    video_files: list[Path] = []
    if task.context_dir.is_dir():
        for source_path in sorted(path for path in task.context_dir.rglob("*") if path.is_file()):
            relative_path = source_path.relative_to(task.context_dir)
            if source_path.suffix.lower() in STRUCTURED_SUFFIXES:
                structured_files.append(source_path)
                continue
            if _is_indexed_document_path(relative_path, source_path):
                document_files.append(source_path)
                continue
            if is_movie_path(relative_path, source_path):
                video_files.append(source_path)
                continue
            if source_path.suffix.lower() in SQLITE_SUFFIXES:
                sqlite_files.append(source_path)
            destination = target_context_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)

    restored_tables: list[RestoredTable] = []
    document_indexes: list[DocumentIndexSummary] = []
    movie_documents: list[MovieDocumentSummary] = []
    pdf_documents: list[PdfDocumentSummary] = []
    restored_db_path: Path | None = None
    if structured_files or document_files or video_files:
        restored_db_path = _select_restored_db_path(task.context_dir, target_context_dir, sqlite_files)
        restored_db_path.parent.mkdir(parents=True, exist_ok=True)
        if structured_files:
            restored_tables = _restore_structured_files(task.context_dir, structured_files, restored_db_path)
        if video_files:
            movie_documents = parse_movie_documents(
                task.context_dir,
                video_files,
                target_task_dir=target_task_dir,
                target_context_dir=target_context_dir,
            )
        pdf_files = [path for path in document_files if path.suffix.lower() == ".pdf"]
        if pdf_files:
            pdf_documents = parse_pdf_documents(
                task.context_dir,
                pdf_files,
                target_task_dir=target_task_dir,
                target_context_dir=target_context_dir,
            )
        markdown_files = [path for path in document_files if path.suffix.lower() == ".md"]
        _copy_markdown_documents(task.context_dir, markdown_files, target_context_dir)
        document_sources = _document_sources(
            task.context_dir,
            document_files,
            pdf_documents,
        )
        document_sources.extend(
            DocumentSource(path=movie.transcript_path, source_path=movie.transcript_source_path)
            for movie in movie_documents
        )
        document_sources.extend(
            DocumentSource(path=movie.frame_transcript_path, source_path=movie.frame_transcript_source_path)
            for movie in movie_documents
        )
        if document_sources:
            document_indexes = index_document_sources(document_sources, restored_db_path)
            if _should_build_document_vector_store():
                build_document_vector_store(
                    task_dir=target_task_dir,
                    context_dir=target_context_dir,
                    sqlite_path=restored_db_path,
                )

    manifest_path: Path | None = None
    if (restored_tables or document_indexes) and restored_db_path is not None:
        manifest_path = target_context_dir / RESTORED_MANIFEST_FILENAME
        manifest_path.write_text(
            render_manifest(
                restored_db_path.relative_to(target_context_dir),
                restored_tables,
                document_indexes,
                movie_documents,
            ),
            encoding="utf-8",
        )

    return PreparedTaskContext(
        task_dir=target_task_dir,
        context_dir=target_context_dir,
        restored_db_path=restored_db_path,
        manifest_path=manifest_path,
    )


def _document_sources(
    context_dir: Path,
    document_files: list[Path],
    pdf_documents: list[PdfDocumentSummary],
) -> list[DocumentSource]:
    pdf_by_source_path = {pdf.source_path: pdf for pdf in pdf_documents}
    sources: list[DocumentSource] = []
    for path in document_files:
        source_path = path.relative_to(context_dir).as_posix()
        pdf_document = pdf_by_source_path.get(source_path)
        if pdf_document is not None:
            sources.append(DocumentSource(path=pdf_document.markdown_path, source_path=source_path))
            continue
        sources.append(DocumentSource(path=path, source_path=source_path))
    return sources


def _copy_markdown_documents(
    context_dir: Path,
    markdown_files: list[Path],
    target_context_dir: Path,
) -> None:
    for source in markdown_files:
        destination = target_context_dir / source.relative_to(context_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _is_indexed_document_path(relative_path: Path, source_path: Path) -> bool:
    return (
        len(relative_path.parts) >= 2
        and relative_path.parts[0] == "doc"
        and source_path.suffix.lower() in DOCUMENT_SUFFIXES
    )


def _should_build_document_vector_store() -> bool:
    return os.environ.get(BUILD_DOCUMENT_VECTOR_STORE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _select_restored_db_path(context_dir: Path, target_context_dir: Path, sqlite_files: list[Path]) -> Path:
    if len(sqlite_files) == 1:
        return target_context_dir / sqlite_files[0].relative_to(context_dir)
    return target_context_dir / RESTORED_DB_RELATIVE_PATH


def _restore_structured_files(context_dir: Path, paths: list[Path], sqlite_path: Path) -> list[RestoredTable]:
    used_table_names = existing_table_names(sqlite_path)
    restored_tables: list[RestoredTable] = []
    with sqlite3.connect(sqlite_path) as connection:
        for path in paths:
            relative_path = path.relative_to(context_dir).as_posix()
            table_hint, rows = _load_structured_rows(path)
            table_name = unique_table_name(sanitize_identifier(table_hint or path.stem), used_table_names)
            columns = _ordered_columns(rows)
            write_table(connection, table_name, columns, rows)
            restored_tables.append(
                RestoredTable(
                    source_path=relative_path,
                    table_name=table_name,
                    row_count=len(rows),
                    columns=columns,
                )
            )
    return restored_tables


def _load_structured_rows(path: Path) -> tuple[str, list[dict[str, Any]]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as file:
            rows = [dict(row) for row in csv.DictReader(file)]
        return path.stem, rows
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return _json_table_hint(path, payload), _json_records(payload)
    raise ValueError(f"Unsupported structured source: {path}")


def _json_table_hint(path: Path, payload: Any) -> str:
    if isinstance(payload, dict) and isinstance(payload.get("table"), str):
        return str(payload["table"])
    return path.stem


def _json_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return [_record_to_row(record) for record in payload["records"]]
    if isinstance(payload, list):
        return [_record_to_row(record) for record in payload]
    if isinstance(payload, dict):
        return [_record_to_row(payload)]
    return [{"value": payload}]


def _record_to_row(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {"value": record}
    return {str(key): value for key, value in record.items()}


def _ordered_columns(rows: list[dict[str, Any]]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            column = str(key)
            if column not in seen:
                seen.add(column)
                columns.append(column)
    return columns or ["value"]
