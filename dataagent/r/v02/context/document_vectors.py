from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from chromadb import PersistentClient
from chromadb.config import Settings

from ..config.constants import DEFAULT_EMBEDDING_MODEL_PATH, EMBEDDING_MODEL_PATH_ENV

VECTOR_STORE_DIRNAME = "document_vector_store"
CHROMA_DIRNAME = "chroma"
METADATA_FILENAME = "metadata.json"
COLLECTION_NAME = "document_evidence"
EMBEDDING_BATCH_SIZE = 64
QUERY_RESULT_LIMIT = 96
METADATA_TEXT_LIMIT = 1_500
METADATA_KEYS = {
    "frame_image_name",
    "timestamp_seconds",
    "segment_seconds",
    "source_video",
    "frame_count",
    "duration_seconds",
    "raw_candidate_count",
    "skipped_near_duplicate_count",
}


class EmbeddingModel(Protocol):
    def encode(self, sentences: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class VectorDocumentCandidate:
    id: str
    kind: str
    database_path: str
    doc_path: str
    location: str
    text: str
    search_text: str


@dataclass(frozen=True)
class VectorDocumentMatch:
    kind: str
    database_path: str
    doc_path: str
    location: str
    score: float
    text: str
    search_text: str


def build_document_vector_store(
    *,
    task_dir: Path,
    context_dir: Path,
    sqlite_path: Path,
) -> Path | None:
    candidates = _document_candidates(context_dir=context_dir, sqlite_path=sqlite_path)
    store_dir = document_vector_store_dir(task_dir)
    if not candidates:
        return None

    model = _embedding_model()
    if model is None:
        return None

    store_dir.mkdir(parents=True, exist_ok=True)
    collection = _collection(store_dir)
    existing_ids = _existing_collection_ids(collection)
    if existing_ids:
        collection.delete(ids=existing_ids)

    for batch in _batches(candidates, EMBEDDING_BATCH_SIZE):
        embeddings = _passage_embeddings(model, [candidate.search_text for candidate in batch])
        if not embeddings:
            continue
        collection.add(
            ids=[candidate.id for candidate in batch],
            documents=[candidate.search_text for candidate in batch],
            embeddings=embeddings,
            metadatas=[_candidate_metadata(candidate) for candidate in batch],
        )

    metadata = {
        "collection": COLLECTION_NAME,
        "candidate_count": len(candidates),
        "sqlite_path": sqlite_path.relative_to(context_dir).as_posix()
        if _is_relative_to(sqlite_path, context_dir)
        else str(sqlite_path),
    }
    (store_dir / METADATA_FILENAME).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return store_dir


def query_document_vector_store(
    *,
    task_dir: Path,
    query: str,
    n_results: int = QUERY_RESULT_LIMIT,
) -> list[VectorDocumentMatch]:
    store_dir = document_vector_store_dir(task_dir)
    if not (store_dir / METADATA_FILENAME).is_file():
        return []

    model = _embedding_model()
    if model is None:
        return []

    query_embedding = _query_embedding(model, query)
    if not query_embedding:
        return []

    try:
        result = _collection(store_dir).query(
            query_embeddings=[query_embedding],
            n_results=max(1, n_results),
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []
    return _matches_from_chroma_result(result)


def document_vector_store_dir(task_dir: Path) -> Path:
    return task_dir / VECTOR_STORE_DIRNAME


def _document_candidates(*, context_dir: Path, sqlite_path: Path) -> list[VectorDocumentCandidate]:
    if not sqlite_path.is_file():
        return []
    database_path = sqlite_path.relative_to(context_dir).as_posix() if _is_relative_to(sqlite_path, context_dir) else ""
    try:
        with sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True) as connection:
            candidates = [
                *_key_value_candidates(connection, database_path),
                *_record_candidates(connection, database_path),
                *_paragraph_candidates(connection, database_path),
            ]
    except sqlite3.Error:
        return []
    return candidates


def _key_value_candidates(connection: sqlite3.Connection, database_path: str) -> list[VectorDocumentCandidate]:
    if not _has_table(connection, "_doc_key_values"):
        return []
    rows = connection.execute(
        """
        select key_value_id, doc_path, section_title, line_number, key, value, context
        from _doc_key_values
        order by doc_path, line_number, key_value_id
        """
    ).fetchall()
    candidates: list[VectorDocumentCandidate] = []
    for key_value_id, doc_path, section_title, line_number, key, value, context in rows:
        if str(key).strip().casefold() in METADATA_KEYS:
            continue
        text = f"{key}: {value}"
        if context:
            text = f"{text} | {context}"
        nearby = _nearby_paragraph_text(connection, str(doc_path), int(line_number or 0))
        search_text = "\n".join(part for part in (doc_path, section_title, text, nearby) if part)
        candidates.append(
            VectorDocumentCandidate(
                id=f"key_value:{key_value_id}",
                kind="key_value",
                database_path=database_path,
                doc_path=str(doc_path),
                location=f"line {line_number} / {section_title}",
                text=_compact_text(text if not nearby else f"{text} | nearby: {nearby}"),
                search_text=search_text,
            )
        )
    return candidates


def _record_candidates(connection: sqlite3.Connection, database_path: str) -> list[VectorDocumentCandidate]:
    if not _has_table(connection, "_doc_records"):
        return []
    rows = connection.execute(
        """
        select record_id, doc_path, section_title, source_page, start_line, record_label, record_key, text
        from _doc_records
        order by doc_path, record_id
        """
    ).fetchall()
    candidates: list[VectorDocumentCandidate] = []
    for record_id, doc_path, section_title, source_page, start_line, record_label, record_key, text in rows:
        nearby = _nearby_paragraph_text(connection, str(doc_path), int(start_line or 0))
        rendered_text = str(text)
        if nearby:
            rendered_text = f"{rendered_text} | nearby: {nearby}"
        label_text = " ".join(part for part in (str(record_label or ""), str(record_key or "")) if part)
        search_text = "\n".join(part for part in (doc_path, section_title, label_text, str(text), nearby) if part)
        page_text = f"page {source_page}" if source_page else "page unknown"
        candidates.append(
            VectorDocumentCandidate(
                id=f"record:{record_id}",
                kind="record",
                database_path=database_path,
                doc_path=str(doc_path),
                location=f"record {record_id} / {page_text} / line {start_line} / {section_title}",
                text=_compact_text(rendered_text),
                search_text=search_text,
            )
        )
    return candidates


def _paragraph_candidates(connection: sqlite3.Connection, database_path: str) -> list[VectorDocumentCandidate]:
    if not _has_table(connection, "_doc_paragraphs"):
        return []
    rows = connection.execute(
        """
        select paragraph_id, doc_path, section_title, start_line, text
        from _doc_paragraphs
        order by doc_path, paragraph_id
        """
    ).fetchall()
    candidates: list[VectorDocumentCandidate] = []
    for paragraph_id, doc_path, section_title, start_line, text in rows:
        search_text = "\n".join(part for part in (doc_path, section_title, text) if part)
        candidates.append(
            VectorDocumentCandidate(
                id=f"paragraph:{paragraph_id}",
                kind="paragraph",
                database_path=database_path,
                doc_path=str(doc_path),
                location=f"paragraph {paragraph_id} / line {start_line} / {section_title}",
                text=_compact_text(str(text)),
                search_text=search_text,
            )
        )
    return candidates


def _candidate_metadata(candidate: VectorDocumentCandidate) -> dict[str, str | int | float | bool]:
    return {
        "kind": candidate.kind,
        "database_path": candidate.database_path,
        "doc_path": candidate.doc_path,
        "location": candidate.location,
        "text": _compact_text(candidate.text, limit=METADATA_TEXT_LIMIT),
    }


def _collection(store_dir: Path) -> Any:
    client = PersistentClient(
        path=str(store_dir / CHROMA_DIRNAME),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _existing_collection_ids(collection: Any) -> list[str]:
    try:
        result = collection.get(include=[])
    except Exception:
        return []
    ids = result.get("ids") if isinstance(result, dict) else None
    return [str(value) for value in ids] if isinstance(ids, list) else []


@lru_cache(maxsize=1)
def _embedding_model() -> EmbeddingModel | None:
    model_path = Path(os.environ.get(EMBEDDING_MODEL_PATH_ENV, DEFAULT_EMBEDDING_MODEL_PATH))
    if not model_path.exists():
        return None
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(str(model_path))
    except Exception:
        return None


def _passage_embeddings(model: EmbeddingModel, documents: Sequence[str]) -> list[list[float]]:
    try:
        embeddings = model.encode(
            [f"passage: {document}" for document in documents],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
    except Exception:
        return []
    return [_as_vector(embedding) for embedding in embeddings]


def _query_embedding(model: EmbeddingModel, query: str) -> list[float]:
    try:
        embedding = model.encode(f"query: {query}", show_progress_bar=False, normalize_embeddings=True)
    except Exception:
        return []
    return _as_vector(embedding)


def _as_vector(value: object) -> list[float]:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        return []
    vector: list[float] = []
    for item in value:
        if not isinstance(item, str | int | float):
            return []
        vector.append(float(item))
    return vector


def _matches_from_chroma_result(result: Any) -> list[VectorDocumentMatch]:
    if not isinstance(result, dict):
        return []
    documents = _first_result_list(result.get("documents"))
    metadatas = _first_result_list(result.get("metadatas"))
    distances = _first_result_list(result.get("distances"))
    matches: list[VectorDocumentMatch] = []
    for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
        if not isinstance(metadata, dict):
            continue
        matches.append(
            VectorDocumentMatch(
                kind=str(metadata.get("kind") or ""),
                database_path=str(metadata.get("database_path") or ""),
                doc_path=str(metadata.get("doc_path") or ""),
                location=str(metadata.get("location") or ""),
                score=_distance_to_score(distance),
                text=str(metadata.get("text") or ""),
                search_text=str(document or ""),
            )
        )
    return matches


def _first_result_list(value: object) -> list[Any]:
    if isinstance(value, list) and value and isinstance(value[0], list):
        return list(value[0])
    if isinstance(value, list):
        return value
    return []


def _distance_to_score(value: object) -> float:
    if not isinstance(value, int | float):
        return 0.0
    return 1.0 - float(value)


def _batches(values: Sequence[VectorDocumentCandidate], batch_size: int) -> Iterable[list[VectorDocumentCandidate]]:
    for index in range(0, len(values), batch_size):
        yield list(values[index : index + batch_size])


def _has_table(connection: sqlite3.Connection, table_name: str) -> bool:
    return (
        connection.execute(
            "select 1 from sqlite_master where type in ('table', 'view') and name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


def _nearby_paragraph_text(
    connection: sqlite3.Connection,
    doc_path: str,
    line_number: int,
    *,
    radius: int = 12,
) -> str:
    if line_number <= 0 or not _has_table(connection, "_doc_paragraphs"):
        return ""
    rows = connection.execute(
        """
        select text
        from _doc_paragraphs
        where doc_path = ?
          and start_line <= ?
          and end_line >= ?
        order by paragraph_id
        limit 3
        """,
        (doc_path, line_number + radius, line_number - radius),
    ).fetchall()
    return " ".join(_compact_text(str(row[0])) for row in rows if row and row[0])


def _compact_text(text: str, *, limit: int = 360) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 20].rstrip() + " ... [truncated]"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True
