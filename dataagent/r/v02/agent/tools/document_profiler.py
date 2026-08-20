from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pandas as pd

from ... import dataagent_helper as helper
from ...context.llm_agent import agentic_completion_sync
from ...core.text import fenced_text
from ..deps import AgentDeps

_HELPER_ENV_LOCK = threading.RLock()
_DEFAULT_DB_PATH = "db/sub_db.sqlite"
_TEXT_PREVIEW_CHARS = 320


def build_document_profile_artifacts(
    deps: AgentDeps,
    *,
    source_name_or_doc_path: str,
    target_fields: Mapping[str, Sequence[str]] | None = None,
    artifact_prefix: str = "document_profile",
    max_candidates_per_record_field: int = 5,
    build_agent_field_vector: bool = True,
) -> str:
    """Create source-record and field-candidate artifacts for a document-backed source."""
    source_name_or_doc_path = source_name_or_doc_path.strip()
    if not source_name_or_doc_path:
        return _markdown_error("source_name_or_doc_path is required.")

    artifact_dir = deps.resolved_work_dir() / "doc_profile"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prefix = _safe_artifact_prefix(artifact_prefix or source_name_or_doc_path)

    with _helper_environment(deps):
        source_catalog = helper.inspect_source_availability(None, _DEFAULT_DB_PATH)
        source_matches = helper.inspect_source_availability(source_name_or_doc_path, _DEFAULT_DB_PATH)
        doc_path, source_resolution = _resolve_doc_path(source_name_or_doc_path, source_matches, source_catalog)
        if not doc_path:
            return _render_unresolved_source(source_name_or_doc_path, source_matches)

        records, record_population_mode = _bundle_records_for_profile(doc_path)
        raw_records = helper.read_doc_records(doc_path, _DEFAULT_DB_PATH)
        profile = _source_profile(
            source_name_or_doc_path=source_name_or_doc_path,
            doc_path=doc_path,
            source_resolution=source_resolution,
            source_matches=source_matches,
            raw_records=raw_records,
            records=records,
            record_population_mode=record_population_mode,
        )
        records_artifact = _write_records_artifact(artifact_dir, prefix, records)
        profile_artifact = _write_json_artifact(artifact_dir / f"{prefix}_profile.json", profile)

        normalized_fields = _normalize_target_fields(target_fields)
        candidates = _build_candidate_rows(
            records,
            normalized_fields,
            max_candidates_per_record_field=max_candidates_per_record_field,
        )
        candidate_artifact = ""
        coverage_artifact = ""
        missing_artifact = ""
        agent_vector_artifact = ""
        agent_review_artifact = ""
        coverage_rows: list[dict[str, Any]] = []
        missing_rows: list[dict[str, Any]] = []
        agent_coverage_rows: list[dict[str, Any]] = []
        if normalized_fields:
            candidate_artifact = _write_candidates_artifact(artifact_dir, prefix, candidates)
            coverage_rows = _field_coverage_rows(records, candidates, normalized_fields)
            missing_rows = _field_missing_rows(records, candidates, normalized_fields)
            coverage_artifact = _write_dataframe_artifact(
                artifact_dir / f"{prefix}_field_coverage.csv",
                pd.DataFrame(coverage_rows),
            )
            missing_artifact = _write_dataframe_artifact(
                artifact_dir / f"{prefix}_missing_records.csv",
                pd.DataFrame(missing_rows),
            )
            if build_agent_field_vector:
                agent_vector, agent_reviews = _build_agent_field_vector(deps, records, normalized_fields)
                if not agent_vector.empty:
                    agent_vector_artifact = _write_dataframe_artifact(
                        artifact_dir / f"{prefix}_agent_field_vector.csv",
                        agent_vector,
                    )
                    agent_coverage_rows = _agent_field_coverage_rows(agent_vector, normalized_fields)
                if agent_reviews:
                    agent_review_artifact = _write_json_artifact(
                        artifact_dir / f"{prefix}_agent_field_reviews.json",
                        {"batches": agent_reviews},
                    )

    return _render_profile_markdown(
        profile=profile,
        target_fields=normalized_fields,
        coverage_rows=coverage_rows,
        agent_coverage_rows=agent_coverage_rows,
        artifacts={
            "profile": profile_artifact,
            "records": records_artifact,
            "field_candidates": candidate_artifact,
            "field_coverage": coverage_artifact,
            "missing_records": missing_artifact,
            "agent_field_vector": agent_vector_artifact,
            "agent_field_reviews": agent_review_artifact,
        },
    )


@contextmanager
def _helper_environment(deps: AgentDeps) -> Any:
    values = {
        "CONTEXT_DIR": str(deps.context_dir.resolve()),
        "TASK_DIR": str(deps.task_dir.resolve()),
        "OUTPUT_DIR": str(deps.resolved_work_dir().resolve()),
        "PREDICTION_DIR": str(deps.output_dir.resolve()),
    }
    with _HELPER_ENV_LOCK:
        previous = {key: os.environ.get(key) for key in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _resolve_doc_path(
    source_name_or_doc_path: str,
    source_matches: pd.DataFrame,
    source_catalog: pd.DataFrame | None = None,
) -> tuple[str, str]:
    if source_name_or_doc_path.startswith("doc/"):
        exact_or_alias = _resolve_direct_doc_path_alias(source_name_or_doc_path, source_matches, source_catalog)
        if exact_or_alias:
            return exact_or_alias
        return source_name_or_doc_path, "input_doc_path"
    if source_matches.empty:
        return "", "no_source_match"
    doc_matches = source_matches[source_matches["source_kind"].astype(str) == "document_source"].copy()
    if doc_matches.empty:
        return "", "no_document_source_match"

    exact = doc_matches[
        (doc_matches["doc_path"].astype(str) == source_name_or_doc_path)
        | (doc_matches["table_hint"].astype(str) == source_name_or_doc_path)
        | (doc_matches["name"].astype(str) == source_name_or_doc_path)
    ]
    if len(exact) == 1:
        return str(exact.iloc[0]["doc_path"]), "exact_document_source_match"
    if len(doc_matches) == 1:
        return str(doc_matches.iloc[0]["doc_path"]), "single_document_source_match"
    return "", f"ambiguous_document_source_matches:{len(doc_matches)}"


def _resolve_direct_doc_path_alias(
    doc_path: str,
    source_matches: pd.DataFrame,
    source_catalog: pd.DataFrame | None,
) -> tuple[str, str] | None:
    doc_rows = _document_source_rows(source_matches)
    exact = _doc_rows_matching_path(doc_rows, doc_path)
    if len(exact) == 1:
        return str(exact.iloc[0]["doc_path"]), "input_doc_path"

    catalog_rows = _document_source_rows(source_catalog)
    exact = _doc_rows_matching_path(catalog_rows, doc_path)
    if len(exact) == 1:
        return str(exact.iloc[0]["doc_path"]), "catalog_doc_path_match"

    alias_paths = _doc_path_aliases(doc_path)
    alias = catalog_rows[catalog_rows["doc_path"].astype(str).isin(alias_paths)]
    if len(alias) == 1:
        return str(alias.iloc[0]["doc_path"]), "document_path_alias_match"

    stem = Path(doc_path).stem
    if stem:
        stem_matches = catalog_rows[
            catalog_rows["doc_path"].astype(str).map(lambda value: Path(value).stem == stem)
            | (catalog_rows["table_hint"].astype(str) == stem)
        ]
        if len(stem_matches) == 1:
            return str(stem_matches.iloc[0]["doc_path"]), "document_stem_alias_match"
    return None


def _document_source_rows(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty or "source_kind" not in frame.columns:
        return pd.DataFrame(columns=["source_kind", "name", "table_hint", "doc_path", "row_count", "columns"])
    return frame[frame["source_kind"].astype(str) == "document_source"].copy()


def _doc_rows_matching_path(rows: pd.DataFrame, doc_path: str) -> pd.DataFrame:
    if rows.empty or "doc_path" not in rows.columns:
        return rows
    return rows[rows["doc_path"].astype(str) == doc_path]


def _doc_path_aliases(doc_path: str) -> set[str]:
    path = Path(doc_path)
    aliases = {doc_path}
    if path.suffix.lower() in {".pdf", ".docx", ".xlsx", ".pptx"}:
        aliases.add(path.with_suffix(".md").as_posix())
    return aliases


def _bundle_records_for_profile(doc_path: str) -> tuple[pd.DataFrame, str]:
    keyed_records = helper.bundle_doc_records_by_key(doc_path, _DEFAULT_DB_PATH)
    if not keyed_records.empty:
        return keyed_records, "keyed_records"

    fallback_records = helper.bundle_doc_records_by_key(doc_path, _DEFAULT_DB_PATH, include_unkeyed=True)
    if not fallback_records.empty:
        return fallback_records, "unkeyed_fallback"
    return fallback_records, "empty"


def _source_profile(
    *,
    source_name_or_doc_path: str,
    doc_path: str,
    source_resolution: str,
    source_matches: pd.DataFrame,
    raw_records: pd.DataFrame,
    records: pd.DataFrame,
    record_population_mode: str,
) -> dict[str, Any]:
    return {
        "source_name_or_doc_path": source_name_or_doc_path,
        "doc_path": doc_path,
        "source_resolution": source_resolution,
        "record_population_mode": record_population_mode,
        "source_match_count": int(len(source_matches)),
        "raw_record_count": int(len(raw_records)),
        "bundled_record_count": int(len(records)),
        "raw_record_columns": list(raw_records.columns),
        "bundled_record_columns": list(records.columns),
        "empty_bundled_record_count": _empty_text_count(records),
        "section_count": _nunique_text(records, "section_titles"),
        "sample_record_keys": _sample_values(records, "record_key"),
        "sample_section_titles": _sample_values(records, "section_titles"),
    }


def _write_records_artifact(artifact_dir: Path, prefix: str, records: pd.DataFrame) -> str:
    if records.empty:
        return _write_dataframe_artifact(artifact_dir / f"{prefix}_records.csv", records)
    output = records.copy()
    if "text" in output.columns:
        output["text_preview"] = output["text"].map(lambda value: _truncate_text(value, _TEXT_PREVIEW_CHARS))
        output = output.drop(columns=["text"])
    return _write_dataframe_artifact(artifact_dir / f"{prefix}_records.csv", output)


def _build_candidate_rows(
    records: pd.DataFrame,
    target_fields: dict[str, list[str]],
    *,
    max_candidates_per_record_field: int,
) -> pd.DataFrame:
    candidate_frames: list[pd.DataFrame] = []
    if records.empty or not target_fields:
        return pd.DataFrame(columns=_candidate_columns())

    for field_name, terms in target_fields.items():
        for kind, frame in (
            ("number", helper.extract_doc_number_candidates(records, terms, _DEFAULT_DB_PATH)),
            ("label", helper.extract_doc_label_value_candidates(records, terms, _DEFAULT_DB_PATH)),
        ):
            if frame.empty:
                continue
            candidates = frame.copy()
            candidates.insert(0, "field_name", field_name)
            candidates.insert(1, "candidate_kind", kind)
            candidates["status"] = "candidate_needs_agent_review"
            candidates["candidate_value"] = candidates.apply(_candidate_value, axis=1)
            candidates["target_terms"] = " | ".join(terms)
            candidates = _limit_candidates(candidates, limit=max_candidates_per_record_field)
            candidate_frames.append(candidates)

    if not candidate_frames:
        return pd.DataFrame(columns=_candidate_columns())
    combined = pd.concat(candidate_frames, ignore_index=True, sort=False)
    for column in _candidate_columns():
        if column not in combined.columns:
            combined[column] = ""
    return combined[_candidate_columns()]


def _candidate_columns() -> list[str]:
    return [
        "field_name",
        "candidate_kind",
        "record_key",
        "source_order",
        "candidate_value",
        "raw_value",
        "numeric_value",
        "value",
        "unit",
        "confidence",
        "target_score",
        "binding_score",
        "finality_score",
        "id_like_score",
        "status",
        "target_terms",
        "years",
        "section_title",
        "evidence",
        "left_context",
        "right_context",
        "paragraph_id",
        "number_mention_id",
        "label_phrase",
    ]


def _limit_candidates(candidates: pd.DataFrame, *, limit: int) -> pd.DataFrame:
    limit = max(1, min(int(limit), 20))
    sort_columns = [
        column
        for column in [
            "field_name",
            "record_key",
            "confidence",
            "target_score",
            "binding_score",
            "finality_score",
            "source_order",
            "paragraph_id",
            "number_mention_id",
        ]
        if column in candidates.columns
    ]
    descending_columns = {"confidence", "target_score", "binding_score", "finality_score"}
    ascending = [column not in descending_columns for column in sort_columns]
    ordered = candidates.sort_values(sort_columns, ascending=ascending, kind="stable") if sort_columns else candidates
    return ordered.groupby(["field_name", "record_key"], dropna=False, sort=False).head(limit).reset_index(drop=True)


def _candidate_value(row: pd.Series) -> str:
    for column in ("raw_value", "value", "numeric_value"):
        value = row.get(column)
        if value is not None and not (isinstance(value, float) and pd.isna(value)):
            text = str(value).strip()
            if text:
                return text
    return ""


def _field_coverage_rows(
    records: pd.DataFrame,
    candidates: pd.DataFrame,
    target_fields: dict[str, list[str]],
) -> list[dict[str, Any]]:
    total_records = int(records["record_key"].nunique()) if "record_key" in records.columns else int(len(records))
    rows: list[dict[str, Any]] = []
    for field_name, terms in target_fields.items():
        field_candidates = candidates[candidates["field_name"] == field_name] if not candidates.empty else candidates
        candidate_record_count = (
            int(field_candidates["record_key"].dropna().astype(str).nunique()) if not field_candidates.empty else 0
        )
        rows.append(
            {
                "field_name": field_name,
                "target_terms": " | ".join(terms),
                "source_record_count": total_records,
                "records_with_candidates": candidate_record_count,
                "missing_record_count": max(total_records - candidate_record_count, 0),
                "candidate_row_count": int(len(field_candidates)),
                "note": "candidate coverage only; final field binding requires agent review",
            }
        )
    return rows


def _field_missing_rows(
    records: pd.DataFrame,
    candidates: pd.DataFrame,
    target_fields: dict[str, list[str]],
) -> list[dict[str, Any]]:
    if "record_key" not in records.columns:
        return []
    all_keys = [str(value) for value in records["record_key"].tolist()]
    rows: list[dict[str, Any]] = []
    for field_name in target_fields:
        if candidates.empty:
            candidate_keys: set[str] = set()
        else:
            field_candidates = candidates[candidates["field_name"] == field_name]
            candidate_keys = set(field_candidates["record_key"].dropna().astype(str).tolist())
        for record_key in all_keys:
            if record_key not in candidate_keys:
                rows.append({"field_name": field_name, "record_key": record_key, "status": "no_candidate_found"})
    return rows


def _build_agent_field_vector(
    deps: AgentDeps,
    records: pd.DataFrame,
    target_fields: dict[str, list[str]],
    *,
    max_records: int = 60,
    batch_size: int = 8,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    columns = _agent_field_vector_columns(target_fields)
    if records.empty or not target_fields or "text" not in records.columns:
        return pd.DataFrame(columns=columns), []

    ordered_records = (
        records.sort_values("source_order", kind="stable") if "source_order" in records.columns else records
    )
    review_records = ordered_records.head(max(1, max_records)).copy()
    rows_by_key: dict[str, dict[str, Any]] = {}
    review_logs: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(
        _batched_records(review_records, batch_size=max(1, min(batch_size, 12))), start=1
    ):
        prompt = _agent_field_vector_prompt(deps.question, target_fields, batch)
        try:
            content = agentic_completion_sync(
                deps.llm_config.output_field_reviewer.model,
                content=prompt,
                system_prompt=_AGENT_FIELD_VECTOR_SYSTEM_PROMPT,
                max_tokens=4096,
                timeout_seconds=deps.llm_config.output_field_reviewer.timeout_seconds,
            )
            payload = _parse_json_object(content)
            review_logs.append(
                {
                    "batch_index": batch_index,
                    "record_keys": [record["record_key"] for record in batch],
                    "status": "success",
                    "raw_response": content,
                }
            )
        except Exception as error:
            review_logs.append(
                {
                    "batch_index": batch_index,
                    "record_keys": [record["record_key"] for record in batch],
                    "status": "failed",
                    "error": str(error)[:500],
                }
            )
            continue

        for reviewed_row in payload.get("rows", []):
            if not isinstance(reviewed_row, Mapping):
                continue
            record_key = str(reviewed_row.get("record_key") or "").strip()
            if not record_key:
                continue
            rows_by_key[record_key] = _normalize_agent_row(reviewed_row, target_fields)

    output_rows: list[dict[str, Any]] = []
    for record in review_records.to_dict("records"):
        record_key = str(record.get("record_key") or "")
        row = {
            "record_key": record_key,
            "source_order": record.get("source_order", ""),
            "agent_status": "reviewed" if record_key in rows_by_key else "not_reviewed",
        }
        row.update(rows_by_key.get(record_key, _blank_agent_values(target_fields)))
        output_rows.append(row)
    return pd.DataFrame(output_rows, columns=columns), review_logs


_AGENT_FIELD_VECTOR_SYSTEM_PROMPT = """
You review document-source records and build a source-backed field vector.

Rules:
- Return JSON only.
- Use only the supplied record text. Do not aggregate, sum, infer, normalize, or use outside knowledge.
- Preserve one output row per supplied record_key.
- If a requested field is stated for that record, copy the source value exactly as a plain cell value. Omit common unit suffixes
  only when the value is a standalone numeric amount followed by the unit in text.
- If a requested numeric value is expressed only approximately, rounded, or vaguely (for example "about", "around",
  "approximately", "约", "约为", "大约", "左右", "近", or "roughly"), do not label it as exact source_backed when the
  record also contains exact related values that could change the final numeric cell. Return the approximate source text
  with status "uncertain" or leave the requested field blank if the exact requested value is not stated, and mention the
  exact related values in `scope_note`.
- For percent, rate, ratio, share, or proportion values, copy the source display value and evidence; finalization code
  owns any required scale conversion. Do not guess whether a percent display should be written as percent points or a
  fractional ratio.
- If a field is not stated for that record, use an empty string and status "missing_in_record".
- If the supplied record text is only a generated section/header label, broad period/range overview, metadata/context
  note, or narrative overview and does not itself carry a logical data observation for the requested field, use an empty
  string and status "non_observation". Explain why in `scope_note`.
- Treat broad words such as national, domestic, country, industry, global, total, or overall as possible metric/source labels
  until the record text or question explicitly makes them row filters or aggregate instructions.
- If the record is about a province, city, region, company, fund, or other lower-grain entity and it contains the requested
  metric values, extract the lower-grain record values; do not search for a higher-grain aggregate inside this row.
- Prefer final/revised/audited values over preliminary, draft, estimated, mistaken, or superseded values.
- Respect qualifiers in the requested field and target terms, such as before/pre/previous, after/post/subsequent,
  current, final, total, daily, weekly, monthly, or cumulative. Do not use a sibling value with the opposite qualifier
  just because it appears near the requested value.

JSON shape:
{
  "rows": [
    {
      "record_key": "source record key",
      "values": {"field_name": "value or empty string"},
      "evidence": {"field_name": "short source phrase or empty string"},
      "status": {"field_name": "source_backed|missing_in_record|uncertain|non_observation"},
      "scope_note": "short note on metric-label vs row-scope interpretation"
    }
  ]
}
""".strip()


def _agent_field_vector_prompt(
    question: str,
    target_fields: dict[str, list[str]],
    records: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "question": question,
        "target_fields": target_fields,
        "record_population_contract": (
            "Each input record is an in-scope source record. Extract the requested fields for each record and preserve "
            "blank values where the source text does not state a field."
        ),
        "records": [
            {
                "record_key": str(record.get("record_key") or ""),
                "source_order": record.get("source_order", ""),
                "text": str(record.get("text") or ""),
            }
            for record in records
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _batched_records(records: pd.DataFrame, *, batch_size: int) -> list[list[dict[str, Any]]]:
    raw_records = records.to_dict("records")
    return [raw_records[index : index + batch_size] for index in range(0, len(raw_records), batch_size)]


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(text[start : end + 1])
    return payload if isinstance(payload, dict) else {}


def _normalize_agent_row(
    row: Mapping[str, Any],
    target_fields: dict[str, list[str]],
) -> dict[str, Any]:
    values_obj = row.get("values")
    evidence_obj = row.get("evidence")
    statuses_obj = row.get("status")
    values = cast(Mapping[str, Any], values_obj) if isinstance(values_obj, Mapping) else {}
    evidence = cast(Mapping[str, Any], evidence_obj) if isinstance(evidence_obj, Mapping) else {}
    statuses = cast(Mapping[str, Any], statuses_obj) if isinstance(statuses_obj, Mapping) else {}
    normalized = _blank_agent_values(target_fields)
    for field_name in target_fields:
        normalized[field_name] = _source_cell(values.get(field_name, ""))
        normalized[f"{field_name}__evidence"] = _source_cell(evidence.get(field_name, ""))
        normalized[f"{field_name}__status"] = _source_cell(statuses.get(field_name, ""))
    normalized["scope_note"] = _source_cell(row.get("scope_note", ""))
    return normalized


def _blank_agent_values(target_fields: dict[str, list[str]]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for field_name in target_fields:
        row[field_name] = ""
        row[f"{field_name}__evidence"] = ""
        row[f"{field_name}__status"] = "missing_in_record"
    row["scope_note"] = ""
    return row


def _source_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _agent_field_vector_columns(target_fields: dict[str, list[str]]) -> list[str]:
    columns = ["record_key", "source_order"]
    for field_name in target_fields:
        columns.extend([field_name, f"{field_name}__evidence", f"{field_name}__status"])
    columns.extend(["scope_note", "agent_status"])
    return columns


def _agent_field_coverage_rows(
    agent_vector: pd.DataFrame,
    target_fields: dict[str, list[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_records = int(len(agent_vector))
    for field_name in target_fields:
        if field_name not in agent_vector.columns:
            present = 0
            uncertain = 0
        else:
            present = int(agent_vector[field_name].fillna("").astype(str).str.strip().ne("").sum())
            status_column = f"{field_name}__status"
            uncertain = (
                int(agent_vector[status_column].fillna("").astype(str).str.contains("uncertain", case=False).sum())
                if status_column in agent_vector.columns
                else 0
            )
        rows.append(
            {
                "field_name": field_name,
                "source_record_count": total_records,
                "records_with_agent_values": present,
                "uncertain_record_count": uncertain,
                "missing_record_count": max(total_records - present, 0),
            }
        )
    return rows


def _write_candidates_artifact(artifact_dir: Path, prefix: str, candidates: pd.DataFrame) -> str:
    return _write_dataframe_artifact(artifact_dir / f"{prefix}_field_candidates.csv", candidates)


def _write_dataframe_artifact(path: Path, frame: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return _relative_output_path(path)


def _write_json_artifact(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return _relative_output_path(path)


def _relative_output_path(path: Path) -> str:
    output_dir = Path(os.environ.get("OUTPUT_DIR", path.parent)).resolve()
    try:
        return path.resolve().relative_to(output_dir).as_posix()
    except ValueError:
        return path.as_posix()


def _normalize_target_fields(target_fields: Mapping[str, Sequence[str]] | None) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    for field_name, terms in (target_fields or {}).items():
        key = str(field_name).strip()
        if not key:
            continue
        term_values = [str(term).strip() for term in terms if str(term).strip()]
        if key not in term_values:
            term_values.insert(0, key)
        normalized[key] = term_values[:12]
    return normalized


def _safe_artifact_prefix(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    text = text.strip("._-")
    return (text or "document_profile")[:80]


def _empty_text_count(records: pd.DataFrame) -> int:
    if records.empty or "text" not in records.columns:
        return 0
    return int(records["text"].fillna("").astype(str).str.strip().eq("").sum())


def _nunique_text(frame: pd.DataFrame, column: str) -> int:
    if frame.empty or column not in frame.columns:
        return 0
    return int(frame[column].fillna("").astype(str).nunique())


def _sample_values(frame: pd.DataFrame, column: str, *, limit: int = 8) -> list[str]:
    if frame.empty or column not in frame.columns:
        return []
    return [str(value) for value in frame[column].dropna().astype(str).head(limit).tolist()]


def _truncate_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _render_profile_markdown(
    *,
    profile: Mapping[str, Any],
    target_fields: Mapping[str, Sequence[str]],
    coverage_rows: Sequence[Mapping[str, Any]],
    agent_coverage_rows: Sequence[Mapping[str, Any]],
    artifacts: Mapping[str, str],
) -> str:
    lines = [
        "## Document Profile Artifacts",
        "",
        f"- doc_path: `{profile.get('doc_path', '')}`",
        f"- source_resolution: `{profile.get('source_resolution', '')}`",
        f"- record_population_mode: `{profile.get('record_population_mode', '')}`",
        f"- raw_record_count: {profile.get('raw_record_count', 0)}",
        f"- bundled_record_count: {profile.get('bundled_record_count', 0)}",
        f"- empty_bundled_record_count: {profile.get('empty_bundled_record_count', 0)}",
        "",
        "### artifacts",
    ]
    for label, path in artifacts.items():
        if path:
            lines.append(f"- {label}: `{path}`")
    if target_fields:
        lines.extend(["", "### target_fields"])
        for field_name, terms in target_fields.items():
            lines.append(f"- `{field_name}`: {' | '.join(terms)}")
    if coverage_rows:
        lines.extend(["", "### coverage"])
        for row in coverage_rows:
            lines.append(
                "- "
                f"`{row.get('field_name', '')}`: "
                f"{row.get('records_with_candidates', 0)}/{row.get('source_record_count', 0)} records with candidates; "
                f"candidate_rows={row.get('candidate_row_count', 0)}"
            )
    if agent_coverage_rows:
        lines.extend(["", "### agent_field_vector_coverage"])
        for row in agent_coverage_rows:
            lines.append(
                "- "
                f"`{row.get('field_name', '')}`: "
                f"{row.get('records_with_agent_values', 0)}/{row.get('source_record_count', 0)} records with "
                f"agent-reviewed values; uncertain={row.get('uncertain_record_count', 0)}; "
                f"missing={row.get('missing_record_count', 0)}"
            )
    lines.extend(
        [
            "",
            "### next_action",
            "Use the artifacts as evidence, not as an automatic answer. Inspect candidate evidence for requested field "
            "binding, preserve the source record population for direct field-vector questions, and write final CSVs "
            "from source data or these artifacts only after the selected fields are source-backed. If "
            "`agent_field_vector` exists, start from that review table, verify any uncertain or blank cells against "
            "the candidate evidence, and do not treat broad metric/source words as a missing higher-scope aggregate "
            "unless the question or source provides an explicit aggregate row. Before reducing the row count to latest, "
            "current, first, max/min, or a representative row, quote the exact task-local phrase that requests that "
            "selection; otherwise keep the source-record rows from the field-vector artifact.",
        ]
    )
    return "\n".join(lines)


def _render_unresolved_source(source_name_or_doc_path: str, source_matches: pd.DataFrame) -> str:
    preview = source_matches.head(10).to_string(index=False) if not source_matches.empty else "(no matches)"
    return "\n".join(
        [
            "## Document Profile Artifacts",
            "",
            "- status: unresolved_source",
            f"- requested_source: `{source_name_or_doc_path}`",
            "",
            "### source_matches",
            fenced_text(preview),
            "",
            "### next_action",
            "Use grep_task/read_task to identify the exact document source. Do not substitute a proxy source unless "
            "task-local evidence proves source owner, grain, unit, and role equivalence.",
        ]
    )


def _markdown_error(message: str) -> str:
    return "\n".join(["## Document Profile Artifacts", "", "- status: error", f"- message: {message}"])
