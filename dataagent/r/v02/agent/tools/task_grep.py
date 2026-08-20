from __future__ import annotations

import json
from typing import Any

from ..deps import AgentDeps
from .context_grep import grep_context, read_context
from .source_grep import grep_sources, read_source

CONTEXT_TYPES = {
    "current_directory_files",
    "context_overview",
    "document_context",
    "movie_context",
    "question",
    "task_knowledge",
}
SOURCE_TYPES = {"sqlite_table", "document_source"}
_GREP_HISTORY_FILENAME = "grep_task_history.jsonl"
_READ_HISTORY_FILENAME = "read_task_history.jsonl"
_REPEATED_GREP_ABORT_COUNT = 3
_REPEATED_READ_ABORT_COUNT = 3


def grep_task(
    deps: AgentDeps,
    *,
    query: str,
    scopes: list[str] | None = None,
    types: list[str] | None = None,
    case_sensitive: bool = False,
    max_hits: int = 20,
) -> str:
    """Search prompt context and source catalog with one agent-facing tool."""
    requested_scopes = _requested_scopes(scopes)
    requested_types = {str(value).strip() for value in types or [] if str(value).strip()}
    repeated_warning = _repeated_grep_warning(
        deps,
        query=query,
        scopes=sorted(requested_scopes),
        types=sorted(requested_types),
        case_sensitive=case_sensitive,
    )
    if repeated_warning:
        return repeated_warning
    context_types = [value for value in requested_types if value in CONTEXT_TYPES] or None
    source_types = [value for value in requested_types if value in SOURCE_TYPES] or None

    hits: list[dict[str, Any]] = []
    remaining = max(1, int(max_hits or 20))

    if "context" in requested_scopes and (not requested_types or context_types):
        payload = _loads(
            grep_context(
                deps,
                query=query,
                context_types=context_types,
                case_sensitive=case_sensitive,
                max_hits=remaining,
            )
        )
        for hit in payload.get("hits", []):
            if not isinstance(hit, dict):
                continue
            hits.append(
                {
                    "ref": f"context:{hit.get('ref', '')}",
                    "kind": "context",
                    "type": str(hit.get("context_type") or ""),
                    "where": str(hit.get("where") or ""),
                    "text": str(hit.get("text") or ""),
                }
            )
        remaining = max(0, int(max_hits or 20) - len(hits))

    if remaining > 0 and "source" in requested_scopes and (not requested_types or source_types):
        payload = _loads(
            grep_sources(
                deps,
                query=query,
                source_types=source_types,
                case_sensitive=case_sensitive,
                max_hits=remaining,
            )
        )
        for hit in payload.get("hits", []):
            if not isinstance(hit, dict):
                continue
            source_type = str(hit.get("source_type") or "")
            source_hit = {
                "ref": str(hit.get("ref") or ""),
                "kind": "source",
                "type": source_type,
                "where": str(hit.get("where") or ""),
                "text": str(hit.get("text") or ""),
            }
            if source_type == "document_source":
                source_hit["next_action"] = _document_source_next_action()
            hits.append(source_hit)

    return json.dumps({"hits": hits[: max(1, int(max_hits or 20))]}, ensure_ascii=False, indent=2)


def _repeated_grep_warning(
    deps: AgentDeps,
    *,
    query: str,
    scopes: list[str],
    types: list[str],
    case_sensitive: bool,
) -> str:
    signature = {
        "query": " ".join(query.split()).casefold() if not case_sensitive else " ".join(query.split()),
        "scopes": scopes,
        "types": types,
        "case_sensitive": bool(case_sensitive),
    }
    path = deps.resolved_work_dir() / _GREP_HISTORY_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    prior: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                prior.append(payload)
    repeat_count = sum(1 for item in prior if item == signature)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(signature, ensure_ascii=False, separators=(",", ":")) + "\n")
    if repeat_count + 1 < _REPEATED_GREP_ABORT_COUNT:
        return ""
    return json.dumps(
        {
            "warning": "repeated_grep_task_query",
            "message": (
                "The same grep_task query/scope/type combination has already been used repeatedly in this attempt. "
                "Do not call grep_task with it again. Use the returned evidence from the earlier search, call "
                "read_task on a returned ref, switch to a focused run_python source/schema query, commit the missing "
                "source conflict, or finalize if the exact source and grain are already settled."
            ),
            "signature": signature,
            "hits": [],
        },
        ensure_ascii=False,
        indent=2,
    )


def read_task(
    deps: AgentDeps,
    *,
    ref: str,
    around: int = 5,
    max_chars: int = 4000,
) -> str:
    """Read a grep_task ref from either prompt context or source catalog."""
    value = str(ref).strip()
    repeated_warning = _repeated_read_warning(deps, ref=value, around=around, max_chars=max_chars)
    if repeated_warning:
        return repeated_warning
    if value.startswith("context:"):
        payload = _loads(read_context(deps, ref=value.removeprefix("context:"), around=around, max_chars=max_chars))
        if "error" in payload:
            fallback = _context_literal_ref_fallback(
                deps,
                literal=value.removeprefix("context:"),
                max_hits=10,
            )
            if fallback:
                return fallback
            return json.dumps(payload, ensure_ascii=False, indent=2)
        return json.dumps(
            {
                "ref": f"context:{payload.get('ref', '')}",
                "kind": "context",
                "type": str(payload.get("context_type") or ""),
                "where": str(payload.get("where") or ""),
                "text": str(payload.get("text") or ""),
            },
            ensure_ascii=False,
            indent=2,
        )
    if value.startswith("source:"):
        payload = _loads(read_source(deps, ref=value, max_chars=max_chars))
        if "error" in payload:
            fallback = _source_literal_ref_fallback(
                deps,
                literal=value.removeprefix("source:"),
                max_hits=10,
            )
            if fallback:
                return fallback
            return json.dumps(payload, ensure_ascii=False, indent=2)
        source_type = str(payload.get("source_type") or "")
        response = {
            "ref": str(payload.get("ref") or ""),
            "kind": "source",
            "type": source_type,
            "where": str(payload.get("where") or ""),
            "text": str(payload.get("text") or ""),
        }
        if source_type == "document_source":
            response["next_action"] = _document_source_next_action()
        else:
            response["next_action"] = (
                "Do not repeatedly read the same source ref. Use the schema above to run a focused run_python query or "
                "write the final CSV."
            )
        return json.dumps(response, ensure_ascii=False, indent=2)
    return json.dumps(
        {"error": "Invalid ref. Use a ref returned by grep_task, such as context:movie_context:line-42 or source:3."},
        ensure_ascii=False,
        indent=2,
    )


def _context_literal_ref_fallback(deps: AgentDeps, *, literal: str, max_hits: int) -> str:
    query = " ".join(str(literal).split())
    if not query:
        return ""
    payload = _loads(
        grep_context(
            deps,
            query=query,
            context_types=None,
            case_sensitive=False,
            max_hits=max_hits,
        )
    )
    hits: list[dict[str, Any]] = []
    for hit in payload.get("hits", []):
        if not isinstance(hit, dict):
            continue
        hits.append(
            {
                "ref": f"context:{hit.get('ref', '')}",
                "kind": "context",
                "type": str(hit.get("context_type") or ""),
                "where": str(hit.get("where") or ""),
                "text": str(hit.get("text") or ""),
            }
        )
    if not hits:
        return ""
    return json.dumps(
        {
            "warning": "invalid_context_ref_literal",
            "message": (
                "read_task context refs must be exact refs returned by grep_task, such as "
                "context:movie_context:line-42. The supplied value looked like a filename or context title, so I "
                "searched prompt context for that literal text instead. Use one returned ref exactly; do not call "
                "read_task again with the literal title."
            ),
            "literal": query,
            "hits": hits,
        },
        ensure_ascii=False,
        indent=2,
    )


def _source_literal_ref_fallback(deps: AgentDeps, *, literal: str, max_hits: int) -> str:
    query = " ".join(str(literal).split())
    if not query:
        return ""
    payload = _loads(
        grep_sources(
            deps,
            query=query,
            source_types=None,
            case_sensitive=False,
            max_hits=max_hits,
        )
    )
    hits: list[dict[str, Any]] = []
    for hit in payload.get("hits", []):
        if not isinstance(hit, dict):
            continue
        source_type = str(hit.get("source_type") or "")
        source_hit = {
            "ref": str(hit.get("ref") or ""),
            "kind": "source",
            "type": source_type,
            "where": str(hit.get("where") or ""),
            "text": str(hit.get("text") or ""),
        }
        if source_type == "document_source":
            source_hit["next_action"] = _document_source_next_action()
        hits.append(source_hit)
    if not hits:
        return _context_literal_ref_fallback(deps, literal=query, max_hits=max_hits)
    return json.dumps(
        {
            "warning": "invalid_source_ref_literal",
            "message": (
                "read_task source refs must be exact refs returned by grep_task, such as source:3. "
                "The supplied value looked like a source title or table hint, so I searched the source catalog for "
                "that literal text instead. Use one returned ref exactly; do not call read_task again with the "
                "literal title."
            ),
            "literal": query,
            "hits": hits,
        },
        ensure_ascii=False,
        indent=2,
    )


def _repeated_read_warning(deps: AgentDeps, *, ref: str, around: int, max_chars: int) -> str:
    signature = {
        "ref": ref,
        "around": int(around or 0),
        "max_chars": int(max_chars or 0),
    }
    path = deps.resolved_work_dir() / _READ_HISTORY_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    prior: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                prior.append(payload)
    repeat_count = sum(1 for item in prior if item == signature)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(signature, ensure_ascii=False, separators=(",", ":")) + "\n")
    if repeat_count + 1 < _REPEATED_READ_ABORT_COUNT:
        return ""
    return json.dumps(
        {
            "warning": "repeated_read_task_ref",
            "message": (
                "The same read_task ref/around/max_chars combination has already been used repeatedly in this attempt. "
                "Do not call read_task with it again. Use the schema or context text already returned, switch to a "
                "focused run_python query, call grep_task with a genuinely different source/query, or finalize if the "
                "final rows and columns are already settled."
            ),
            "signature": signature,
        },
        ensure_ascii=False,
        indent=2,
    )


def _requested_scopes(scopes: list[str] | None) -> set[str]:
    requested = {str(scope).strip() for scope in scopes or [] if str(scope).strip()}
    return requested & {"context", "source"} if requested else {"context", "source"}


def _document_source_next_action() -> str:
    return (
        "This is a document_source catalog hit. Before custom _doc_records/_doc_paragraphs SQL, make the next "
        "run_python call this document-bundling first probe for the listed doc_path: "
        "`from dataagent_helper import load_paths, bundle_doc_records_by_key, infer_document_record_key_candidates; "
        "paths=load_paths(); doc_path='doc/...'; records=bundle_doc_records_by_key(doc_path); "
        "print(records.shape); print(records[['record_key','paragraph_count','paragraph_ids']].head(12).to_string(index=False)); "
        "records.to_csv(paths.output_path('bundled_records.csv'), index=False)`. "
        "This returns logical records with record_key, paragraph_ids, section_titles, and concatenated text. Validate "
        "the row count and samples against task-local evidence before deciding the final schema. Use cases: "
        "entity/detail split prose joins target identity paragraphs to detail paragraphs; full field-vector prose uses "
        "the bundled record count as the candidate population; evidence-defined subset exports parse labels and "
        "selection metrics from bundled text before applying only task-supported selection rules. For quoted display "
        "labels, abbreviated names, market names, symbols, or aliases, use "
        "`extract_doc_label_value_candidates(records, target_terms=[...])`; it handles common quote pairs and returns "
        "record_key/value/label_phrase/evidence/confidence candidates for inspection. Do not use that quoted-label "
        "helper for unquoted numeric metrics, percentages, rates, or thresholds; parse selector metrics separately and "
        "join by record_key. Before finalizing a filtered export, compare selector-metric coverage with the bundled "
        "record count. Only inspect infer_document_record_key_candidates(doc_path) or write custom helper-table joins "
        "if the bundle is empty or clearly wrong."
    )


def _loads(value: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
