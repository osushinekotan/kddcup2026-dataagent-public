from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ...core.text import compact_one_line, truncate_middle
from ..context_profile import context_file_manifest, context_overview
from ..deps import AgentDeps
from ..system_prompt import document_context_section, movie_context_section

DEFAULT_MAX_HITS = 20
MAX_HITS_LIMIT = 80
DEFAULT_AROUND = 5
MAX_AROUND = 50
DEFAULT_MAX_CHARS = 4_000
MAX_READ_CHARS = 20_000
MOVIE_CONTEXT_SEARCH_CHARS = 200_000


@dataclass(frozen=True)
class ContextSection:
    context_type: str
    text: str


def grep_context(
    deps: AgentDeps,
    *,
    query: str,
    context_types: list[str] | None = None,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> str:
    rendered_query = " ".join(str(query).split())
    if not rendered_query:
        return _json({"hits": []})

    selected_sections = _selected_sections(deps, context_types)
    if not selected_sections:
        return _json({"hits": []})

    needle = rendered_query if case_sensitive else rendered_query.casefold()
    hits: list[dict[str, str]] = []
    hit_limit = max(1, min(int(max_hits or DEFAULT_MAX_HITS), MAX_HITS_LIMIT))
    for section in selected_sections:
        for line_number, raw_line in enumerate(section.text.splitlines(), start=1):
            haystack = raw_line if case_sensitive else raw_line.casefold()
            if needle not in haystack:
                continue
            hits.append(
                {
                    "ref": _make_ref(section.context_type, line_number),
                    "context_type": section.context_type,
                    "where": f"line {line_number}",
                    "text": compact_one_line(raw_line, limit=500),
                }
            )
            if len(hits) >= hit_limit:
                return _json({"hits": hits})
    return _json({"hits": hits})


def read_context(
    deps: AgentDeps,
    *,
    ref: str,
    around: int = DEFAULT_AROUND,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    parsed = _parse_ref(ref)
    if parsed is None:
        return _json({"error": "Invalid ref. Use a ref returned by grep_context, such as movie_context:line-42."})

    context_type, line_number = parsed
    section = _section_by_type(deps, context_type)
    if section is None:
        return _json({"error": f"Unknown context type: {context_type}"})

    lines = section.text.splitlines()
    if not lines:
        return _json({"error": f"Context section is empty: {context_type}"})

    center = max(1, min(line_number, len(lines)))
    radius = max(0, min(int(around or DEFAULT_AROUND), MAX_AROUND))
    start = max(1, center - radius)
    end = min(len(lines), center + radius)
    excerpt_lines = [f"{index}: {lines[index - 1]}" for index in range(start, end + 1)]
    text = "\n".join(excerpt_lines)
    char_limit = max(200, min(int(max_chars or DEFAULT_MAX_CHARS), MAX_READ_CHARS))
    return _json(
        {
            "ref": _make_ref(context_type, center),
            "context_type": context_type,
            "where": f"lines {start}-{end}",
            "text": truncate_middle(text, limit=char_limit),
        }
    )


def _selected_sections(deps: AgentDeps, context_types: list[str] | None) -> list[ContextSection]:
    sections = _context_sections(deps)
    if not context_types:
        return sections
    requested = {str(context_type).strip() for context_type in context_types if str(context_type).strip()}
    return [section for section in sections if section.context_type in requested]


def _section_by_type(deps: AgentDeps, context_type: str) -> ContextSection | None:
    for section in _context_sections(deps):
        if section.context_type == context_type:
            return section
    return None


def _context_sections(deps: AgentDeps) -> list[ContextSection]:
    values = [
        ("current_directory_files", context_file_manifest(deps)),
        ("context_overview", context_overview(deps)),
        ("document_context", document_context_section(deps)),
        ("movie_context", movie_context_section(deps, max_chars=MOVIE_CONTEXT_SEARCH_CHARS)),
        ("question", f"[question]\n{deps.question.strip() or '(empty question)'}"),
        ("task_knowledge", f"[task_knowledge]\n{deps.knowledge.strip() if deps.knowledge else '(none)'}"),
    ]
    return [
        ContextSection(context_type=context_type, text=text.strip()) for context_type, text in values if text.strip()
    ]


def _make_ref(context_type: str, line_number: int) -> str:
    return f"{context_type}:line-{line_number}"


def _parse_ref(ref: str) -> tuple[str, int] | None:
    match = re.fullmatch(r"([a-z_]+):line-(\d+)", str(ref).strip())
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def _json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
