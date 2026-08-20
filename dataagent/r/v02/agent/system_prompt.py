from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path

from ..core.paths import JST
from ..memory.semantic import INITIAL_TASK_DESCRIPTION, INITIAL_TASK_ID
from ..prompts.analysis_hints import render_task_analysis_hints
from ..prompts.main_agent import SYSTEM_PROMPT
from .context_profile import context_file_manifest, context_overview, document_index_entries
from .deps import AgentDeps


def compose_runtime_prompt(deps: AgentDeps) -> str:
    current_directory_files = context_file_manifest(deps)
    overview = context_overview(deps)
    question = deps.question.strip() or "(empty question)"
    task_knowledge = deps.knowledge.strip() if deps.knowledge else "(none)"
    output_goal = deps.output_goal.strip() if deps.output_goal else "(none)"
    analysis_hint_query = "\n\n".join(
        [
            f"Question:\n{question}",
            f"Context overview:\n{overview}",
            f"Task knowledge:\n{task_knowledge}",
            f"Expected output goal:\n{output_goal}",
        ]
    )
    system_prompt = SYSTEM_PROMPT.replace(
        "{analysis_hints}",
        render_task_analysis_hints(query=analysis_hint_query, model_config=deps.llm_config),
    )
    template = """
    {system_prompt}

    [runtime_context]
    {runtime_context}

    [current_directory_files]
    {current_directory_files}

    [context_overview]
    {context_overview}

    {document_context}

    {movie_context}

    [previous_attempt_handoff]
    {attempt_handoff}

    {second_pass_context}[question]
    {question}

    [task_knowledge]
    {task_knowledge}

    [expected_output_goal]
    {output_goal}

    [semantic_tasks]
    {semantic_tasks}
    """
    return (
        textwrap.dedent(template)
        .strip()
        .format(
            system_prompt=system_prompt,
            runtime_context=runtime_context(),
            current_directory_files=current_directory_files,
            context_overview=overview,
            document_context=document_context_section(deps),
            movie_context=movie_context_section(deps),
            attempt_handoff=deps.attempt_handoff.strip() if deps.attempt_handoff else "(none)",
            second_pass_context=second_pass_context_section(deps),
            semantic_tasks=semantic_starting_tasks(),
            question=question,
            task_knowledge=task_knowledge,
            output_goal=output_goal,
        )
    )


SECOND_PASS_PREAMBLE = """
This is an independent second full pass over the same task. A previous full pass already produced an answer, and a
verifier reviewed it. The briefing below summarizes what the previous pass did, the verifier's concerns, and the
previous prediction. Use it as an evidence map, not proof: re-derive every value you output from the task sources.
The verifier's review is a prioritized checklist of doubts, not a requirement to change the answer. Where the
review conflicts with the previous pass's own summary, treat the carried-forward decision as a challenged
hypothesis and re-decide it from the evidence the review cites. Preserve previous decisions that the verifier did
not challenge and that source evidence supports; focus your work on the challenged or missing parts. Do not force a
different result just to satisfy the review. If the review's deciding reason is only natural-language phrasing or a
common-query intuition, re-check the previous pass's source-backed reading before changing output shape or row
grain. If your independent re-derivation supports the previous prediction, produce the same table.
""".strip()


def second_pass_context_section(deps: AgentDeps) -> str:
    # NOTE: 一週目 (briefing なし) では空文字を返し、p.v03 とプロンプトをバイト同一に保つ
    if not deps.second_pass_briefing:
        return ""
    return f"[second_pass_context]\n{SECOND_PASS_PREAMBLE}\n\n{deps.second_pass_briefing.strip()}\n\n"


def runtime_current_date() -> str:
    return datetime.now(JST).date().isoformat()


def runtime_context() -> str:
    current_date = runtime_current_date()
    return textwrap.dedent(
        f"""
        current_date: {current_date}
        current_year: {current_date[:4]}
        Use this date for date, time, age, duration, current-status, and relative-time reasoning unless task-local
        evidence provides a different reference date.
        """
    ).strip()


def semantic_starting_tasks() -> str:
    return textwrap.dedent(
        f"""
        Starting executable analysis task queue:
        - {INITIAL_TASK_ID}: {INITIAL_TASK_DESCRIPTION}

        Start by completing {INITIAL_TASK_ID}. If the first source owner is document-backed and the question needs
        field extraction, row coverage, numeric binding, or a native field vector, prefer `profile_document_source`
        before manual document parsing. After each commit, continue with one task from the returned `tasks` section.
        """
    ).strip()


def document_context_section(deps: AgentDeps) -> str:
    entries = document_index_entries(deps)
    if not entries:
        return ""

    by_database: dict[str, list[dict[str, object]]] = {}
    for entry in entries:
        by_database.setdefault(str(entry["database_path"]), []).append(entry)

    lines = [
        "[document_context]",
        "Markdown, PDF, text, and other extracted documents are indexed in the prepared SQLite database.",
        "`doc_path` values identify indexed source labels. Markdown documents are indexed directly from the original",
        "source text; PDF and movie sources may appear as generated Markdown context notes.",
        "Use the indexed helper tables or `grep_task` before assuming any other raw file path exists.",
        "`read_task` source details may show `file_available`; if it is `no`, treat `doc_path` as an indexed label and",
        "query helper tables instead of opening that path as a file.",
        "When generated PDF/movie context and original source labels both appear, do not union them as independent",
        "source populations unless the task asks for both; choose a primary evidence population and use the other only",
        "for provenance or completion checks.",
        "",
        "Preferred document workflow:",
        "- After `grep_task`/`read_task` identifies the exact document source, call `profile_document_source` when the",
        "  task needs field extraction, row coverage, numeric binding, or a native field vector. Pass target fields and",
        "  source-label terms from the question, task knowledge, example SQL, or visible evidence.",
        "- Treat the generated CSV artifacts as candidate evidence. They do not decide final values, filters, units, or",
        "  missingness; the main agent must review evidence snippets and preserve native row grain unless task-local",
        "  evidence supports a transformation.",
        "- Use manual `_doc_records`/`_doc_key_values`/`_doc_numbers` queries only for focused follow-up after the profile",
        "  artifacts, or when the profiler reports an ambiguous/unresolved source.",
        "",
        "Use:",
        "- `_doc_files`: document/table-like source list.",
        "- `_doc_sections`: heading/section line spans.",
        "- `_doc_paragraphs`: FTS5-searchable paragraph row-fragment candidates with source lines, optional `source_page`, and text.",
        "- `_doc_records`: record-like paragraphs with `record_label`, `record_key`, `numbers_json`, `source_page`, and text.",
        "- `_doc_key_values`: key/value pairs parsed from `Label|Value`-style tables and inline `Key: Value` lines, with optional `source_page`.",
        "- `_doc_numbers`: numeric values with nearby text and unit hints.",
        "Do not infer primary keys from these helper tables alone. Use them to locate evidence, then extract only needed",
        "values with deterministic Python/SQL and verify the values against paragraph text.",
        "`_doc_records.numbers_json` is JSON text; parse it in Python or use SQLite JSON functions.",
        "`record_id`, `paragraph_id`, and `section_title` are local to a document. When querying document helper tables for",
        "a named source, filter by the exact `doc_path` first; do not use a table index or section title across all",
        "documents.",
        "Use `profile_document_source` first when structured document evidence may answer the question.",
        "Use `_doc_paragraphs` when record rows are insufficient or need the surrounding/raw prose.",
        "`read_task` on a document source may include `record_shapes`; use those counts to choose the right source-record population before doing broad text searches.",
        "When `_doc_key_values` or metric keyword hits are empty or sparse, do not conclude the requested document-backed",
        "source is missing. Inspect `_doc_records`, `_doc_paragraphs`, and `_doc_numbers` for the same `doc_path`, build",
        "the full in-scope record population, then left-join requested values by stable record ids, source order, or",
        "verified local alignment keys.",
        "For keyword search, query `_doc_paragraphs` with SQLite FTS `MATCH`, then join to related helper tables by",
        "`paragraph_id` when relevant.",
        "Example run_python keyword search; replace `db/sub_db.sqlite` with the database path shown in this section:",
        "  from dataagent_helper import load_paths, read_sqlite",
        "  paths = load_paths()",
        "  rows = read_sqlite(",
        "      paths.context_path('db/sub_db.sqlite'),",
        '      """',
        "      select paragraph_id, doc_path, section_title, text",
        "      from _doc_paragraphs",
        "      where _doc_paragraphs match ?",
        "      limit 20",
        '      """,',
        "      params=('commander legal',),",
        "  )",
        "For many matching paragraphs, write compact JSONL/CSV candidate records under `OUTPUT_DIR` and reload them in",
        "later `run_python` calls instead of printing the same prose repeatedly.",
        "Print only small summaries; write long paragraph text, full candidate lists, and debug dumps to",
        "`OUTPUT_DIR` files.",
        "",
        "When a named source exists only as document-backed evidence and `_doc_records` reveal missing",
        "keys after a join, do not fill those cells by inference. Use record text, source-text paragraphs, and alternate",
        "structured/document sources to build a small completion artifact under `OUTPUT_DIR` with columns for the stable",
        "key, candidate value, source label/path, line/row provenance, and decision status. Then join that artifact with",
        "SQLite tables or DataFrames and verify the final answer from the joined result.",
        "For alternate-source completion, search by stable entity code/name from the record row and accept only fields whose",
        "label, unit, and time/window semantics match the requested metric closely enough. Keep the alternate source",
        "table and column in the artifact provenance.",
        "Before finalizing from a document-backed source, run one focused query against `_doc_records`, `_doc_key_values`, and",
        "`_doc_numbers` for the relevant `doc_path` and requested field/key population.",
        "",
        "Many document paragraphs are fragments, not complete rows. When the same entity or record identifier appears",
        "in multiple sections or files, join fragments by that identifier only after verifying the identifier role from",
        "the paragraph text.",
        "",
        "Indexed documents:",
    ]
    for database_path, database_entries in sorted(by_database.items()):
        lines.append(f"- database: `{database_path}`")
        for entry in sorted(database_entries, key=lambda item: str(item["doc_path"])):
            lines.append(
                "  - "
                f"`{entry['doc_path']}`: table_hint=`{entry['table_hint']}`, "
                f"sections={entry['section_count']}, paragraphs={entry['paragraph_count']}"
            )
    return "\n".join(lines)


def movie_context_section(deps: AgentDeps, *, max_chars: int = 16_000) -> str:
    generated_dir = deps.context_dir / "doc" / "_generated_video"
    if not generated_dir.is_dir():
        return ""

    chunks: list[str] = [
        "[movie_context]",
        "The following generated notes describe task-local video evidence. Treat them like `knowledge.md`: use them as",
        "context, then verify against structured data or document indexes when exact rows or values are needed.",
        "",
    ]
    found = False
    for path in sorted(generated_dir.glob("*.md"), key=_movie_context_sort_key):
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        found = True
        relative_path = path.relative_to(deps.context_dir).as_posix()
        chunks.extend([f"### `{relative_path}`", text, ""])

    if not found:
        return ""
    rendered = "\n".join(chunks).strip()
    if len(rendered) <= max_chars:
        return rendered
    return (
        rendered[: max_chars - 120].rstrip()
        + "\n\n[movie_context truncated: inspect generated notes with run_python if needed.]"
    )


def _movie_context_sort_key(path: Path) -> tuple[str, int, str]:
    name = path.name
    base = name.removesuffix(".frames.md").removesuffix(".md")
    is_frame_detail = 1 if name.endswith(".frames.md") else 0
    return (base, is_frame_detail, name)
