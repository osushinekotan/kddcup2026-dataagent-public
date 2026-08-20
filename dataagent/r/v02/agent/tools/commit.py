from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart

from ...config.constants import (
    DEFAULT_COMMIT_HINT_CANDIDATE_TOP_K,
    DEFAULT_COMMIT_HINT_TOP_K,
    HINT_AGENT_TIMEOUT_SECONDS,
)
from ...context.llm_agent import agentic_completion_sync
from ...core.text import fenced_text, truncate_middle
from ...memory.execution_history import ExecutionHistoryStore
from ...memory.semantic import record_semantic_commit
from ...prompts.analysis_hints import route_commit_analysis_hints
from ..deps import AgentDeps

_COMPLETED_TASKS_RETURN_LIMIT = 3
_COMMIT_AUDIT_LOG_FILENAME = "commit_agent_audits.jsonl"
_RUN_TASK_HISTORY_FILENAME = "run_task_history.jsonl"
_AUDIT_TEXT_LIMIT = 6_000
_TOOL_HISTORY_TEXT_LIMIT = 3_000
_TOOL_HISTORY_RECORD_LIMIT = 10
_PERSISTENCE_NOTE = (
    "Stay with the evidence. Missing data is an unresolved lead until source catalog, SQLite rows, document helpers, "
    "artifacts, and task-local context have been checked in distinct ways; a source-backed zero is also a complete "
    "answer, so do not loop on synonyms after the exact source and grain are settled. For direct data-record requests, "
    "preserve the native source vector unless an explicit source-backed filter removes rows."
)
_SOURCE_HANDLING_RUBRIC = """
Before the next semantic step or finalization, apply this rubric to the current candidate:
- Source handling: identify whether each requested value is backed by a structured table row, same-record document
  label/value evidence, visible video/frame evidence, generated notes, or a prior candidate that still needs source
  verification.
- Evidence use: mark each value or filter as directly observed, inferred, transformed, or unavailable. Finalize
  inferred scopes, hidden video labels, derived aggregates, unit conversions, deduplication, and non-null filtering only
  when task-local evidence explicitly supports them.
- Answer construction: preserve native row grain, row order, duplicates, blank/null cells, source display strings, and
  source numeric scale unless the question asks for a transformed representation. Prefer recording unresolved risk in
  `alternative_decisions` over returning a cleaner but unsupported subset.
- Procedure: if the next step depends on source ownership or document structure, use helper/source profiling first
  (`grep_task`/`read_task`, then `inspect_source_availability(...)` or document helpers in `run_python`), not
  `run_task`. If evidence is document-fragmented, save a candidate CSV/JSONL with record keys, values, statuses, and
  evidence before filtering. If evidence came from movie frames, translate the movie-agent answer into a compact source
  comparison artifact so the final code reflects visible, excluded, and uncertain visual facts exactly.
- Stop rule: after an exact named source owner and full record population are source-backed, do not keep scanning
  sibling sources solely because rows are lower-grain, non-national, incomplete-looking, or less tidy. Reopen source
  discovery only for an explicitly named different source or a requested field that is absent from the exact source.
""".strip()

_AUDIT_AGENT_SYSTEM_PROMPT = """
You are an audit agent for a data-analysis tool workflow.

Your job is to audit only when the semantic commit looks suspicious.
Use only the provided question, commit arguments, semantic commit record, and successful tool-call history since the
previous semantic commit. Do not use outside knowledge.

Do not exhaustively audit every claim. Most commits should return `audit_status: "clear"` with no checked_claims and no
problems. Escalate to an audit only when the evidence suggests one of these risks:
- unsupported source facts or invented values
- hallucinated source/table/column/document claims
- logical leaps from samples, previews, diagnostics, or failed executions to final conclusions
- mistakes in row grain, source ownership, filters, units, null handling, or output columns
- extraction code that technically succeeded but produced an unhealthy result, such as mostly-empty requested fields,
  zero label/name candidates despite matching source records, suspiciously small joined subsets, or repeated null-rate
  failures after document records were bundled
- document extraction that binds a requested total/overall metric to the first numeric mention, fund count, rank,
  subtype-specific metric, or preliminary/audit value while stronger same-record total/overall metric wording is present
- document joins that exclude metric-bearing records with a person/company/fund name merely because a code/id was
  missing, malformed, or not captured, without trying an exact source-name lookup join
- claims that a source, column, or selector field is corrupted, unavailable, all blank, or supports an empty final answer
  while related identity rows, schema columns, visible boundary values, helper rows, generated artifacts, or document
  records are non-empty
- claims that a source is missing after repeating only one lookup surface, or that a non-empty proxy source should
  replace an exact zero-match source without evidence that the proxy has the same source owner, grain, and filter role
- direct source-field vectors that were narrowed to non-null rows, national/overall-looking rows, latest/example rows,
  or a clean subset when the question asks for the field's data or records rather than a statistic or filter
- commits that treat an exact named source as the wrong source, missing source, or reason to search unrelated sources
  solely because its records are regional, entity-level, or lower-grain, when the same source exposes the requested
  metric/component labels and no explicit aggregate instruction has been cited
- final outputs that repeat the same entity/name while the question asks which entities qualify/satisfy/pass a standard
  and the requested final table has only a name/entity column
- commits that choose `COUNT(DISTINCT ...)` for a grouped count question based only on delegated visual interpretation,
  help/sample-row wording, or the counted noun, without a source-side `COUNT(*)` versus `COUNT(DISTINCT ...)` comparison
  and exact active final result/output/statistic wording that requires unique/distinct/deduplicated entities
- new_tasks that do not follow from the evidence

Return JSON only with this shape:
{
  "audit_status": "clear | suspicious | unsupported | uncertain",
  "checked_claims": ["short suspicious claim you checked", "..."],
  "problems": [
    {
      "issue_type": "unsupported_fact | hallucination | logical_leap | mistake | insufficient_evidence",
      "claim": "the commit claim being questioned",
      "evidence": "specific evidence from the tool logs that proves or weakens the claim"
    }
  ],
  "risk_notes": ["short residual risk", "..."]
}

Rules:
- Use "clear" when there is no concrete sign of falsehood, hallucination, logical leap, or mistake. For clear commits,
  leave checked_claims, problems, and risk_notes empty unless there is a concise residual risk.
- If a claim looks wrong or unsupported, cite evidence from the provided logs. Evidence can include absence, failed code,
  contradictory stdout/stderr, row counts, artifact summaries, delegation uncertainty, or warning text.
- Treat successful execution with broken extraction statistics as suspicious evidence. Examples include stdout or
  artifacts showing many bundled/source rows but zero or mostly-null extracted names, labels, metrics, or joined rows.
  In that case, mark the commit suspicious and name the extraction evidence that is missing.
- If document extraction finds multiple numeric candidates in a record for a total/overall metric, require evidence that
  the chosen value is bound to the requested total/overall label rather than a first number, count, rank, subtype metric,
  or preliminary value. If metric-bearing records lose their code/id, mark the missing exact name-based recovery before
  exclusion.
- If a commit concludes empty/no matches because a field looked malformed, literal-header-like, repeated, or blank,
  require evidence of a compact representation audit before clearing it: quoted schema/identifier check, raw neighboring
  rows, alternate labels or generated artifacts, helper/document rows when present, and comparison with any non-empty
  identity population. Treat unresolved extraction friction as suspicious, not as proof of an empty answer.
- If a commit concludes zero matches for a count-only task from an exact source and filter, allow it only when the
  source owner, filter label, and count grain have been checked.
- If the question asks for a direct field vector, treat row-count shrinkage as suspicious unless the commit names the
  explicit requested filter that removed rows.
- Do not suggest adding a national, overall, latest, non-null, or clean-subset filter merely because the question contains
  broad domain wording such as country, national, industry, records, data, or table.
- If a commit turns a metric/source label such as domestic GDP or `国内生产总值` into an empty national-only answer while
  source rows contain GDP/component GDP values, treat that as suspicious.
- If a commit says a matched document/table source is only regional, entity-level, or lower-grain and therefore not the
  requested source, require a compact source-owner/record-count/requested-label/aggregate-row audit before clearing that
  source switch or missing-source conclusion.
- If task knowledge contains matching example SQL for the current question and the commit declares the named SQL table
  unavailable, treat that as a source-surface issue, not a final missing answer, when a document source with the same
  table hint exists.
- If a video final/exported top-N list is visible but a separate cohort/filter threshold remains unavailable after a
  focused check, treat repeated broad searches as risky when visible final/exported rows already exist.
- If video evidence names a last included row and first excluded row for a ranked result, treat a candidate filter as
  suspicious when it excludes the included row, includes the excluded row above the cutoff, or changes that visible
  boundary.
- Treat ordinary words such as senior, elderly, key, important, company, or manager as labels, not hidden filter or
  distinct-count rules.
- If a commit says the final row population is correct but the candidate table still carries date/period/province/id,
  broad sibling metrics, sort counts, ranks, or join-code helpers, treat the extra unrequested output columns as a risk.
- Do not suggest adding date, period, province, id, code, count, or rank columns only for readability, temporal context,
  or traceability. Those fields belong in artifacts or justifications unless the question explicitly asks to output them.
- If label extraction candidates are low-confidence unrelated phrases, treat the weak binding evidence as suspicious.
  Do not recommend reusing the same helper artifact unless it contains relevant field labels.
- If `_doc_numbers` rows show the requested label in `left_context` and the extracted `raw_value` is followed by a
  different field label, treat the raw value as suspicious. Require full-record binding evidence for the number
  immediately bound to the requested label, including values that appear before the label.
- If the question asks which named entities qualify/satisfy/pass and the final output has only a name/entity column,
  treat repeated names as suspicious unless the commit cites task-local evidence that records/events, not distinct named
  entities, are requested.
- If a grouped count commit uses `COUNT(DISTINCT ...)`, treat it as suspicious unless the evidence includes the grouped
  `COUNT(*)` versus grouped distinct comparison and cites exact task-local wording or an active final result/output/
  statistic metric that requires a unique/distinct/deduplicated grain. Help text, sample rows, or repeated-row examples
  are not enough when the user question itself does not ask for unique/deduplicated entities.
- If a commit maps a Chinese monetary-statistics field to a loose neighbor, prefer exact bilingual/source labels. For
  example, `准备金存款` should be supported by `DepositsWithCentralBank` or an explicit task-local equivalence, not by
  `LiabilitiesToCentralBank` alone.
- If a custom text parser has already failed repeatedly with the same zero-row, mostly-null, syntax, import, or
  escaping symptom, treat the repeated parser loop as suspicious.
- checked_claims is only for suspicious/problem claims. Do not list claims just to prove the commit was supported.
- Do not solve the task. Do not decide final CSV rows or values. Do not invent evidence.
- Use "uncertain" when the provided logs are too thin to prove either support or contradiction.
""".strip()

_COMMIT_HINT_AGENT_SYSTEM_PROMPT = """
You are a hint agent for a data-analysis commit workflow.

Use only the provided commit context, commit audit, and retrieved canonical analysis hints. Do not decide final rows or
values, invent source facts, write SQL, or create a replacement solution. Your job is to synthesize concise operational
next-step hints for the main agent from the retrieved canonical hint material and the commit audit.

Return JSON only with this shape:
{
  "selected_hint_ids": ["hint id", "..."],
  "hints": ["short operational hint", "..."],
  "risk_notes": ["optional short residual risk note", "..."]
}

Rules:
- Return 1 to 3 hints.
- Hints must be grounded in the retrieved canonical hints, current commit text, audit result, and evidence-window
  summary.
- Hints may name the kind of evidence check needed, but must not provide corrected answers, rewritten SQL, replacement
  values, task-specific constants, or a detailed plan.
- When the audit is suspicious, unsupported, or uncertain, the first hint should tell the main agent what evidence must
  be produced before the audited claim can be used for finalization.
- Prefer hints that name one compact next check, extraction strategy change, output-column correction, or finalization
  readiness decision.
- Do not provide a corrected answer, rewritten SQL, replacement values, or a detailed improvement plan.
- If retrieved hints are not relevant, return a single hint telling the main agent to continue from source-backed
  evidence and the audit result rather than inventing a new rule.
""".strip()


@dataclass(frozen=True)
class CommitTrigger:
    tool_name: str
    tool_call_id: str
    content: str
    event_kind: str


def commit_semantic_decision(
    deps: AgentDeps,
    *,
    task_id: str,
    message: str,
    ambiguous: str,
    new_tasks: list[str],
) -> dict[str, object]:
    return record_semantic_commit(
        deps,
        task_id=task_id,
        message=message,
        ambiguous=ambiguous,
        new_tasks=new_tasks,
    )


def render_task_commit_markdown(
    deps: AgentDeps,
    result: dict[str, object],
    *,
    new_tasks: list[str],
    messages: Sequence[ModelMessage] | None = None,
    commit_arguments: dict[str, object] | None = None,
) -> str:
    completed = _dict_value(result.get("completed"))
    tasks = _list_of_dicts(result.get("tasks"))
    completed_tasks = _list_of_dicts(result.get("completed_tasks"))
    evidence_pack = _commit_evidence_pack(
        deps,
        completed=completed,
        new_tasks=new_tasks,
        messages=messages or (),
        commit_arguments=commit_arguments or {},
    )
    audit = _commit_agent_audit(
        deps,
        evidence_pack=evidence_pack,
    )
    hint_result = _commit_hint_agent_hints(
        deps,
        evidence_pack=evidence_pack,
        audit=audit,
        completed=completed,
        new_tasks=new_tasks,
        commit_arguments=commit_arguments or {},
    )
    _record_commit_feedback(deps, evidence_pack=evidence_pack, audit=audit, hint_result=hint_result)
    lines = ["## Commit Recorded", ""]
    if completed:
        lines.extend([f"completed: `{completed.get('id', '')}`", ""])
    amended_task_id = str(result.get("amended_task_id") or "")
    if amended_task_id:
        lines.extend([f"amended_completed_task: `{amended_task_id}`", ""])
    amendment_warning = str(result.get("amendment_warning") or "")
    if amendment_warning:
        lines.extend(["### amendment_warning", amendment_warning, ""])

    lines.extend(["### question", fenced_text(deps.question.strip() or "(empty question)"), ""])

    if deps.output_goal:
        lines.extend(["### expected_output_goal", deps.output_goal, ""])

    if hint_result:
        raw_hint_text = _render_commit_analysis_hints(_list_of_dicts(hint_result.get("retrieved_analysis_hints")))
        if raw_hint_text:
            lines.extend(["### retrieved_analysis_hints", raw_hint_text, ""])
        hint_text = _render_commit_hints(hint_result)
        if hint_text:
            lines.extend(["### commit_agent_hints", hint_text, ""])
    if audit:
        audit_text = _render_commit_audit(audit)
        if audit_text:
            lines.extend(["### commit_agent_audit", audit_text, ""])
        audit_gate_text = _render_audit_gate(audit)
        if audit_gate_text:
            lines.extend(["### audit_required_next_action", audit_gate_text, ""])

    lines.extend(["### source_handling_rubric", _SOURCE_HANDLING_RUBRIC, ""])
    lines.extend(["### persistence_note", _PERSISTENCE_NOTE, ""])

    lines.append("### tasks")
    if tasks:
        for task in tasks:
            lines.append(f"- `{task.get('id', '')}`: {task.get('description', '')}")
    else:
        lines.append("- (none)")
    lines.append("")

    lines.append("### completed_tasks")
    if completed_tasks:
        omitted_count = max(len(completed_tasks) - _COMPLETED_TASKS_RETURN_LIMIT, 0)
        if omitted_count:
            lines.append(f"- ({omitted_count} earlier completed task summaries omitted)")
        for task in completed_tasks[-_COMPLETED_TASKS_RETURN_LIMIT:]:
            lines.append(f"- `{task.get('id', '')}`: {task.get('description', '')}")
    else:
        lines.append("- (none)")
    lines.append("")

    lines.append(
        "Continue by completing one task from `tasks` only if it names a blocking uncertainty that could change the "
        "final rows, columns, source ownership, grain, or values. If the remaining tasks are only generic verification, "
        "return, or finalization checks and the final table is already evidence-backed, call `complete_task`."
    )
    return "\n".join(lines)


def record_run_task_execution(
    deps: AgentDeps,
    *,
    summary: str,
    steps: list[str],
    expected_output: str,
    result: str,
) -> None:
    path = deps.resolved_work_dir() / _RUN_TASK_HISTORY_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": f"run-task-{_next_jsonl_sequence(path):03d}",
        "summary": summary,
        "steps": steps,
        "expected_output": expected_output,
        "mode": "movie",
        "result": truncate_middle(result, limit=_AUDIT_TEXT_LIMIT),
    }
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _commit_agent_audit(
    deps: AgentDeps,
    *,
    evidence_pack: dict[str, object],
) -> dict[str, object]:
    audit: dict[str, object]
    try:
        content = agentic_completion_sync(
            deps.llm_config.hint_agent.model,
            content=json.dumps(evidence_pack, ensure_ascii=False, indent=2),
            system_prompt=_AUDIT_AGENT_SYSTEM_PROMPT,
            seed=2048,
            max_tokens=deps.llm_config.hint_agent.model.max_tokens,
            timeout_seconds=deps.llm_config.hint_agent.timeout_seconds or HINT_AGENT_TIMEOUT_SECONDS,
        )
        audit = _parse_audit_agent_json(content)
    except Exception as error:
        audit = {
            "audit_status": "unavailable",
            "checked_claims": [],
            "problems": [],
            "risk_notes": [f"{type(error).__name__}: {str(error)[:300]}"],
        }
    return audit


def _commit_hint_agent_hints(
    deps: AgentDeps,
    *,
    evidence_pack: dict[str, object],
    audit: dict[str, object],
    completed: dict[str, object],
    new_tasks: list[str],
    commit_arguments: dict[str, object],
) -> dict[str, object]:
    retrieved_hints = _commit_analysis_hint_records(
        deps,
        completed=completed,
        new_tasks=new_tasks,
        commit_arguments=commit_arguments,
    )
    hint_pack = {
        "question": deps.question,
        "commit_arguments": commit_arguments,
        "semantic_commit_record": completed,
        "new_tasks": new_tasks,
        "commit_audit": audit,
        "audit_evidence_window_summary": {
            "tool_history_counts": _tool_history_counts(evidence_pack.get("tool_history_since_previous_commit")),
        },
        "retrieved_canonical_hints": retrieved_hints,
    }
    try:
        content = agentic_completion_sync(
            deps.llm_config.hint_agent.model,
            content=json.dumps(hint_pack, ensure_ascii=False, indent=2),
            system_prompt=_COMMIT_HINT_AGENT_SYSTEM_PROMPT,
            seed=4096,
            max_tokens=deps.llm_config.hint_agent.model.max_tokens,
            timeout_seconds=deps.llm_config.hint_agent.timeout_seconds or HINT_AGENT_TIMEOUT_SECONDS,
        )
        return _parse_hint_agent_json(content, retrieved_hints=retrieved_hints)
    except Exception as error:
        return {
            "selected_hint_ids": [],
            "hints": ["Commit hint agent could not run; continue only from source-backed evidence and audit results."],
            "risk_notes": [f"{type(error).__name__}: {str(error)[:300]}"],
            "retrieved_analysis_hints": _commit_hint_records_for_main_agent(retrieved_hints),
            "retrieved_hint_count": len(retrieved_hints),
        }


def _commit_evidence_pack(
    deps: AgentDeps,
    *,
    completed: dict[str, object],
    new_tasks: list[str],
    messages: Sequence[ModelMessage],
    commit_arguments: dict[str, object],
) -> dict[str, object]:
    return {
        "question": deps.question,
        "commit_arguments": commit_arguments,
        "semantic_commit_record": completed,
        "new_tasks": new_tasks,
        "tool_history_since_previous_commit": _tool_history_since_previous_commit(deps, messages),
    }


def _tool_history_since_previous_commit(
    deps: AgentDeps,
    messages: Sequence[ModelMessage],
) -> dict[str, object]:
    tool_returns = _tool_returns_since_previous_commit(messages)
    run_python_return_count = sum(1 for item in tool_returns if item.tool_name == "run_python")
    run_task_return_count = sum(
        1 for item in tool_returns if item.tool_name == "run_task" and _tool_return_looks_successful(item.content)
    )
    context_tool_returns = [
        {
            "tool_name": item.tool_name,
            "tool_call_id": item.tool_call_id,
            "content": truncate_middle(item.content, limit=_TOOL_HISTORY_TEXT_LIMIT),
        }
        for item in tool_returns
        if item.tool_name in {"grep_task", "read_task"} and _tool_return_looks_successful(item.content)
    ]
    return {
        "window": "after previous commit tool return, before current commit",
        "run_python_successes": _successful_run_python_records_for_window(deps, count=run_python_return_count),
        "run_task_results": _run_task_records_for_window(deps, count=run_task_return_count),
        "context_tool_returns": context_tool_returns[-_TOOL_HISTORY_RECORD_LIMIT:],
    }


def _tool_returns_since_previous_commit(messages: Sequence[ModelMessage]) -> list[CommitTrigger]:
    returns: list[CommitTrigger] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            returns.append(
                CommitTrigger(
                    tool_name=part.tool_name,
                    tool_call_id=part.tool_call_id,
                    content=str(part.content),
                    event_kind="tool_return",
                )
            )

    last_commit_index = -1
    for index, item in enumerate(returns):
        if item.tool_name == "commit":
            last_commit_index = index
    return returns[last_commit_index + 1 :]


def _successful_run_python_records_for_window(deps: AgentDeps, *, count: int) -> list[dict[str, object]]:
    if count <= 0:
        return []
    try:
        store = ExecutionHistoryStore.from_deps(deps)
        entries = [entry for entry in store.read_index() if str(entry.get("id") or "").startswith("analysis-code")][
            -count:
        ]
        records: list[dict[str, object]] = []
        for entry in entries:
            execution_id = str(entry.get("id") or "")
            if not execution_id:
                continue
            record = store.load_record(
                execution_id,
                keys=["id", "title", "intent", "code", "returncode", "kind", "stdout", "stderr"],
                max_text_chars=_TOOL_HISTORY_TEXT_LIMIT,
            )
            if record.get("returncode") == 0 and record.get("kind") != "warning":
                records.append(cast(dict[str, object], record))
        return records[-_TOOL_HISTORY_RECORD_LIMIT:]
    except Exception:
        return []


def _run_task_records_for_window(deps: AgentDeps, *, count: int) -> list[dict[str, object]]:
    if count <= 0:
        return []
    path = deps.resolved_work_dir() / _RUN_TASK_HISTORY_FILENAME
    if not path.exists():
        return []
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            result = str(payload.get("result") or "")
            if not _tool_return_looks_successful(result):
                continue
            records.append(
                {
                    "id": str(payload.get("id") or ""),
                    "summary": str(payload.get("summary") or ""),
                    "expected_output": str(payload.get("expected_output") or ""),
                    "mode": str(payload.get("mode") or "movie"),
                    "result": truncate_middle(result, limit=_TOOL_HISTORY_TEXT_LIMIT),
                }
            )
    return records[-count:][-_TOOL_HISTORY_RECORD_LIMIT:]


def _tool_return_looks_successful(content: str) -> bool:
    lowered = content.lower()
    failure_markers = (
        "- status: warning",
        "- status: error",
        "- status: failed",
        "tool_call_json_invalid",
        "repeated_grep_task_query",
        "repeated_read_task_ref",
    )
    return not any(marker in lowered for marker in failure_markers)


def _commit_analysis_hint_records(
    deps: AgentDeps,
    *,
    completed: dict[str, object],
    new_tasks: list[str],
    commit_arguments: dict[str, object],
) -> list[dict[str, object]]:
    routed_hints = route_commit_analysis_hints(
        _commit_hint_query(deps, completed, new_tasks=new_tasks, commit_arguments=commit_arguments),
        top_k=max(DEFAULT_COMMIT_HINT_TOP_K, DEFAULT_COMMIT_HINT_CANDIDATE_TOP_K),
    )
    records: list[dict[str, object]] = []
    for routed in routed_hints:
        hint = routed.hint
        records.append(
            {
                "hint_id": routed.hint_id,
                "score": round(routed.score, 4),
                "title": hint.title,
                "description": hint.description,
                "reason": hint.reason,
                "exceptions": list(hint.exceptions),
                "examples": list(hint.examples),
                "checks": list(hint.checks),
            }
        )
    return records


def _commit_hint_query(
    deps: AgentDeps,
    completed: dict[str, object],
    *,
    new_tasks: list[str],
    commit_arguments: dict[str, object],
) -> str:
    parts = [
        f"Question: {deps.question}",
        f"Commit task id: {commit_arguments.get('task_id', '')}",
        f"Commit message: {completed.get('message') or commit_arguments.get('message', '')}",
        f"Ambiguous: {completed.get('ambiguous') or commit_arguments.get('ambiguous', '')}",
    ]
    if new_tasks:
        parts.append("New tasks: " + " ".join(str(task) for task in new_tasks))
    return "\n".join(part for part in parts if part.strip())


def _tool_history_counts(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    payload = cast(dict[str, object], value)
    return {
        "run_python_successes": len(_list_of_dicts(payload.get("run_python_successes"))),
        "run_task_results": len(_list_of_dicts(payload.get("run_task_results"))),
        "context_tool_returns": len(_list_of_dicts(payload.get("context_tool_returns"))),
    }


def _parse_audit_agent_json(content: str) -> dict[str, object]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Commit-agent output is not an object.")
    status = str(payload.get("audit_status") or "uncertain").strip().casefold().replace(" ", "_")
    status_aliases = {"supported": "clear", "ok": "clear", "no_issues": "clear", "not_needed": "clear"}
    status = status_aliases.get(status, status)
    if status not in {"clear", "suspicious", "unsupported", "uncertain", "unavailable"}:
        status = "uncertain"
    return {
        "audit_status": status,
        "checked_claims": _validated_text_items(payload.get("checked_claims"), limit=6),
        "problems": _validated_problem_items(payload.get("problems"), limit=5),
        "risk_notes": _validated_text_items(payload.get("risk_notes"), limit=4),
    }


def _parse_hint_agent_json(content: str, *, retrieved_hints: list[dict[str, object]]) -> dict[str, object]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Commit hint-agent output is not an object.")
    valid_hint_ids = {str(record.get("hint_id") or "") for record in retrieved_hints}
    selected_hint_ids = _validated_hint_ids(payload.get("selected_hint_ids"), valid_hint_ids, limit=4)
    hints = _validated_text_items(payload.get("hints"), limit=4)
    if not hints:
        hints = ["Keep the next step tied to source-backed evidence and the audit result."]
    return {
        "selected_hint_ids": selected_hint_ids,
        "hints": hints,
        "risk_notes": _validated_text_items(payload.get("risk_notes"), limit=4),
        "retrieved_analysis_hints": _commit_hint_records_for_main_agent(retrieved_hints),
        "retrieved_hint_count": len(retrieved_hints),
    }


def _commit_hint_records_for_main_agent(hint_records: list[dict[str, object]]) -> list[dict[str, object]]:
    return hint_records[: max(DEFAULT_COMMIT_HINT_TOP_K, 0)]


def _render_commit_analysis_hints(hint_records: list[dict[str, object]]) -> str:
    if not hint_records:
        return ""

    lines = [
        "Raw canonical hints retrieved by the local analysis-hint router for this commit context. Apply them as checks, "
        "then use `commit_agent_hints` and `commit_agent_audit` for commit-specific guidance.",
    ]
    for record in hint_records:
        title = str(record.get("title") or "").strip()
        hint_id = str(record.get("hint_id") or "").strip()
        score = record.get("score")
        heading_parts = [part for part in (f"`{hint_id}`" if hint_id else "", title) if part]
        lines.extend(["", "#### " + " ".join(heading_parts)])
        if isinstance(score, (int, float)):
            lines.append(f"- Retrieval score: {score:.3f}")
        description = str(record.get("description") or "").strip()
        if description:
            lines.append(f"- Description: {description}")
        reason = str(record.get("reason") or "").strip()
        if reason:
            lines.append(f"- Reason: {reason}")
        exceptions = _list_of_strings(record.get("exceptions"))
        if exceptions:
            lines.append("- Exceptions:")
            lines.extend(f"  - {item}" for item in exceptions)
        checks = _list_of_strings(record.get("checks"))
        if checks:
            lines.append("- Checks:")
            lines.extend(f"  - {item}" for item in checks)
    return "\n".join(lines)


def _render_commit_hints(hint_result: dict[str, object]) -> str:
    hints = _list_of_strings(hint_result.get("hints"))
    return "\n".join(f"- {hint}" for hint in hints)


def _render_commit_audit(audit: dict[str, object]) -> str:
    status = str(audit.get("audit_status") or "uncertain")
    checked_claims = _list_of_strings(audit.get("checked_claims"))
    problems = _list_of_dicts(audit.get("problems"))
    risk_notes = _list_of_strings(audit.get("risk_notes"))
    if status == "clear" and not checked_claims and not problems and not risk_notes:
        return ""

    lines = [f"- status: {status}"]
    if checked_claims:
        lines.append("- checked_claims:")
        lines.extend(f"  - {claim}" for claim in checked_claims)
    if problems:
        lines.append("- problems:")
        for problem in problems:
            issue_type = str(problem.get("issue_type") or "issue")
            claim = str(problem.get("claim") or "").strip()
            evidence = str(problem.get("evidence") or "").strip()
            lines.append(f"  - issue_type: {issue_type}")
            if claim:
                lines.append(f"    claim: {claim}")
            if evidence:
                lines.append(f"    evidence: {evidence}")
    if risk_notes:
        lines.append("- risk_notes:")
        lines.extend(f"  - {note}" for note in risk_notes)
    return "\n".join(lines)


def _render_audit_gate(audit: dict[str, object]) -> str:
    status = str(audit.get("audit_status") or "").strip().casefold()
    problems = _list_of_dicts(audit.get("problems"))
    if status not in {"suspicious", "unsupported", "uncertain"}:
        return ""
    if status == "uncertain" and not problems:
        return ""

    lines = [
        "Treat the audited commit as not final-ready. Do not call `complete_task` from the audited claim alone.",
        "Before finalization, produce new source-backed evidence that resolves the audit issue, or commit a revised "
        "decision that explicitly cites such evidence.",
        "The next action should be a focused `run_python`, `grep_task`, or `read_task` check that can change final rows, "
        "columns, grain, null handling, value binding, or display representation.",
    ]
    if problems:
        lines.append("Close these audit gaps before using this decision for the final CSV:")
        for problem in problems[:3]:
            claim = str(problem.get("claim") or "").strip()
            evidence = str(problem.get("evidence") or "").strip()
            if claim:
                lines.append(f"- Claim to re-check: {claim}")
            if evidence:
                lines.append(f"  Evidence gap: {evidence}")
    return "\n".join(lines)


def _record_commit_feedback(
    deps: AgentDeps,
    *,
    evidence_pack: dict[str, object],
    audit: dict[str, object],
    hint_result: dict[str, object],
) -> None:
    path = deps.resolved_semantic_memory_dir().parent / _COMMIT_AUDIT_LOG_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": f"commit-audit-{_next_jsonl_sequence(path):03d}",
        "evidence_pack": evidence_pack,
        "audit": audit,
        "hint_result": hint_result,
    }
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _next_jsonl_sequence(path: Path) -> int:
    if not path.exists():
        return 1
    try:
        return len(path.read_text(encoding="utf-8", errors="replace").splitlines()) + 1
    except OSError:
        return 1


def _validated_problem_items(value: object, *, limit: int) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    items: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        problem = cast(dict[str, Any], item)
        issue_type = str(problem.get("issue_type") or "issue").strip()
        claim = str(problem.get("claim") or "").strip()
        evidence = str(problem.get("evidence") or "").strip()
        if not claim and not evidence:
            continue
        items.append(
            {
                "issue_type": truncate_middle(issue_type, limit=80),
                "claim": truncate_middle(claim, limit=500),
                "evidence": truncate_middle(evidence, limit=800),
            }
        )
        if len(items) >= limit:
            break
    return items


def _validated_text_items(value: object, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip() if isinstance(item, str) else ""
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        items.append(truncate_middle(text, limit=700))
        if len(items) >= limit:
            break
    return items


def _validated_hint_ids(value: object, valid_hint_ids: set[str], *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    selected: list[str] = []
    for item in value:
        hint_id = str(item).strip() if isinstance(item, str) else ""
        if hint_id in valid_hint_ids and hint_id not in selected:
            selected.append(hint_id)
        if len(selected) >= limit:
            break
    return selected


def _dict_value(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _list_of_dicts(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [cast(dict[str, object], item) for item in value if isinstance(item, dict)]


def _list_of_strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in (str(part).strip() for part in value) if item]
