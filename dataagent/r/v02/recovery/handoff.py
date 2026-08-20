from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from ..config import ModelConfig
from ..config.constants import HANDOFF_AGENT_TIMEOUT_SECONDS, MAX_HANDOFF_CHARS
from ..core.text import truncate_middle
from ..reporting.run_log import extract_actions, serialize_model_messages
from .source_pack import (
    AttemptHandoffSourcePack,
    AttemptSourcePack,
    ReviewSource,
    build_attempt_handoff_source_pack,
)

REQUIRED_HEADINGS = (
    "## Carry Forward",
    "## Blocking Issues",
    "## Open Decisions",
    "## Do Not Repeat",
    "## Next Actions",
)

HANDOFF_SYSTEM_PROMPT = """
You compact prior data-analysis attempt logs into a handoff for the next attempt.

Write concise Markdown only. The handoff is an evidence map, not proof. Do not solve the task from scratch, do not
invent facts, and do not resolve ambiguity unless the source pack explicitly resolved it. Prefer committed semantic
decisions, finalization metadata, reviewer feedback, protocol failures, and compact tool sequence evidence. Preserve
concrete source names, field names, reviewer names, error messages, and pending decisions when present.

Required headings:
- ## Carry Forward
- ## Blocking Issues
- ## Open Decisions
- ## Do Not Repeat
- ## Next Actions

Rules:
- Start with the provided shared-workspace warning exactly once.
- Use `(none)` for a required section when there is nothing useful to say.
- Keep bullets short and actionable.
- Attempts share one OUTPUT_DIR/work workspace. Preserve useful saved artifacts, final_check, execution history, and
  review logs as prior evidence, while separating them from each attempt's failure mode.
- Semantic memory resets every attempt. Use prior semantic commits only as handoff evidence about what a failed attempt
  believed, not as the next attempt's active commit queue.
- Never tell the next attempt to reuse prior attempt semantic task ids or create commit ids. Say to use the current
  attempt's `[semantic_tasks]`/latest `tasks` list; after reset, the initial pending semantic task is normally `task-1`.
- If protocol failures mention multi-tool calls, validation retries, or invalid semantic commit ids, tell the next
  attempt the concrete response pattern to change.
- When reviewer feedback appears, separate the challenged reviewer scope from prior source-backed decisions. Preserve
  resolved row selection, filter, join, metric, and calculation decisions unless the review explicitly challenged that
  scope or later source evidence contradicts it.
- If prior executions show `RepeatedIdenticalCode`, tell the next attempt to use prior output, commit/finalize when
  resolved, or write different code for a new source, field, candidate, or parsing strategy.
- If prior output already identifies final answer rows, columns, and cell values clearly, say to commit only if a
  genuine unresolved semantic decision remains; otherwise call `complete_task`. It may reuse a saved candidate
  artifact from the shared workspace, but must not read and write the same final_csv_path inside complete_task.
- If prior movie/video evidence or semantic commits name exact visible requested values for a single entity or detail
  card, carry those values as finalization anchors. Do not turn "preview", "pending export", or "verify in database"
  wording into broad document profiling unless the source pack says the user asked for hidden/exported full-list rows
  or a later source/reviewer contradicted the visible cell values.
- Treat `candidate_final_*.csv` artifacts as repair anchors when they passed earlier review stages or were produced by
  focused finalization code. Summarize their columns, row count, preview values, and the reviewer objection that still
  needs repair. Tell the next attempt what to preserve and what to change; do not tell it to rediscover sources unless
  the review or later evidence challenged source ownership, row scope, or cell values.
- If the prior attempt failed after producing a plausible final CSV/final_check because of invalid commit ids, blocked
  repeated tool calls, validation retries, or another mechanical protocol issue, preserve the prior source-backed row
  set and output columns. Tell the next attempt to fix finalization mechanics, not to restart source discovery.
- If a reviewer rejected only unit/scale, output shape, helper columns, blank/null handling, or display formatting, say
  to repair only that representation issue while preserving the unchallenged source-backed rows, filters, joins, and
  selected values.
- If SQLite reported `no such table` for a named source, preserve that as a source-surface clue. Tell the next attempt
  to check document-backed `table_hint`/`doc_path` matches and helper tables before trying near-match SQLite tables.
- Preserve warnings about dropped blank rows, source display string normalization, and same-timestamp event ties when
  they appear in prior outputs, reviews, or code.
- Recommended next actions must be specific continuation steps, not broad restarts.
""".strip()

HANDOFF_STALE_WARNING = (
    "This handoff summarizes prior attempt logs. Treat it as an evidence map, not proof. "
    "Attempts share the same OUTPUT_DIR/work workspace; reuse saved artifacts and final_check as evidence, but semantic "
    "memory resets each attempt, so verify before finalizing."
)


class HandoffMarkdown(BaseModel):
    markdown: str = Field(description="The Markdown handoff for the next attempt.")


async def render_attempt_handoff(
    output_dir: Path,
    *,
    next_attempt: int,
    model_config: ModelConfig,
    handoff_dir: Path | None = None,
) -> str:
    source_pack = build_attempt_handoff_source_pack(output_dir, next_attempt=next_attempt)
    if not source_pack.attempts:
        return "(none)"

    # NOTE: 二週目 briefing 用に別 pass の attempt ログを要約するとき、生成物を呼び出し元の
    # ディレクトリへ書けるようにする (既定は従来どおり次 attempt のログ配下)
    handoff_dir = handoff_dir or output_dir / "logs" / f"attempt_{next_attempt}"
    _write_handoff_json(handoff_dir / "handoff_source.json", source_pack.model_dump(mode="json"))
    fallback = render_deterministic_handoff(source_pack)
    try:
        markdown, metadata = await _generate_agent_handoff(source_pack, model_config=model_config)
        markdown = _normalize_agent_markdown(markdown)
        _write_handoff_json(
            handoff_dir / "handoff_generated.json",
            {
                "kind": "agent",
                "markdown": markdown,
                **metadata,
            },
        )
        return markdown
    except Exception as error:
        _write_handoff_json(
            handoff_dir / "handoff_generated.json",
            {
                "kind": "deterministic_fallback",
                "error_type": type(error).__name__,
                "error_message": truncate_middle(str(error), limit=1_000),
                "markdown": fallback,
            },
        )
        return fallback


def render_deterministic_handoff(source_pack: AttemptHandoffSourcePack) -> str:
    if not source_pack.attempts:
        return "(none)"

    carry_forward: list[str] = []
    blocking_issues: list[str] = []
    open_decisions: list[str] = []
    do_not_repeat: list[str] = []
    next_actions: list[str] = []

    for attempt in source_pack.attempts:
        _extend_unique(blocking_issues, _attempt_blocking_issues(attempt), limit=14)
        _extend_unique(carry_forward, _attempt_carry_forward(attempt), limit=18)
        _extend_unique(open_decisions, _attempt_open_decisions(attempt), limit=12)
        _extend_unique(do_not_repeat, _attempt_do_not_repeat(attempt), limit=10)

    has_repeated_identical_code = any(
        any(execution.warning_type == "RepeatedIdenticalCode" for execution in attempt.executions)
        for attempt in source_pack.attempts
    )

    if carry_forward:
        next_actions.append("Continue from the committed decisions and useful finalization metadata above.")
    if any(attempt.candidate_finals for attempt in source_pack.attempts):
        next_actions.append(
            "Use saved candidate_final artifacts as repair anchors: preserve their unchallenged rows and values, then "
            "fix only the named reviewer objection such as output shape, units, display formatting, or extra columns."
        )
    if any(attempt.reviews for attempt in source_pack.attempts):
        next_actions.append(
            "Address only the challenged reviewer scope; keep unchallenged source-backed row selection, filters, "
            "joins, metrics, and calculations unless new evidence contradicts them."
        )
    if open_decisions:
        next_actions.append(
            "Resolve genuine open decisions with task-local evidence, or call complete_task when the remaining "
            "semantic tasks are only finalization-only work and the final answer is already known."
        )
    if has_repeated_identical_code:
        next_actions.append(
            "If prior output already resolved the final rows, columns, and values, commit only if needed for a genuine "
            "semantic decision; otherwise call complete_task from source data or a differently named saved candidate "
            "artifact."
        )
    if _has_mechanical_finalization_failure(source_pack):
        next_actions.append(
            "Treat validation retries, invalid commit ids, and blocked repeated tool calls after a known final artifact "
            "as mechanical finalization issues; preserve the source-backed answer and retry complete_task with corrected "
            "arguments."
        )
    next_actions.append(
        "Use the shared OUTPUT_DIR/work artifacts directly when they are stable, but complete_task must write a fresh "
        "final CSV from source data or a differently named saved candidate artifact."
    )

    lines = [HANDOFF_STALE_WARNING, ""]
    lines.extend(_render_section("Carry Forward", carry_forward))
    lines.extend(_render_section("Blocking Issues", blocking_issues))
    lines.extend(_render_section("Open Decisions", open_decisions))
    lines.extend(_render_section("Do Not Repeat", do_not_repeat))
    lines.extend(_render_section("Next Actions", next_actions, numbered=True))
    return truncate_middle("\n".join(lines).strip(), limit=MAX_HANDOFF_CHARS)


async def _generate_agent_handoff(
    source_pack: AttemptHandoffSourcePack, *, model_config: ModelConfig
) -> tuple[str, dict[str, Any]]:
    prompt = f"[attempt_handoff_source_pack]\n{source_pack.render_for_agent()}"
    agent = cast(
        Agent[None, HandoffMarkdown],
        Agent(
            model_config.attempt_handoff.build_model(),
            output_type=HandoffMarkdown,
            system_prompt=HANDOFF_SYSTEM_PROMPT,
            retries=1,
        ),
    )
    timeout_seconds = model_config.attempt_handoff.timeout_seconds or HANDOFF_AGENT_TIMEOUT_SECONDS
    timeout_seconds = min(timeout_seconds, HANDOFF_AGENT_TIMEOUT_SECONDS)
    async with asyncio.timeout(timeout_seconds):
        result = await agent.run(prompt)
    metadata = {
        "usage": dataclasses.asdict(result.usage()),
        "run_id": result.run_id,
        "messages": serialize_model_messages(result.all_messages()),
        "actions": extract_actions(result.all_messages()),
    }
    return result.output.markdown, metadata


def _normalize_agent_markdown(markdown: str) -> str:
    text = markdown.strip()
    if not text:
        raise ValueError("Handoff agent returned empty Markdown.")
    if HANDOFF_STALE_WARNING not in text:
        text = f"{HANDOFF_STALE_WARNING}\n\n{text}"
    missing_headings = [heading for heading in REQUIRED_HEADINGS if heading not in text]
    if missing_headings:
        raise ValueError(f"Handoff agent omitted required headings: {', '.join(missing_headings)}")
    return truncate_middle(text, limit=MAX_HANDOFF_CHARS)


def _attempt_carry_forward(attempt: AttemptSourcePack) -> list[str]:
    items: list[str] = []
    attempt_label = _attempt_label(attempt)
    for commit in attempt.semantic_commits:
        items.append(f"{attempt_label} committed {commit.task_id}: {commit.message}")
    for finalization in attempt.finalizations:
        columns = ", ".join(finalization.columns) if finalization.columns else "(unknown columns)"
        row_count = "unknown" if finalization.row_count is None else str(finalization.row_count)
        items.append(
            f"{attempt_label} finalization used `{finalization.final_csv_path}` with columns [{columns}] and "
            f"row_count={row_count}; reuse this as evidence, but complete_task must write a fresh final CSV."
        )
        if finalization.column_justifications:
            items.append(
                f"{attempt_label} column justifications: " + " | ".join(finalization.column_justifications[:4])
            )
        if finalization.alternative_decisions:
            items.append(
                f"{attempt_label} alternative decisions: " + " | ".join(finalization.alternative_decisions[:4])
            )
    for candidate in attempt.candidate_finals:
        columns = ", ".join(candidate.columns) if candidate.columns else "(unknown columns)"
        preview = json.dumps(candidate.preview_rows, ensure_ascii=False)
        items.append(
            f"{attempt_label} saved `{candidate.path}` as a candidate final artifact with columns [{columns}], "
            f"row_count={candidate.row_count}, sha256={candidate.sha256[:12]}, preview_rows={preview}. Use it as a "
            "repair anchor if later reviews only challenged representation or finalization mechanics."
        )
    if not items:
        for execution in attempt.executions[:3]:
            if execution.intent:
                items.append(f"{attempt_label} ran code for: {execution.intent}")
    return items


def _attempt_blocking_issues(attempt: AttemptSourcePack) -> list[str]:
    items: list[str] = []
    attempt_label = _attempt_label(attempt)
    outcome = attempt.outcome
    if outcome.status == "error":
        message = f"Attempt {attempt.attempt} ended with {outcome.reason}"
        if outcome.error_type:
            message += f" ({outcome.error_type})"
        if outcome.error_message:
            message += f": {outcome.error_message}"
        items.append(message)
    for failure in attempt.protocol_failures:
        items.append(f"Attempt {attempt.attempt} protocol failure: {failure}")
    for review in attempt.reviews:
        if review.passed:
            continue
        message = f"{attempt_label} reviewer {review.reviewer} failed"
        if review.issues:
            message += ": " + " | ".join(review.issues[:3])
        elif review.retry_message:
            message += f": {review.retry_message}"
        items.append(message)
    for execution in attempt.executions:
        if execution.returncode not in {None, "0"} or execution.warning_type:
            message = f"{attempt_label} code issue in `{execution.title}`"
            if execution.returncode is not None:
                message += f" returncode={execution.returncode}"
            if execution.warning_type:
                message += f" warning={execution.warning_type}"
            if execution.message:
                message += f": {execution.message}"
            if execution.error_excerpt:
                message += f": {execution.error_excerpt}"
            items.append(message)
    return items


def _has_mechanical_finalization_failure(source_pack: AttemptHandoffSourcePack) -> bool:
    finalization_seen = any(attempt.finalizations for attempt in source_pack.attempts)
    protocol_text = " ".join(
        [
            *(attempt.outcome.error_message or "" for attempt in source_pack.attempts),
            *(failure for attempt in source_pack.attempts for failure in attempt.protocol_failures),
        ]
    ).casefold()
    if not finalization_seen:
        finalization_seen = any(
            "final" in (execution.title or "").casefold() or "final" in (execution.intent or "").casefold()
            for attempt in source_pack.attempts
            for execution in attempt.executions
        )
    return finalization_seen and any(
        marker in protocol_text
        for marker in [
            "invalid commit",
            "blocked",
            "validation",
            "exceeded maximum retries",
            "repeated",
        ]
    )


def _attempt_open_decisions(attempt: AttemptSourcePack) -> list[str]:
    items: list[str] = []
    attempt_label = _attempt_label(attempt)
    for commit in attempt.semantic_commits:
        ambiguous = commit.ambiguous.strip()
        if ambiguous and ambiguous.lower() not in {"none", "n/a", "no ambiguity"}:
            items.append(f"{attempt_label} unresolved from {commit.task_id}: {ambiguous}")
        for task in commit.pending_tasks:
            items.append(f"{attempt_label} pending task: {task}")
    for review in attempt.reviews:
        if not review.passed and review.retry_message:
            scope_note = _review_scope_note(review)
            items.append(f"{attempt_label} reviewer-required recheck{scope_note}: {review.retry_message}")
    return items


def _review_scope_note(review: ReviewSource) -> str:
    if review.reviewer in {"output_field_llm", "shape", "single_column_duplicate"}:
        return " (final output fields/provenance only)"
    if review.reviewer == "blank_cell_advisory":
        return " (blank-cell warning only)"
    return ""


def _attempt_do_not_repeat(attempt: AttemptSourcePack) -> list[str]:
    items: list[str] = []
    if attempt.outcome.reason in {"model_behavior_or_retry_limit", "attempt_timeout", "usage_limit_exceeded"}:
        items.append(f"Do not repeat the attempt {attempt.attempt} pattern that ended with {attempt.outcome.reason}.")
    if any(
        "multiple tool calls" in failure or "more than one tool call" in failure
        for failure in attempt.protocol_failures
    ):
        items.append("Do not emit multiple tool calls in one response; use exactly one tool call and wait.")
    if any("unknown semantic task_id" in failure for failure in attempt.protocol_failures):
        items.append(
            "Do not retry commit with invented or stale task ids. Use an exact pending semantic task id from the latest "
            "tasks section, or call complete_task when the final table is already known."
        )
    if any(execution.warning_type == "RepeatedIdenticalCode" for execution in attempt.executions):
        items.append(
            "Do not call run_python again with code already rejected as repeated identical code. Use prior output, "
            "commit only if a genuine semantic decision still needs to be recorded, call complete_task if the answer "
            "is known, or write different code for a new source/field/candidate/parsing strategy."
        )
    return items


def _attempt_label(attempt: AttemptSourcePack) -> str:
    if attempt.workspace_scope == "shared_task_workspace":
        return f"Shared workspace after attempt {attempt.attempt}"
    return f"Attempt {attempt.attempt}"


def _render_section(title: str, items: list[str], *, numbered: bool = False) -> list[str]:
    lines = [f"## {title}"]
    if not items:
        lines.extend(["(none)", ""])
        return lines
    for index, item in enumerate(items, start=1):
        prefix = f"{index}. " if numbered else "- "
        lines.append(prefix + item)
    lines.append("")
    return lines


def _extend_unique(target: list[str], items: list[str], *, limit: int) -> None:
    for item in items:
        if item and item not in target:
            target.append(item)
        if len(target) >= limit:
            return


def _write_handoff_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
