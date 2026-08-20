from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

from pydantic_ai.messages import UserContent

from ...config.llm import BaseLLMConfig
from ...context.llm_agent import agentic_completion_async, image_url_content, text_content
from ...core.text import fenced_text
from ..deps import AgentDeps

MOVIE_AGENT_TIMEOUT_SECONDS = 180.0
MOVIE_AGENT_MAX_TOKENS = 8_192


async def ask_movie_agent(
    deps: AgentDeps,
    *,
    question: str,
    focus: str = "",
    expected_output: str = "",
) -> str:
    frame_paths = _movie_frame_paths(deps.task_dir)
    if not frame_paths:
        return _render_movie_agent_markdown(
            {
                "status": "no_movie_frames",
                "message": "No extracted movie snapshot images were found for this task.",
            }
        )

    work_dir = deps.resolved_work_dir() / "movie_agent"
    work_dir.mkdir(parents=True, exist_ok=True)
    call_id = _next_call_id(work_dir)
    request_path = work_dir / f"{call_id}_request.json"
    response_path = work_dir / f"{call_id}_response.md"

    content = _build_movie_agent_content(
        deps,
        frame_paths=frame_paths,
        question=question,
        focus=focus,
        expected_output=expected_output,
    )
    request_path.write_text(
        json.dumps(
            {
                "question": question,
                "focus": focus,
                "expected_output": expected_output,
                "frame_count": len(frame_paths),
                "frames": [_frame_ref(deps.task_dir, path) for path in frame_paths],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        movie_model = deps.llm_config.main.model.model_copy(update={"thinking_enabled": False})
        answer = await _chat_completion(movie_model, content=content)
    except Exception as error:
        payload = {
            "status": "error",
            "error_type": type(error).__name__,
            "message": str(error) or type(error).__name__,
            "request_path": request_path.relative_to(deps.output_dir).as_posix()
            if request_path.is_relative_to(deps.output_dir)
            else request_path.as_posix(),
        }
        return _render_movie_agent_markdown(payload)

    response_path.write_text(answer.strip() + "\n", encoding="utf-8")
    return _render_movie_agent_markdown(
        {
            "status": "success",
            "frame_count": len(frame_paths),
            "request_path": request_path.relative_to(deps.output_dir).as_posix()
            if request_path.is_relative_to(deps.output_dir)
            else request_path.as_posix(),
            "response_path": response_path.relative_to(deps.output_dir).as_posix()
            if response_path.is_relative_to(deps.output_dir)
            else response_path.as_posix(),
            "answer": answer,
        }
    )


def _movie_frame_paths(task_dir: Path) -> list[Path]:
    frame_root = task_dir / "movie_frames"
    if not frame_root.is_dir():
        return []
    return sorted(
        (path for path in frame_root.rglob("*.png") if path.is_file()),
        key=lambda path: path.relative_to(frame_root).as_posix(),
    )


def _build_movie_agent_content(
    deps: AgentDeps,
    *,
    frame_paths: list[Path],
    question: str,
    focus: str,
    expected_output: str,
) -> list[UserContent]:
    instruction = f"""
You are a movie evidence agent for a data-analysis task. Answer the main agent's visual question using only the provided
snapshot images and the task text below.

Your responsibility:
- Inspect selected states, highlighted rows/cells, labels, footnotes, visible sample rows, distractors, and temporal or
  sequence constraints in the snapshots.
- Separate visible rule evidence from examples, background/reference panels, pending/under-review screens, distractors,
  and incomplete preview rows.
- Do not query databases, infer hidden rows, or produce the final task answer unless the main agent explicitly asks for
  a visual-only answer.
- Even if the main-agent question asks which visible rows, entities, or values meet the rule, do not turn preview rows
  into the final answer set. Instead report each visible row's visual role and how it behaves under candidate predicates.
  The main agent owns the final database scope, query, and CSV.
- Exception for displayed-value questions: when the task asks according to the video/displayed detail page and the
  snapshots visibly bind the requested field values to one named entity or row, report those cells as
  visual-answer-ready. A later pending/export/loading workflow only means there may be hidden export rows; it does not
  make the already visible detail-card cells ambiguous for that entity.
- If the screen instructs the user to retrieve a full list from a database, treat visible rows as rule/examples/scope
  evidence only. Do not answer with only the visible rows unless the screen or task explicitly asks for shown examples.
- If visible text marks a value, card, or panel as reference, background, distractor, or not the active threshold/rule,
  treat that as negative evidence. List it under excluded visual values instead of reusing it as a required predicate
  unless a later active configuration explicitly selects the same value.
- When the visual rule could map to more than one database predicate, do not collapse it to one asserted predicate.
  Return competing candidate predicates with supporting and contradicting visual evidence, including strict versus
  inclusive boundary variants when visible values look like examples or cutoffs.
- If the visual evidence contradicts a candidate, do not name that candidate as definitive in the answer. Say the rule
  is ambiguous and recommend source validation across the competing predicates.
- If the main-agent question proposes a predicate, audit that predicate against other visible alternatives instead of
  simply confirming it. Include visually plausible alternatives even when they were not named in the question.
- Do not infer a column-to-column comparison solely because two numeric fields appear in the same visible rows. Include
  it as a candidate when plausible, but identify what visible text, symbols, labels, pass/fail status, or source wording
  actually supports the comparison. If that support is absent, keep per-field thresholds and field presence/non-null
  candidates in the comparison.
- Treat vague phrases such as "field rules" as ambiguous until the snapshots settle them. They may refer to selected
  fields, non-null/presence checks, per-field thresholds, column-to-column comparisons, or a saved query configuration.
- When a visible table contains numeric source fields but does not explicitly mark which rows are included or excluded,
  include lower-bound or upper-bound candidates from the visible numeric values as hypotheses. For each plausible
  boundary value, include both strict and inclusive variants when the image does not settle the operator. Do this even
  if a field-to-field comparison also looks semantically natural.
- For binned or interval charts with explicit included/excluded/status labels, derive boundary candidates from the
  transition between labeled buckets, not just from the lower edge of one bucket. If an interval `[A, B)` is labeled
  below-threshold/excluded and the next interval `[B, C)` is included, test boundary predicates around `B`; do not call
  `A` the threshold unless visible text explicitly says the threshold value is `A`. If multiple lower buckets are
  excluded, use the boundary between the last excluded bucket and the first included bucket as a candidate.
- For each visible numeric value in an active table, either include a threshold/boundary hypothesis that uses that value
  or explain why the value is not a plausible boundary. Avoid placeholders like X or Y when the image provides concrete
  values that can be tested against source data.
- Do not make `Visible Values To Test` only restate field-to-field checks. For numeric source fields, include concrete
  per-field boundary predicates such as `field > value` and `field >= value` when the value could plausibly be a cutoff,
  unless the image marks that value as reference/background/distractor or the field is plainly not a selector.
- On an active standard, rule, saved-query, screening, eligibility, or configured-filter screen, visible numeric values
  in source fields are boundary hypotheses even when no threshold label is shown. Prefer a compact set such as minimum,
  maximum, rounded, repeated, equality, or transition-looking values, and include strict/inclusive variants for those
  values. Do not require explicit threshold text before listing these as hypotheses for source validation.
- A table on a saved-standard, setup, configuration, or query-instruction screen is not a complete result set merely
  because rows are visible. Treat its rows as examples, preview rows, boundary checks, or ambiguous source rows unless
  the screen explicitly labels them as the full result, export, output, selected rows, included rows, or excluded rows.
- The row roles "included" and "excluded" are reserved for explicit visual evidence: status labels, selection marks,
  result/export wording, or direct include/exclude instructions. Never use "included" or "excluded" merely because a row
  satisfies or fails a candidate predicate. If the row role is inferred from a predicate rather than labeled by the
  image, call it "predicate-pass", "predicate-fail", "preview", "boundary", or "ambiguous" instead.
- Classify visible rows as included, excluded, sample/preview, boundary, distractor, background, or ambiguous when the
  image gives enough evidence. If the image does not settle a row's role, say so explicitly.
- Call out visible values that should be excluded from predicates because they are reference, background, or distractor
  values. Also call out visible values that are only hypotheses for database validation.
- State query implications such as candidate filters, grain, inclusion/exclusion, selected scope, comparison operator,
  row duplication policy, and temporal ordering. Mark uncertainty when the images do not settle it.
- If visible text mentions deduplication, unique entities, one-row-per-entity, or repeated rows, classify the evidence
  type: active final result/output/statistic label, selected aggregation control, help/instruction text, sample row, or
  model inference. Do not present a distinct-count aggregation as the final count grain when it is supported only by
  help/instruction text, sample rows, or repeated-row examples; report it as a candidate for source validation.
- For count-grain labels, separate broad overview/background tables from the active configured result. A label such as
  independent/unique on a general overview table is only a candidate metric unless the same label owns the active
  selected filter, final result/export, or report field. If the active filtered chart/result labels its counts as
  records/rows/items, report that record-grain evidence and do not promote an overview metric to the final grain.
- For annual, batch, reporting-period, quarter, or configured-window screens, separate the selected period/window from
  visible example, preview, or snapshot dates. Do not present visible dates as the complete final row scope unless the
  screen explicitly labels them as the full export/result or the main task asks for those exact dates. When both are
  visible, report the selected period as the scope owner and the visible dates as validation clues or examples.

Return concise Markdown with these sections:
## Answer
Say "ambiguous" instead of definitive when visible rows conflict with candidate predicates or row roles are unlabeled.
Do not list final qualifying entities here unless this is a visual-only task asking only about shown examples.
For displayed-value questions, list the visible answer values here when the requested entity, field labels, and cell
values are all readable in the snapshots. Say what remains optional to verify rather than calling the values ambiguous
only because an export task is pending or a broader table could exist.
## Candidate Predicate Comparison
Include field-to-field, per-field threshold, field presence/non-null, and excluded-reference candidates when relevant.
Do not rank a primary candidate when the snapshots do not provide explicit row-role labels or rule operators.
Use source-ready predicate strings where possible. Avoid abstract `X`/`Y` candidates when visible source values can
instantiate a compact boundary candidate. Per-field threshold candidates from `Visible Values To Test` should also
appear here, not only in the later checklist.
## Visible Values To Test
List concrete visible values that the main agent can test against source data. For each, include the field, value, visual
role, strict/inclusive boundary predicates to test when plausible, and any paired field-presence/non-null predicate that
could represent the second field rule. If a visible value should not be tested, say why.
This section should include source-checkable per-field boundary predicates, not only row-by-row field comparisons.
## Evidence
## Query Implications
For period/window questions, explicitly state whether the selected period or the visible dates own the source row scope.
## Uncertainties

Task question:
{deps.question.strip() or "(empty question)"}

Movie-agent question:
{question.strip() or "(empty question)"}

Focus:
{focus.strip() or "(none)"}

Expected output:
{expected_output.strip() or "A compact visual answer with frame evidence and query implications."}
""".strip()
    content: list[UserContent] = [text_content(instruction)]
    for frame_path in frame_paths:
        label = _frame_ref(deps.task_dir, frame_path)
        content.append(text_content(f"\nSnapshot: `{label}`"))
        content.append(image_url_content(_image_data_url(frame_path)))
    return content


async def _chat_completion(model_config: BaseLLMConfig, *, content: list[UserContent]) -> str:
    return await agentic_completion_async(
        model_config,
        content=content,
        seed=4096,
        max_tokens=MOVIE_AGENT_MAX_TOKENS,
        timeout_seconds=MOVIE_AGENT_TIMEOUT_SECONDS,
    )


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _frame_ref(task_dir: Path, path: Path) -> str:
    try:
        return path.relative_to(task_dir).as_posix()
    except ValueError:
        return path.as_posix()


def _next_call_id(work_dir: Path) -> str:
    existing = sorted(work_dir.glob("movie_agent_*.md"))
    return f"movie_agent_{len(existing) + 1:03d}"


def _render_movie_agent_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "## Movie Agent Result",
        "",
        f"- status: {payload.get('status', 'unknown')}",
    ]
    if payload.get("frame_count") is not None:
        lines.append(f"- frame_count: {payload['frame_count']}")
    if payload.get("request_path"):
        lines.append(f"- request_path: `{payload['request_path']}`")
    if payload.get("response_path"):
        lines.append(f"- response_path: `{payload['response_path']}`")
    if payload.get("error_type"):
        lines.append(f"- error_type: `{payload['error_type']}`")
    message = str(payload.get("message") or "").strip()
    if message:
        lines.extend(["", "### message", fenced_text(message)])
    answer = str(payload.get("answer") or "").strip()
    if answer:
        lines.extend(["", "### answer", answer])
    return "\n".join(lines)
