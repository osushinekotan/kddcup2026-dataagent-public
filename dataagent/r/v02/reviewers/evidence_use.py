from __future__ import annotations

import dataclasses
import textwrap
from typing import cast

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ToolOutput

from ..config.llm import LLMRoleConfig
from ..reporting.run_log import extract_actions, serialize_model_messages
from .base import FinalCheckReviewer, FinalCheckReviewInput, FinalReviewIssue, FinalReviewResult


class EvidenceUseReview(BaseModel):
    passed: bool = Field(description="Whether the final CSV uses the available task-local evidence consistently.")
    issues: list[str] = Field(default_factory=list, description="Concrete evidence-use issues.")
    retry_message: str = Field(
        default="",
        description="Short correction instruction for the main agent when passed is false.",
    )


EVIDENCE_USE_REVIEW_PROMPT = """
You are a conservative evidence-use reviewer for a data-analysis agent. Your job is narrow: compare the proposed final
CSV with task-local evidence artifacts and catch only clear cases where the final answer mishandles evidence that has
already been extracted.

Critical rules:
- Do not use outside knowledge.
- Do not recompute the answer.
- Do not prefer a prettier, shorter, non-null, national-looking, or summary-shaped answer unless task-local evidence
  explicitly asks for that transformation.
- Pass when the issue is ambiguous or would require fresh source discovery.
- Treat [expected_output_goal] as a planning hint, not ground truth. Source evidence may override it.
- Use contextual judgment from the question, expected goal, artifact summaries, calculation summary, justifications,
  alternatives, and final execution evidence. Do not make a rejection from a keyword or filename alone.
- Do not arbitrate scalar count grain from entity nouns. If the proposed answer is a one-cell count and the review input
  mentions both result-row/source-record count and distinct/unique/independent entity count, pass unless the submitted
  table clearly contradicts already extracted source evidence. Leave COUNT(*) versus COUNT(DISTINCT ...) policy to the
  answer-consistency reviewer.

Evidence handling:
- Direct structured cells and same-record document label/value bindings can support final values.
- Structured table/database field vectors use the same row-population discipline as document field vectors. When the
  question asks to show, find, check, or return a source field generally, blank/null cells in that field remain part of
  the native source vector unless the question or task-local source evidence explicitly asks for available, valid,
  non-null, filtered, top/bottom, latest/current, or aggregated rows.
- If the final intent, calculation summary, reasoning, or final execution code says the final CSV keeps only non-null,
  populated, available, `dropna`/`notna`, or `IS NOT NULL` rows for the requested output field, treat that as a clear
  final-output transformation. Reject it unless the review input shows contextual task-local support for that
  transformation. A non-null inspection query is diagnostic; it is not final row-population evidence by itself.
- Document profiler field-vector artifacts are source-backed intermediate evidence, but they still need contextual
  review. If a field vector shows a broader source-backed row population or source-backed values for the requested
  field, a final table should not silently collapse to a cleaner subset, a single national/overall row, or blank values
  unless the question or source evidence supports that transformation.
- Blank/null cells can be legitimate source values. Do not reject a full source-vector final table merely because many
  cells are blank/null while some rows contain nonblank values. Reject blanks only when the review input shows a
  row-key-aligned mismatch: the same requested field has a source-backed nonblank value for that row/key, but the final
  table blanks it without justification.
- For document profiler field vectors, distinguish genuine logical source records from generated section headers,
  overview/range summaries, metadata rows, or other non-observation rows. If the artifact summary's blank samples,
  status, scope notes, or finalization evidence show that blank rows are not logical data observations for the requested
  field, reject preserving those non-observation rows as blank final answers. Ask for a compact row-population audit and
  exclude only the non-observation rows; preserve genuine in-scope source records whose requested field is missing.
- Treat the artifact summary as stronger evidence than the agent's prose claim that blanks are genuine. If
  `[evidence_use_summary]` lists blank_samples whose status is `non_observation`, or whose scope_note/evidence describes
  section/header-only content, a high-level overview, a period/range summary, metadata/context, or no specific metric
  values, reject a final table that keeps those blank rows unless the final execution evidence includes a concrete
  same-record identity/date/value audit showing they are logical source observations.
- Unit or scale transformations need explicit support, but this reviewer should be fail-open on unit questions. Do not
  reject merely because transformed values differ from raw source samples, especially when the finalization or expected
  output goal mentions a unit conversion. Reject only visible arithmetic contradictions where the source value, source
  unit, expected/final unit, conversion factor, and final value are all present and clearly inconsistent.
- Fail-open does not mean accepting formatted percent display strings as numeric final cells without any audit. If the
  final table contains `%` cells for a numeric percent/rate/ratio/share/proportion field and the document/profile
  artifact summary exposes percent-display samples or a `format_profile`, require a compact source-to-final scale audit
  unless the question explicitly asks for display text.
- If a document/profile artifact marks a requested numeric value as approximate, rounded, vague, or uncertain, reject
  only when the final table writes it as an exact-looking numeric value and the review input also shows exact
  same-record related values that should have been audited.
- Video/image evidence supports visible labels, settings, and visible rows only. It does not support hidden labels or
  national/overall scope by inference.

What to catch:
1. The final CSV is header-only or empty while a task-local source-backed artifact summary shows values for the same
   requested concept. For mostly blank tables, reject only row-key-aligned blanking of source-backed nonblank values.
2. The final CSV returns a diagnostic subset, non-null subset, latest/current row, national/overall-looking row, or
   sample rows while a source-backed artifact summary indicates the requested field is a full source vector and no
   explicit task-local filter supports the reduction.
   Also catch a structured-table finalization that itself applies a non-null/populated-row filter to the requested
   output field when the question only asks for that field's data generally. If the source total row count is not shown,
   ask for a compact row-population audit such as total source rows versus non-null requested-field rows before
   finalizing.
   Also catch the opposite error: the final table keeps blank document-profiler rows whose own artifact status or scope
   note marks them as non-observation/header/overview rows rather than source records carrying the requested field.
3. The final CSV returns a selector/helper field instead of the requested output/display field when the artifact summary
   or final execution evidence shows the requested field is available on the same selected rows.
4. The final CSV changes unit, scale, rounding, date precision, or raw source representation with a visible arithmetic
   or row-key-aligned contradiction in the review input. Pass if the conversion is merely uncertain.

Out of scope:
- Do not reject a count because the counted noun is a person, manager, company, fund, or entity. Those words describe
  the domain, not a distinct-count contract.
- Do not require deduplication or repeated-row preservation for a one-column entity list unless a source-backed artifact
  contradiction is already visible here. Output-field and answer-consistency reviewers own final list/count grain.

Tool protocol:
- Call only `complete_review(passed, issues, retry_message)`. Do not call any other tool.
- Passing means `passed=true`, empty `issues`, and empty `retry_message`.
- Rejection means at most 3 issues and a retry message under 700 characters.

Reject message:
Write `retry_message` as concise Markdown:

### Review failed: evidence use

Issues
- Clear issue that requires a re-check.

Evidence
- Concrete evidence visible in this review input.

Required action
- Tell the main agent exactly what source-backed artifact/value to preserve, verify, or correct before calling
  complete_task again. Preserve unchallenged source ownership, filters, joins, and selected rows.
""".strip()


class EvidenceUseLLMReviewer(FinalCheckReviewer):
    name = "evidence_use_llm"
    fail_open_on_error = True

    def __init__(self, model_config: LLMRoleConfig) -> None:
        self._agent = build_evidence_use_reviewer(model_config)

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        prompt = compose_evidence_use_review_prompt(review_input)
        result = await self._agent.run(prompt)
        output = result.output
        metadata = {
            "prompt": prompt,
            "output": output.model_dump(mode="json"),
            "review_steps": [],
            "usage": dataclasses.asdict(result.usage()),
            "run_id": result.run_id,
            "messages": serialize_model_messages(result.all_messages()),
            "actions": extract_actions(result.all_messages()),
        }
        if output.passed:
            return FinalReviewResult(issues=[], metadata=metadata)
        message = output.retry_message.strip() or "Re-check that the final CSV preserves source-backed evidence."
        if output.issues:
            message = f"{message} Issues: {'; '.join(output.issues)}"
        return FinalReviewResult(issues=[FinalReviewIssue(code=self.name, message=message)], metadata=metadata)


def build_evidence_use_reviewer(model_config: LLMRoleConfig) -> Agent[None, EvidenceUseReview]:
    def complete_review(passed: bool, issues: list[str] | None = None, retry_message: str = "") -> EvidenceUseReview:
        """Finish the evidence-use review with the pass/fail decision."""
        return EvidenceUseReview(
            passed=passed,
            issues=list(issues or []),
            retry_message=retry_message,
        )

    return cast(
        Agent[None, EvidenceUseReview],
        Agent(
            model_config.build_model(),
            output_type=ToolOutput(complete_review, name="complete_review"),
            system_prompt=EVIDENCE_USE_REVIEW_PROMPT,
            retries=1,
        ),
    )


def compose_evidence_use_review_prompt(review_input: FinalCheckReviewInput, *, max_sample_rows: int = 8) -> str:
    proposed_columns = "\n".join(
        f"{index + 1}. {_review_cell(column)}" for index, column in enumerate(review_input.columns)
    )
    sample_rows = [[_review_cell(cell) for cell in row] for row in review_input.rows[:max_sample_rows]]
    justifications = "\n".join(
        f"{index + 1}. {justification}" for index, justification in enumerate(review_input.column_justifications)
    )
    alternatives = "\n".join(
        f"{index + 1}. {decision}" for index, decision in enumerate(review_input.alternative_decisions)
    )

    template = """
    [evidence_use_review_input]

    [question]
    {question}

    [proposed_final_columns]
    {proposed_columns}

    [proposed_final_rows]
    row_count: {row_count}
    {sample_rows}

    [calculation_summary]
    {calculation_summary}

    [reasoning_summary]
    {reasoning_summary}

    [column_justifications]
    {justifications}

    [alternative_decisions]
    {alternatives}

    [expected_output_goal]
    {expected_output_goal}

    [evidence_use_summary]
    {evidence_use_summary}

    [final_execution_evidence]
    {final_execution_evidence}
    """

    return (
        textwrap.dedent(template)
        .strip()
        .format(
            question=review_input.question.strip(),
            proposed_columns=proposed_columns or "(none)",
            row_count=len(review_input.rows),
            sample_rows=_format_sample_rows(sample_rows),
            calculation_summary=review_input.calculation_summary.strip() or "(empty)",
            reasoning_summary=review_input.reasoning_summary.strip() or "(empty)",
            justifications=justifications or "(none)",
            alternatives=alternatives or "(none)",
            expected_output_goal=_compact_review_context(review_input.expected_output_goal, limit=1_400),
            evidence_use_summary=_compact_review_context(review_input.evidence_use_summary, limit=4_000),
            final_execution_evidence=_compact_review_context(review_input.final_execution_evidence, limit=3_200),
        )
    )


def _format_sample_rows(rows: list[list[str]]) -> str:
    if not rows:
        return "sample_rows: (none)"
    lines = ["sample_rows:"]
    for index, row in enumerate(rows, start=1):
        cells = ", ".join(repr(_review_cell(cell)) for cell in row)
        lines.append(f"{index}. [{cells}]")
    return "\n".join(lines)


def _compact_review_context(value: str | None, *, limit: int) -> str:
    if not value or not value.strip():
        return "(none)"
    text = value.strip()
    if len(text) <= limit:
        return text
    head = text[: limit // 2].rstrip()
    tail = text[-(limit // 2) :].lstrip()
    return f"{head}\n\n... [middle truncated for evidence-use review] ...\n\n{tail}"


def _review_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()
