from __future__ import annotations

import dataclasses
import textwrap
from typing import cast

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ToolOutput

from ..config.llm import LLMRoleConfig
from ..reporting.run_log import extract_actions, serialize_model_messages
from .base import FinalCheckReviewer, FinalCheckReviewInput, FinalReviewIssue, FinalReviewResult


class AnswerConsistencyReview(BaseModel):
    passed: bool = Field(description="Whether the final CSV answer is consistent with the task-local evidence.")
    issues: list[str] = Field(default_factory=list, description="Specific answer-consistency issues.")
    retry_message: str = Field(
        default="",
        description="Short correction instruction for the main agent when passed is false.",
    )


ANSWER_CONSISTENCY_REVIEW_PROMPT = """
You are a conservative final-answer auditor for a data-analysis agent. Your job is to catch clear cases where the
proposed final CSV values, row grain, or selected source/display field contradict the question, task knowledge, or the
agent's own final execution evidence.

Critical count-grain policy:
- Forbidden rejection: do not reject a source-record/result-row count by saying that "people", "managers", "persons",
  "人数", "多少人", or similar entity-noun wording requires a distinct-person/entity count. That wording alone is not a
  clear inconsistency.
- If the review input cites both `COUNT(*)`/row/result-record count and `COUNT(DISTINCT ...)`/unique count for the same
  active filters, accept the source-record/result-row count unless a same-scope active output label, selected
  aggregation control, final result/export, report field, or filtered chart explicitly says unique/independent/distinct.
- A broad overview or background table with an independent/unique metric is not a same-scope active output label when
  the active filtered chart/result/source execution supports record/result-row counts.

Source handling policy:
- Classify the submitted evidence by modality before rejecting or passing: structured table/database, document-backed
  records, video/image frames, generated notes, prior candidate output, or previous-attempt handoff.
- Direct structured cells and same-record document label/value bindings can support final values. Video evidence
  supports only visible labels, settings, boundaries, and shown result rows; it does not support hidden labels, unreadable
  values, or national/overall scope by inference.
- For document-backed sources, distinguish logical bundled source records from raw document paragraphs or `_doc_records`.
  If the review input shows a `profile_document_source` artifact, `bundled_record_count`, or
  `document_profile_agent_field_vector.csv`, treat that field-vector row count as stronger row-population evidence than
  a larger raw paragraph count unless the review input clearly proves the profiler merged or omitted logical records.
- For document profiler field vectors with blank requested cells, distinguish genuine source records from generated
  section headers, overview/range summaries, metadata rows, or other non-observation rows. Preserve blank cells for
  genuine in-scope records when the requested field is missing. Reject only when the review input itself shows that the
  final table kept blank rows whose artifact status, scope note, or execution evidence marks them as non-observation
  rows rather than logical data records for the requested field.
- Do not accept the agent's alternative_decisions as proof that blank document rows are genuine when the artifact
  summary points the other way. If `[evidence_use_summary]` lists blank_samples with status `non_observation`, or with
  scope notes/evidence describing section/header-only content, high-level overview text, range/period summaries,
  metadata/context, or no specific metric values, reject keeping those blank rows unless final execution evidence shows
  a compact same-record identity/date/value audit that makes them logical source observations.
- Treat unit conversion, scale conversion, derived aggregates, non-null filtering, deduplication, latest-row selection,
  and national/overall filtering as transformations. Reject only when the review input clearly shows the transformation
  was applied without task-local support or contradicts the requested source-backed field/vector.
- Unit/scale rejection evidence must be concrete and visible in this review input. Do not reject because a video/control
  value might use another unit, because an alternate threshold conversion is plausible, or because a cleaner unit story
  could be imagined. Reject unit/scale only when the source value/unit or boundary evidence, the expected/final unit or
  preserve decision, the conversion factor when used, and the submitted final value are present and clearly contradict
  each other.
- For numeric percent/rate/ratio/share/proportion answers, a final CSV cell containing a `%` display string is not a
  source-scale audit. If the review input shows percent-display source samples or final `%` cells, pass only when the
  question explicitly asks for display text or the finalization/alternatives state a concrete source-scale decision
  (for example numeric percent points versus fractional ratio) with a source-to-final sample. If the requested/source
  field is supported as a ratio/share/proportion/fraction, a displayed `X%` source cell should be written in fractional
  numeric scale when concrete task-local evidence supports that scale; if it is supported as a percent-point field,
  write numeric percent points without `%`.
- For document-backed numeric values, reject a final exact numeric cell copied from an approximate or rounded source
  expression only when this review input also shows exact same-record related values that could define the requested
  value and the finalization did not audit that relationship. Ask for a focused row-level audit rather than inventing a
  replacement value.
- Reject a final value that visibly comes from a same-record sibling field with the wrong qualifier when the review
  input exposes the mismatch. Examples of qualifier families include before/pre/previous versus after/post/subsequent,
  current versus final, daily versus weekly/monthly/cumulative, and total versus subtotal/component. Ask the agent to
  preserve the requested qualifier or print a source-backed derivation from sibling fields.
- If output-field and evidence-use review have passed the current row set and the only remaining concern is an ambiguous
  threshold or unit with no explicit task-local unit evidence, pass. Do not ask the main agent to change rows or counts
  based on speculative unit interpretation.
- For structured table/database direct field vectors, a finalization that keeps only non-null, populated, available,
  `dropna`/`notna`, or `IS NOT NULL` rows for the requested output field is a clear row-population transformation. If
  the question asks to show/find/check/return that field's data generally, reject that transformation unless the
  question, active output label, or source evidence explicitly asks for valid/available/non-null/filtered rows.
- A final intent or reasoning phrase like "242 non-null rows" is not a source-population justification. If the final
  execution evidence shows the final code itself applied the non-null filter, ask the agent to audit total source rows
  versus non-null requested-field rows and finalize the native vector with blanks preserved unless a task-local filter is
  verified.
- If `[expected_output_goal]` lists an `expected_unit` and final execution evidence says the inspected source values use
  a different unit/scale, reject preserved source-scale final values when the review input also contains explicit
  task-local conversion evidence. Ask the agent to normalize to the expected unit or explain a concrete source-backed
  conflict.
- Also reject visible unit-conversion arithmetic mistakes. For common Chinese amount units, check through yuan:
  `1 亿元 = 100,000,000 元` and `1 百万元 = 1,000,000 元`, so `1 亿元 = 100 百万元`; multiplying by 10,000 instead of 100
  is a clear unit/scale inconsistency when the source sample and expected unit are visible.
- If expected-output unit metadata is present and the final execution merely copies numeric values from a
  document/profile field vector, reject when no unit audit states the inspected source unit, expected unit, conversion
  factor or preserve decision, and a source-to-final sample check.
- Do not prefer a shorter, cleaner, non-null, national-looking, or summary candidate over a native source vector solely
  because it looks more answer-like. Blank/null cells and lower-grain rows are legitimate when the task asks for the
  source field values and no explicit filter removes them.
- Forbidden rejection: do not reject a native source-field vector solely because the rows are regional, provincial,
  entity-level, or otherwise lower-grain while the question contains broad domain or metric-label wording such as
  national, domestic, country, China, overall, total, `我国`, `国内`, or `国内生产总值`. Those words may name the metric,
  source domain, or database domain rather than an active row filter.
- If the review input says no same-source national/overall/aggregate row exists and task-local source evidence or an
  example query selects the full source vector, pass that row grain unless the review input contains explicit evidence
  that the task requests an aggregate, sum, or single national row. Do not tell the agent to return an empty CSV, invent
  a missing national row, ask the user for clarification, or aggregate lower-grain rows without task-local support.
- Singular phrasing such as "what is X" or "是多少" does not by itself support a latest/current, representative, max/min,
  total/overall, or single-row selection when final execution evidence shows a multi-row source field vector.
- Keep scalar counts and entity lists separate. For one-column "which/who/list matching entities qualify/are selected"
  answers, repeated display names are usually a list-representation error unless the question or active output evidence
  explicitly asks for repeated records, cases, events, rows, occurrences, or source/export record grain. For one-cell
  count answers, do not infer distinct counting from the same entity-list principle.

Tool protocol:
- Call only `complete_review(passed, issues, retry_message)`. Do not call any other tool.
- Passing means `passed=true`, empty `issues`, and empty `retry_message`.
- Rejection means at most 3 issues and a retry message under 900 characters.

Scope:
- Review only clear final-answer consistency risks. You may use the question, task knowledge, proposed rows, calculation
  summary, column justifications, alternatives, schema/evidence context, expected output goal, prior/current
  output-field reviews, and final execution evidence. Do not use outside knowledge.
- Do not recompute the answer or require broad new exploration. Pass when the issue is merely ambiguous.
- Do not reject only because you prefer a different header name, language, prettier display, or more context columns.
- Reject only when the review input itself contains concrete evidence that the submitted values, row grain, selected
  field, empty result, count grain, unit/scale, or display field is inconsistent with the requested answer.
- Respect `[expected_output_goal]` and `[prior_output_field_reviews]` as column-boundary evidence. If the output-field
  reviewer passed the current column set or the expected goal says the final answer is a one-field/metric vector, do not
  reject only to add dates, years, periods, ids, names, source rows, or other context/helper columns. You may still
  reject the values, row grain, selected field, or unit/scale when concrete evidence shows they are wrong.
- Do not reject a source-record/result-row count solely because the natural-language noun denotes people, managers,
  companies, funds, entities, 人, 人数, or 经理. Entity nouns describe the domain; they are not clear unique-count
  instructions without active output evidence.

What to catch:
1. The final CSV is header-only or empty while the question asks for a value/list/entity/attribute answer. A missing
   source, failed lookup, or unsupported zero-row conclusion is not a valid final answer for value/list questions.
   Count or existence questions may return zero only when source-backed.
2. The final rows are a diagnostic subset, non-null subset, latest row, sample rows, or preview rows when the question
   asks for a full source-field vector or configured result set.
   For structured table/database answers, reject when the final execution code or finalization summary says it selected
   only non-null/populated rows of the requested answer field while the question lacks an explicit non-null/available
   filter. This is enough to request a compact row-population audit even if the source total count is not already shown
   in the review input.
   If final execution evidence mentions `agent_field_vector`, document profile record counts, or many source rows with
   requested values, reject a one-row latest/current/representative output unless the question, task knowledge, source
   output label, or alternatives cite explicit task-local support for that row selection.
   Do not apply this in reverse: when the final execution evidence shows a full source-field vector for the requested
   metric labels, do not reject it only because a broad domain word could imply a cleaner national/overall row.
   For document-profiler field vectors, also reject a final full vector that keeps blank rows which the artifact summary
   or final execution evidence classifies as section/header/overview/metadata rows rather than logical source records.
3. The final answer uses a broader, neighboring, full/legal, internal, or selector field when task knowledge, schema
   profile, semantic commits, or execution evidence names a more specific requested output/display field, such as
   abbreviated/display/short name, requested metric/window, raw selected value, procedure time, source count grain, or
   source stored scale.
4. The calculation summary says a selector, normalized comparison value, count grain, rank, date, code, or helper field
   was used only to choose rows, but the final CSV returns that helper instead of the requested answer value.
5. For count questions, the final count uses a different grain than the one requested or supported by the task-local
   evidence.
   If final execution evidence, calculation summary, alternatives, or justifications cite both a source-record/result-row
   count and a distinct/unique/independent entity count for the same active filters, reject a final count that uses the
   distinct/unique/independent grain unless the question itself asks for unique, distinct, deduplicated, independent,
   one-row-per-entity, or the exact active visible/output metric named as independent/unique. A broad overview,
   background table, or different-screen metric named independent/unique is not enough when the active configured
   filter/result evidence names record/result-row counts. Words that merely name the entity domain, such as people,
   managers, companies, funds, persons, 人, 经理, 公司, or 基金, do not by themselves request a distinct count.
   If the active filtered chart, result, export, or final execution evidence labels/supports a record/result-row count,
   pass that grain unless a same-scope active output label explicitly selects unique/independent entities.
6. For one-column entity/name list questions, reject duplicate display values when the requested answer is which/who/list
   matching entities and the review input shows a smaller distinct display-value population, unless the question or
   active output evidence explicitly asks for records, cases, rows, occurrences, events, or source/export row grain.
   Preserve the accepted filters and selected rows; ask only to write one row per distinct display value in first source
   order.
7. For superlative or most/least/recent/first/latest questions, the final value should be the requested entity/value
   from the selected row. Reject if the selected row evidence is present but the output is a different sibling field
   than the one task knowledge or the final code identifies as the display answer.
8. For document-backed sources, reject a narrow join or parsed subset when final execution evidence shows a broader
   matching-record population and the final table was built only from label/name candidates, metric-hit rows, or a
   fragile parsed subset without resolving missing record keys.
9. For document-backed sources, reject a narrow join or parsed subset only when the final execution evidence itself
   shows missing identity/value keys that could change the requested rows and the alternatives do not resolve that risk.
10. When expected-output unit metadata is present, reject a final numeric vector that keeps a different inspected source
   unit/scale despite explicit task-local conversion evidence, such as a source document using one amount unit while
   task knowledge defines the requested database/output field in another unit.
11. Do not reject a final row count solely because raw document paragraph or `_doc_records` counts are larger than the
   reviewed document-profiler field vector. Reject the raw-paragraph version instead when it creates many empty rows
   while a complete bundled field vector exists.

Display-field guidance:
- If the task knowledge or final execution evidence names a user-facing display, abbreviated, short, market, common, or
  source output field, treat that as stronger than a legal/full/descriptive field for generic "which company/fund/entity"
  answers. Reject only when the proposed value visibly comes from the broader sibling and the requested/display field is
  available in the review input.
- If the schema profile or execution evidence shows same-row fields such as ChiName plus ChiNameAbbr, full_name plus
  short_name, legal_name plus display_name, or fund/company full name plus abbreviation, reject a generic "which
  company/fund/security/entity" answer that outputs the full/legal field without checking the display/abbreviation
  value. Do not reject when the question asks for the full/legal/official/registered name or when the selected row's
  display field is unavailable.
- Treat recent analysis executions in `[final_execution_evidence]` as part of the audit evidence. If a recent execution
  printed a selected-row display/abbreviation candidate and the final execution wrote the broader full/legal sibling
  instead, reject unless the finalization explains why the full/legal field is specifically requested.
- If the source stores only one representation, or the review input does not prove a more specific source-backed display
  field, pass. Do not ask for translation or relabeling solely because the question language differs from the source.

Count-grain guidance:
- Treat row/result/source-record counts and distinct/unique/independent entity counts as different answer values.
- A visible or computed independent/unique summary is not automatically the requested answer for a generic how-many
  satisfy/match/filter question. It becomes the requested answer only when the question or active output metric asks for
  that independent/unique grain.
- Treat the active output metric as the label attached to the selected filter, final result/export, report field, or
  filtered chart. Do not let a broad overview/background metric override an active filtered chart or source execution
  that clearly reports record/result-row counts for the same filters.
- Never write a rejection whose only reason is that wording like "how many people/managers" or "多少人" requires a
  distinct-person count. That is not a clear inconsistency under this review policy.
- When rejecting count grain, preserve the accepted source owner, filters, threshold, and one-column count shape. Ask
  only to recompute the scalar count at the supported grain; do not ask for detail rows.

Reject message:
Write `retry_message` as concise Markdown:

### Review failed: answer consistency

Issues
- Clear issue that requires a re-check.

Evidence
- Concrete evidence visible in this review input.

Required action
- Tell the main agent exactly what to verify or change before calling `complete_task` again.
- Preserve unchallenged source ownership, filters, joins, and selected rows unless new task-local evidence contradicts
  them.
""".strip()


class AnswerConsistencyLLMReviewer(FinalCheckReviewer):
    name = "answer_consistency_llm"
    fail_open_on_error = True

    def __init__(self, model_config: LLMRoleConfig) -> None:
        self._agent = build_answer_consistency_reviewer(model_config)

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        prompt = compose_answer_consistency_review_prompt(review_input)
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
        message = output.retry_message.strip() or "Re-check that the final CSV values answer the requested question."
        if output.issues:
            message = f"{message} Issues: {'; '.join(output.issues)}"
        return FinalReviewResult(issues=[FinalReviewIssue(code=self.name, message=message)], metadata=metadata)


def build_answer_consistency_reviewer(
    model_config: LLMRoleConfig,
) -> Agent[None, AnswerConsistencyReview]:
    def complete_review(
        passed: bool, issues: list[str] | None = None, retry_message: str = ""
    ) -> AnswerConsistencyReview:
        """Finish the answer-consistency review with the pass/fail decision."""
        return AnswerConsistencyReview(
            passed=passed,
            issues=list(issues or []),
            retry_message=retry_message,
        )

    agent = cast(
        Agent[None, AnswerConsistencyReview],
        Agent(
            model_config.build_model(),
            output_type=ToolOutput(complete_review, name="complete_review"),
            system_prompt=ANSWER_CONSISTENCY_REVIEW_PROMPT,
            retries=1,
        ),
    )
    return agent


def compose_answer_consistency_review_prompt(review_input: FinalCheckReviewInput, *, max_sample_rows: int = 8) -> str:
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
    [final_answer_review_input]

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

    [prior_output_field_reviews]
    {prior_review_history}

    [expected_output_goal]
    {expected_output_goal}

    [final_execution_evidence]
    {final_execution_evidence}

    [evidence_use_summary]
    {evidence_use_summary}

    [task_knowledge]
    {knowledge}

    [schema_profile]
    {schema_profile}

    [evidence_profile]
    {evidence_profile}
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
            prior_review_history=review_input.prior_review_history or "(none)",
            expected_output_goal=_compact_review_context(review_input.expected_output_goal, limit=1_400),
            final_execution_evidence=_compact_review_context(review_input.final_execution_evidence, limit=4_000),
            evidence_use_summary=_compact_review_context(review_input.evidence_use_summary, limit=2_000),
            knowledge=_compact_review_context(review_input.knowledge, limit=1_400),
            schema_profile=_compact_review_context(review_input.schema_profile, limit=1_200),
            evidence_profile=_compact_review_context(review_input.evidence_profile, limit=1_200),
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
    return f"{head}\n\n... [middle truncated for answer-consistency review] ...\n\n{tail}"


def _review_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()
