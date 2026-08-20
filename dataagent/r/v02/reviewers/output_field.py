from __future__ import annotations

import dataclasses
import json
import textwrap
from collections import Counter
from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext, ToolOutput
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart, ToolReturnPart

from ..config.constants import MAX_OUTPUT_FIELD_HISTORY_FIELD_CHARS, MAX_OUTPUT_FIELD_HISTORY_RECORDS
from ..config.llm import LLMRoleConfig
from ..reporting.run_log import extract_actions, serialize_model_messages
from .base import FinalCheckReviewer, FinalCheckReviewInput, FinalReviewIssue, FinalReviewResult


class OutputFieldReview(BaseModel):
    passed: bool = Field(description="Whether the proposed final table output fields should be accepted.")
    issues: list[str] = Field(
        default_factory=list,
        description="Specific output-field issues found by the reviewer.",
    )
    retry_message: str = Field(
        default="",
        description="Short correction instruction for the main agent when passed is false.",
    )


class OutputFieldReviewStep(BaseModel):
    step: str
    finding: str
    decision: str


class OutputFieldReviewDeps(BaseModel):
    steps: list[OutputFieldReviewStep] = Field(default_factory=list)


OUTPUT_FIELD_REVIEW_PROMPT = """
You are a conservative output-field reviewer for a data-analysis agent. Your job is to catch clear final CSV column
mistakes before the output is accepted.

Critical count-grain policy:
- This reviewer must not reject a result-row/source-record count solely because the question asks for a number of
  companies, people, managers, funds, entities, 公司, 企业, 公司数量, 人数, or similar domain nouns. Those words name the
  counted domain, not deduplication.
- When the final answer uses COUNT(*)/record grain for a configured filter and the question or active output label does
  not explicitly say unique, distinct, deduplicated, independent, 去重, 独立, or one-row-per-entity, pass the
  count-grain representation. Do not write a rejection whose reason is that "公司数量" or "company count" means distinct
  companies.
- You may reject an unsupported DISTINCT/unique count when the same-scope record/result-row count is available and no
  explicit unique/deduplicated wording owns the requested metric.

Tool protocol:
- Keep the review compact; do not write long private analysis. Put the reasoning needed for the decision into
  `review_step` calls instead of free-form analysis.
- Start with `review_step("classify_request", ...)`; do not write an extended prose analysis before the first tool call.
- Use these checkpoints by default: `classify_request`, `column_audit`, and `provenance_audit`.
- For count questions where the review input mentions both result-row/record count and distinct-entity count, include a
  `count_grain_audit` checkpoint before `column_audit`.
- Use optional `final_decision` only for a rejection or difficult pass; after it, immediately call `complete_review`.
- Never call `review_step` more than 4 times or repeat a step. Keep each finding/decision evidence-backed and under
  about 500 characters.
- End with `complete_review(passed, issues, retry_message)`. Passing means `passed=true`, empty `issues`, and empty
  `retry_message`. Rejection means at most 3 issues and `retry_message` under 900 characters.

Scope:
Review only final output fields: column set, field representation at a high level, and claimed provenance. Do not
recompute the answer, verify row selection, judge filters/joins/orderings/formulas, or resolve ambiguous gold labels.
Use `[expected_output_goal]` as a task-start estimate of requested output concepts and column count. It is not gold
truth and can be wrong, but it is a strong hint for detecting unrequested helper/context columns. Prefer the question
and task-local evidence when they clearly contradict the estimate.
If the final table contains only the requested source field or metric column, pass the output-field review even when you
suspect the row population, country/province scope, filter, or aggregation grain might be wrong. Those are calculation
or source-scope issues, not output-field issues. Do not request an empty CSV, a different row population, a derived
aggregate, or a source-scope rewrite from this reviewer.
If a video/configured-result answer has the requested final column(s) only, do not reject because a cohort threshold,
filter value, or row-scope rule is missing or disputed. That is row selection/provenance risk outside this review unless
the final columns themselves are wrong or include unrequested selector/context fields.
Reject when the proposed final columns are broader than the answer requested by the question. You may use the question,
task knowledge, proposed columns, sample rows, calculation summary, `column_justifications`, alternatives, or schema
profile to decide whether a column is a requested answer field or only context.
If `[evidence_profile]` explicitly lists document coverage gaps for a document source cited by the proposed final output,
and the calculation summary says the final rows came from a smaller document join without resolving or rejecting the
missing keys, treat that as a claimed-provenance completeness issue. You may reject only to request a compact coverage
audit; do not prescribe the final rows yourself.
For count-only answers, choosing result-row count versus distinct-entity count is a final output representation and
provenance issue when the review input itself cites both grains; review that grain choice instead of passing it as
ordinary calculation correctness.

What to check:
1. What does the question ask to return?
2. Are all proposed columns requested answer fields or necessary representations of requested answer fields?
3. Are any requested answer fields missing?
4. Are helper/debug/context columns included even though the question does not ask for them?
5. Does each column justification explain why that column is an answer column and name a source or derivation?
6. Is there a clear representation problem, such as merging separate requested fields into one column or splitting one
   requested field into unnecessary columns?
7. Pass only if every proposed column is necessary and sufficient for the requested answer. Usefulness, readability,
   report style, or easier human interpretation is not enough.
8. Inspect `[row_value_profile]` before passing a one-column entity/name list. For which/who/list-the-entities answers,
   duplicate display values are a representation issue unless the question or task-local output explicitly asks for
   repeated records, cases, rows, occurrences, events, or source/export record grain.

Column guidance:
- Reject columns that are clearly only filters, join keys, sort metrics, ranks, debug fields, validation fields, or
  explanatory context.
- Reject entity names, ids, dates, years, source record labels, summary statistics, and selector metrics when they were
  used to find, group, sort, verify, or explain the answer but the question does not ask to return them.
- Reject broader sibling metrics, total/category metrics, and source-scope metrics that are adjacent to the requested
  metric but not named by the question. A useful neighboring field from the same table is still an extra answer column
  unless the question asks for it.
- Reject reconstruction helper identifiers such as record_id, unit_id, archive_id, paragraph_id, row_id, item_id, or
  section-local ids when they are used only to align document fragments and the question asks to list a data field,
  amount, size, metric, or records without asking for those ids.
- Do not reject a column merely because another plausible schema field exists. Require re-check only when the current
  provenance is clearly inconsistent with the question or cited evidence.
- Do not require entity identifiers, names, dates, metrics, or context columns unless the question asks for them or they
  are necessary to represent the requested answer.
- Do not reject a source value solely because the question language, task wording, or task-knowledge examples use a
  different language or display form. Examples in task knowledge are illustrative unless they explicitly define a code
  mapping or canonical output representation. If the review input shows that the queried source field stores English
  labels, romanized labels, spaced labels, abbreviations, or another display form, pass that representation.
- If prior review history raised a representation objection and the current calculation summary, sample rows,
  alternatives, or justifications report a focused source check showing that the source field actually stores the
  proposed representation and no mapping rows were found, pass that representation. Do not repeat the same objection
  unless the review input now contains explicit canonical-output evidence.
- Treat task-knowledge examples as canonical only when they are phrased as required output mappings, code dictionaries,
  normalization rules, or display-format instructions. Bare examples, illustrative values, translated labels, or schema
  descriptions are not enough to reject inspected source values.
- Sample rows shown in this review are excerpts, not a complete table. Do not infer a row-count mismatch from sample rows
  alone; require explicit evidence from the calculation summary, schema profile, or justifications.
- If the question asks for one attribute, metric, name, date, or value, the final CSV should usually have one column.
  Reject extra columns that make the result more readable but are not themselves requested answer fields.
- If the question asks how many, count, number of, or 共有多少 without also asking for the matching records, pass a
  single count column and reject detail columns added only to explain the count.
- For configured scheme/filter count questions, treat result-row count and distinct-entity count as competing output
  representations when the review input itself mentions both grains. If the question does not explicitly ask for
  unique, distinct, deduplicated, independent, 独立, or one-row-per-entity entities, and task-local evidence cited in
  the calculation summary or alternatives exposes a record/result-row count for the same active filters, reject a final
  distinct-entity count as an unsupported output representation. Words such as people, managers, persons, 人, or
  基金经理 do not count as explicit unique/distinct wording. The same applies to company-domain wording such as company,
  companies, 公司, 企业, or 公司数量; those words name the counted domain, not a deduplication instruction. Ask the main
  agent to recompute from the result-row or source-record grain while preserving the same filters and one-column count
  shape.
- A broad overview/background metric named unique/independent does not by itself select the final configured count
  grain. Treat it as active grain evidence only when it is attached to the selected filter, final result/export, report
  field, or filtered chart that owns the requested count.
- Do not reject a result-row/source-record count merely because the question says people, managers, persons, companies,
  company count, 人, 人数, 经理, 基金经理, 公司, 企业, or 公司数量. Those words name the entity type, not the
  aggregation grain. If the review input mentions both
  `COUNT(*)`/row_count and `COUNT(DISTINCT ...)`/distinct_count for the same configured filters, and the final answer
  uses row_count, pass the count-grain representation unless the question or visible output label explicitly says
  unique, distinct, deduplicated, independent, 独立, 去重, or one row per entity.
- For wording like "for/of these records/entities/funds/companies, show their X", treat the records/entities as row
  scope and X as the answer field. Reject entity names, ids, codes, or dates unless the question also asks which/who/by,
  asks to display that dimension, or uses that dimension as the selected answer.
- If the question names an entity class together with an attribute or metric in a short listing request, such as
  "funds and their return", "companies and amount", "基金和增速", or "经理及其学历", treat the entity display/name/code
  column and the attribute/metric column as jointly requested answer fields. Do not reject the entity column as a helper
  column in that paired-output shape.
- If the question asks for a list of matching records or entities without naming attributes, a natural identifier/name is
  usually sufficient. Do not require extra descriptive attributes.
- If the question asks which/who/which names/list matching entities qualify, match, pass, are included, or are selected,
  and `[row_value_profile]` shows `duplicate_value_count` greater than 0, reject the duplicate one-column representation
  unless the question or active task-local output explicitly asks for repeated records, cases, rows, occurrences,
  events, or source/export record grain. Ask the main agent to preserve the accepted filters and output one row per
  distinct display value in first source order. A generic claim that duplicates are source-backed is not enough for a
  one-column entity-list answer.
- If the question asks for a specific attribute or metric, reject selector/filter columns unless they are also requested.
- For ranked/top-N entity questions such as "most frequently performed procedures", "top companies", or similar, treat
  rank, count, frequency, score, code/id, and long diagnostic labels as selector/helper fields unless the question asks
  to show those values. If a natural display/name/title field is available, the final output should normally contain
  that requested entity display field only; do not pass extra code, count, or duplicate short/long display columns just
  because they were needed to sort or join.
- For one-entity superlative questions such as "which company/fund/person has the highest/lowest/largest/most X" or
  "哪家公司/哪个基金/谁 ... 最高/最低/最多", treat X as the selector metric, not an answer column, unless the question
  also asks "what/how much", "and the value/amount/ratio", "是多少", "以及/和...比重/金额/数值", or similar wording that
  explicitly requests the selected metric value.
- For time-series or record-list questions, do not treat date/year/entity/id columns as automatically requested. Pass
  them only when the wording asks to display that dimension, group by it, compare by it, or return it as the answer.
- Do not accept `EndDate`, `Year`, date, period, province, entity, or id columns merely because they make a time-series
  or source vector easier to interpret. Justifications such as temporal context, provenance, readability, traceability,
  or preserving source context are not enough unless the question asks to output that dimension.
- Words such as records, data records, data, `数据记录`, `情况`, or `这些年` define source-row scope by themselves; they
  do not request an `EndDate`, period, province, id, or entity column unless the question also asks to display that
  dimension.
- When the question names specific metrics or attributes and asks for their data records, treat "records" as the row
  population for those named fields, not permission to return the entire source table. Reject sibling source columns
  such as dates, areas, categories, ids, or other metrics unless the wording asks to display those fields.
- Wording such as over the years, historical records, history, trend, or these years can define the row scope or source
  order for a requested field. Do not treat that wording alone as a request to add date/year columns when the requested
  answer field itself is one source metric or attribute.
- If the proposed final output for a direct source-field vector includes that requested field plus `EndDate`, `Year`,
  date, period, entity, province, or id columns only to make the series readable, reject the extra columns unless the
  question explicitly asks to display or group by those dimensions.
- Country, national, domain, industry, or table-scope words can describe the source domain. If the review input says no
  aggregate/total row exists and the main agent chose the native source-field vector, do not reject that row grain or
  ask the agent to derive a national/overall aggregate. Limit the correction to unrequested columns or unsupported
  filtering.
- If the main agent chose the native requested field as the only final column and no unrequested context columns remain,
  pass even if the calculation summary says the available rows are lower-grain provincial, regional, entity, or record
  rows. Do not ask for an empty answer just because a higher-level aggregate row is absent.
- Conversely, if the review input says no exact aggregate/total row exists and the proposed final output derives a
  national, overall, yearly-total, or higher-level aggregate from lower-grain rows, reject that derived aggregate unless
  the question explicitly asks for total/sum/aggregate or task-local evidence defines that rollup. The retry should keep
  the native source rows for the requested field, not invent a higher-level table.
- If the question asks to "show", "check", or "find" a data field without requesting aggregation, reject summary-only
  columns such as min, max, average, first/last date, or record count.
- If the question asks for an "amount", "size", "records", or "data" field without words like maximum, minimum, latest,
  average, count, total, distribution, or summary, reject statistical-profile columns that replace the source field
  values.
- If the question asks for multiple scalar aggregate values or metrics over one population, reject a generic
  `metric,value` long table unless the question or task-local output format asks for metric names as rows. Ask the main
  agent to keep the same accepted calculations but write one wide row with one column per requested aggregate concept.
- If a time-series or record-list question asks for a source field but does not ask for latest/current/most recent,
  reject a single-row latest/current answer as a field representation problem.
- If the question or calculation summary frames the scope as a period, batch, reporting window, configured cycle, or
  source-field vector, and the review input also mentions multiple in-scope source rows or unresolved preview/example
  dates, reject a single representative/latest/year-end row unless the question asks for that selection or the
  calculation summary says the selected row is the complete exported result.
- If the review input says the final output keeps only non-null, available, populated, or "has data" rows for the
  requested source field, reject unless the question asks for that selection. This is an output-field representation
  issue because blank requested values are part of the field vector.
- If the review input mentions both total source rows and a smaller valid/non-null row count for a direct requested
  field, and the final row count matches the smaller valid/non-null count, reject unless the question requested valid,
  available, non-null, populated, or filtered values.

Provenance guidance:
- `column_justifications` should justify each final column as an answer field, not merely as an internal analysis field.
- For direct source values, a table/field, file/section, or document source is enough when it is plausible from the review
  input.
- For direct source labels, the source field's stored representation is valid unless the review input proves a required
  canonical mapping. Do not ask the main agent to translate or relabel source values for readability.
- For direct source date/time or numeric values, reject only a clear representation mismatch visible in the review input,
  such as dropping source timestamp components or coercing stored decimal values to integers without a requested
  conversion.
- For numeric values copied from formatted document/source text, reject a clear display-format mismatch visible in the
  proposed rows, such as keeping thousands separators in numeric answer cells when the question did not ask for
  display-form text.
- For derived values, the justification should name the source values and operation at a high level.
- For percent, rate, ratio, share, and growth fields, reject a clear source-scale mismatch visible in the review input,
  such as converting a stored 0-1 fraction into a 0-100 display percent when no conversion is requested. If scale
  correctness is not visible from the review input, pass because calculation correctness is out of scope.
- For numeric percent/rate/ratio/share/proportion answer fields, keeping `%` display strings in the final CSV is a
  field-representation risk unless the question explicitly asks for display text. If the review input shows proposed
  `%` cells, source/evidence percent samples, or a field-vector `format_profile` with `percent_display_count`, require a
  compact scale audit in the finalization evidence or alternatives. When the requested/source field is supported as a
  ratio/share/proportion/fraction, the final numeric cells should use fractional scale; when it is supported as a
  percent-point field, final cells should be numeric percent points without `%`.
- When expected-output unit metadata, source evidence, calculation summary, or proposed rows make a unit conversion
  factor visible, reject an arithmetic unit-conversion mismatch. For common Chinese amount units, check through yuan:
  `1 亿元 = 100,000,000 元` and `1 百万元 = 1,000,000 元`, so `1 亿元 = 100 百万元`; a final value multiplied by 10,000
  instead of 100 is a clear representation mismatch.
- If expected-output unit metadata is present and finalization copies numeric values from a document/profile field
  vector while source cells or evidence may carry units, reject when the review input lacks a unit audit stating source
  unit, expected unit, conversion factor or preserve decision, and a source-to-final sample check.
- If the calculation summary says units were normalized only to compare maximum/minimum candidates, reject a final
  numeric answer that is described as the normalized comparison value when the question did not ask for normalized-unit
  output. Ask the main agent to keep the chosen row but write the selected row's raw requested source value.
- For temporal metric fields, reject only a clear representation mismatch visible in the review input, such as a daily
  question whose calculation summary says the final column uses weekly, monthly, quarterly, annual, or ten-year values.
  Otherwise pass because row/value correctness is out of scope.
- If evidence_profile or the main agent's audit lists unmatched document record keys for the same cited source and
  missing keys could change a one-column matching-entity list, reject when the main agent's alternatives/summary do not
  mention a coverage audit, alternate-source completion, or a source-backed reason for excluding those missing keys.
- Use `alternative_decisions` only to understand important choices already raised by the main agent. Do not demand a long
  alternatives list for every ordinary column.

Conservatism:
- If the problem is calculation correctness rather than output fields, pass.
- Do not turn an output-column rejection into a row-scope or aggregation instruction. When a direct source-field vector
  has extra context columns, ask the agent to keep the same native source rows and requested field values while dropping
  the extra columns.
- If the review input does not provide enough evidence to prove a column is wrong, pass.
- When rejecting, keep the requested correction within output fields, representation, provenance, or warning resolution.
  Do not ask the main agent to redo unchallenged row selection, filters, joins, metrics, or calculations.

Reject message:
When rejecting, write `retry_message` as concise Markdown for the main agent, not JSON or a prose paragraph. Use this
format:

### Review failed: output fields

Issues
- Clear issue that requires a re-check.

Evidence
- Concrete evidence visible in this review input.

Required action
- Tell the main agent what to verify or change before calling `complete_task` again.
- State that unchallenged row selection, filters, joins, metrics, and calculations should be preserved unless new
  task-local evidence contradicts them.

`issues` should contain short log-friendly summaries. Put agent-facing detail in `retry_message`. Limit each section to
3 bullets or fewer.
""".strip()


class OutputFieldLLMReviewer(FinalCheckReviewer):
    name = "output_field_llm"
    fail_open_on_error = True

    def __init__(self, model_config: LLMRoleConfig) -> None:
        self._agent = build_output_field_reviewer(
            model_config,
        )

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        deps = OutputFieldReviewDeps()
        prompt = compose_output_field_review_prompt(review_input)
        result = await self._agent.run(prompt, deps=deps)
        output = result.output
        metadata = {
            "prompt": prompt,
            "output": output.model_dump(mode="json"),
            "review_steps": [step.model_dump(mode="json") for step in deps.steps],
            "usage": dataclasses.asdict(result.usage()),
            "run_id": result.run_id,
            "messages": serialize_model_messages(result.all_messages()),
            "actions": extract_actions(result.all_messages()),
        }
        if output.passed:
            return FinalReviewResult(issues=[], metadata=metadata)
        message = output.retry_message.strip() or "Revise the final columns to include only requested answer fields."
        if output.issues:
            message = f"{message} Issues: {'; '.join(output.issues)}"
        return FinalReviewResult(issues=[FinalReviewIssue(code=self.name, message=message)], metadata=metadata)


def render_output_field_review_history(
    review_log_dir: Path,
    *,
    max_records: int = MAX_OUTPUT_FIELD_HISTORY_RECORDS,
) -> str:
    if not review_log_dir.is_dir():
        return "(none)"

    records: list[str] = []
    for path in sorted(review_log_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or payload.get("reviewer") != OutputFieldLLMReviewer.name:
                continue
            if payload.get("status") == "error":
                continue
            records.append(_format_history_record(payload))

    if not records:
        return "(none)"
    recent_records = records[-max_records:]
    return "\n\n".join(f"{index}. {record}" for index, record in enumerate(recent_records, start=1))


def build_output_field_reviewer(
    model_config: LLMRoleConfig,
) -> Agent[OutputFieldReviewDeps, OutputFieldReview]:
    def complete_review(passed: bool, issues: list[str] | None = None, retry_message: str = "") -> OutputFieldReview:
        """Finish the output-field review with the pass/fail decision.

        Use passed=true only when the proposed final columns are necessary, sufficient, and have valid provenance.
        When rejecting, include at most 3 short issues and a concise Markdown retry_message for the main agent.
        """
        return OutputFieldReview(
            passed=passed,
            issues=list(issues or []),
            retry_message=retry_message,
        )

    agent = cast(
        Agent[OutputFieldReviewDeps, OutputFieldReview],
        Agent(
            model_config.build_model(),
            output_type=ToolOutput(complete_review, name="complete_review"),
            deps_type=OutputFieldReviewDeps,
            system_prompt=OUTPUT_FIELD_REVIEW_PROMPT,
            retries=1,
            history_processors=[compact_review_step_return_history],
        ),
    )

    @agent.tool
    def review_step(
        ctx: RunContext[OutputFieldReviewDeps], step: str, finding: str, decision: str
    ) -> dict[str, object]:
        """Record one compact output-field review checkpoint.

        Prefer these step names: classify_request, column_audit, provenance_audit, final_decision. Store only the
        conclusion and decisive evidence, not long private reasoning.
        """
        normalized_step = step.strip().lower().replace("-", "_").replace(" ", "_")
        record = OutputFieldReviewStep(
            step=normalized_step,
            finding=finding,
            decision=decision,
        )
        ctx.deps.steps.append(record)
        return {
            "status": "recorded",
            "recorded_steps": len(ctx.deps.steps),
            "latest_step": record.model_dump(mode="json"),
            "next_action": _review_step_next_action(record.step),
        }

    return agent


def compact_review_step_return_history(messages: list[ModelMessage]) -> list[ModelMessage]:
    review_step_returns: list[tuple[int, int]] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part_index, part in enumerate(message.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == "review_step":
                review_step_returns.append((message_index, part_index))

    if len(review_step_returns) <= 1:
        return messages

    latest_message_index, latest_part_index = review_step_returns[-1]
    compacted: list[ModelMessage] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, ModelRequest):
            compacted.append(message)
            continue
        parts: list[ModelRequestPart] = []
        for part_index, part in enumerate(message.parts):
            should_keep_full = message_index == latest_message_index and part_index == latest_part_index
            if isinstance(part, ToolReturnPart) and part.tool_name == "review_step" and not should_keep_full:
                part = ToolReturnPart(
                    tool_name=part.tool_name,
                    content="step 完了",
                    tool_call_id=part.tool_call_id,
                    timestamp=part.timestamp,
                )
            parts.append(part)
        compacted.append(ModelRequest(parts=parts, instructions=message.instructions, kind=message.kind))
    return compacted


def _review_step_next_action(step: str) -> str:
    if step == "final_decision":
        return "Call complete_review next. Do not call review_step again."
    return "Call another review_step only if a remaining checkpoint is needed; otherwise call complete_review."


def compose_output_field_review_prompt(review_input: FinalCheckReviewInput, *, max_sample_rows: int = 2) -> str:
    sample_rows = [[_review_cell(cell) for cell in row] for row in review_input.rows[:max_sample_rows]]
    proposed_columns = "\n".join(
        f"{index + 1}. {_review_cell(column)}" for index, column in enumerate(review_input.columns)
    )
    justifications = "\n".join(
        f"{index + 1}. {justification}" for index, justification in enumerate(review_input.column_justifications)
    )
    if not justifications:
        justifications = "(none)"
    alternatives = "\n".join(
        f"{index + 1}. {decision}" for index, decision in enumerate(review_input.alternative_decisions)
    )
    if not alternatives:
        alternatives = "(none)"

    template = """
    [final_check_review_input]

    [proposed_final_columns]
    {proposed_columns}

    [proposed_final_rows]
    row_count: {row_count}
    {sample_rows}

    [row_value_profile]
    {row_value_profile}

    [calculation_summary]
    {calculation_summary}

    [column_justifications]
    {justifications}

    [alternative_decisions]
    {alternatives}

    [prior_output_field_reviews]
    {prior_review_history}

    [expected_output_goal]
    {expected_output_goal}

    [question]
    {question}

    [current_date]
    {current_date}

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
            proposed_columns=proposed_columns,
            row_count=len(review_input.rows),
            sample_rows=_format_sample_rows(sample_rows),
            row_value_profile=_row_value_profile(review_input),
            calculation_summary=review_input.calculation_summary.strip() or "(empty)",
            justifications=justifications,
            alternatives=alternatives,
            prior_review_history=review_input.prior_review_history or "(none)",
            expected_output_goal=_compact_review_context(review_input.expected_output_goal, limit=1_400),
            question=review_input.question.strip(),
            current_date=review_input.current_date or "(not provided)",
            knowledge=_compact_review_context(review_input.knowledge, limit=2_200),
            schema_profile=_compact_review_context(review_input.schema_profile, limit=1_800),
            evidence_profile=_compact_review_context(review_input.evidence_profile, limit=1_800),
        )
    )


def _row_value_profile(review_input: FinalCheckReviewInput) -> str:
    if len(review_input.columns) != 1:
        return "not_applicable: multi-column output"
    values = [_review_cell(row[0]) for row in review_input.rows if row and _review_cell(row[0])]
    if not values:
        return "one_column_nonblank_values: 0"
    counts = Counter(values)
    duplicates = [(value, count) for value, count in counts.items() if count > 1]
    duplicate_preview = "; ".join(f"{_compact_text(value, limit=80)} x{count}" for value, count in duplicates[:8])
    return "\n".join(
        [
            f"one_column_nonblank_values: {len(values)}",
            f"one_column_distinct_values: {len(counts)}",
            f"duplicate_value_count: {len(duplicates)}",
            f"duplicate_value_examples: {duplicate_preview or '(none)'}",
        ]
    )


def _format_history_record(payload: dict[str, object]) -> str:
    columns = _compact_text(", ".join(_string_list(payload.get("columns"))), limit=MAX_OUTPUT_FIELD_HISTORY_FIELD_CHARS)
    retry_message = _compact_optional(payload.get("retry_message"), limit=MAX_OUTPUT_FIELD_HISTORY_FIELD_CHARS)
    issues = _compact_optional(_format_issues(payload.get("issues")), limit=MAX_OUTPUT_FIELD_HISTORY_FIELD_CHARS)
    parts = [
        f"final_execution_id: {_compact_text(str(payload.get('final_execution_id') or '(unknown)'), limit=120)}",
        f"status: {_compact_text(str(payload.get('status') or '(unknown)'), limit=80)}",
        f"passed: {bool(payload.get('passed'))}",
        f"columns: [{columns}]",
        f"row_count: {payload.get('row_count') if payload.get('row_count') is not None else '(unknown)'}",
    ]
    if issues:
        parts.append(f"issues: {issues}")
    if retry_message:
        parts.append(f"retry_message: {retry_message}")
    return "\n".join(parts)


def _format_issues(value: object) -> str:
    if not isinstance(value, list):
        return ""
    messages: list[str] = []
    for item in value:
        message = cast(dict[str, object], item).get("message") if isinstance(item, dict) else item
        if isinstance(message, str) and message.strip():
            messages.append(" ".join(message.split()))
    return " | ".join(messages)


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _compact_optional(value: object, *, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    return _compact_text(value, limit=limit)


def _compact_review_context(value: str | None, *, limit: int) -> str:
    if not value or not value.strip():
        return "(none)"
    text = value.strip()
    if len(text) <= limit:
        return text
    head = text[: limit // 2].rstrip()
    tail = text[-(limit // 2) :].lstrip()
    return f"{head}\n\n... [middle truncated for output-field review] ...\n\n{tail}"


def _compact_text(text: str, *, limit: int) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return f"{one_line[:limit]}..."


def _format_sample_rows(rows: list[list[str]]) -> str:
    if not rows:
        return "sample_rows: (none)"
    lines = ["sample_rows:"]
    for index, row in enumerate(rows, start=1):
        cells = ", ".join(repr(_review_cell(cell)) for cell in row)
        lines.append(f"{index}. [{cells}]")
    return "\n".join(lines)


def _review_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()
