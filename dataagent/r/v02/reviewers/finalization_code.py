from __future__ import annotations

import dataclasses
import json
import textwrap
from typing import Any, cast

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ToolOutput

from ..config.llm import LLMRoleConfig
from ..reporting.run_log import extract_actions, serialize_model_messages
from .base import FinalCheckReviewer, FinalCheckReviewInput, FinalReviewIssue, FinalReviewResult


class FinalizationCodeReview(BaseModel):
    passed: bool = Field(description="Whether the complete_task finalization code has a clear dataflow problem.")
    issues: list[str] = Field(default_factory=list, description="Specific finalization-code issues.")
    retry_message: str = Field(
        default="",
        description="Short correction instruction for the main agent when passed is false.",
    )


FINALIZATION_CODE_REVIEW_PROMPT = """
You are a conservative finalization-code reviewer for a data-analysis agent. Your job is narrow: inspect the
deterministic Python code used in complete_task and catch clear cases where the final CSV value dataflow contradicts
the question, the claimed provenance, or the agent's own execution evidence.

Critical rules:
- Do not use outside knowledge.
- Do not recompute the answer.
- Do not judge broad output shape, extra/missing columns, row population, or ambiguous source semantics. Other reviewers
  own those checks.
- Treat `[prior/current reviewer decisions]` as the accepted output-field and representation context for this final
  candidate. Do not overrule a passed output-field/list/count-grain decision merely because earlier analysis executions
  produced a different row count or a non-final intermediate artifact.
- Review only finalization mechanics: which source/artifact values the code reads, which parsed/helper values it uses
  for comparisons, and which values it writes to the final CSV.
- Pass when the issue is ambiguous, would require fresh source discovery, or depends on an interpretation not visible
  in this review input.
- Reject only when the review input itself shows a concrete dataflow contradiction.

What to catch:
1. The question, expected goal, calculation summary, or column justification says the final answer preserves a direct
   source value, but the complete_task code writes a parsed, normalized, rounded, scaled, date-truncated, or comparison
   helper value without explicit task-local support for that transformation.
2. For scalar aggregates, max/min, latest/first, or ranked-row answers, the code identifies or prints a selected source
   row/value but writes a different sibling field, normalized comparison value, rank/count helper, or manually rounded
   value as the final answer.
3. Recent execution evidence or final stdout shows an accepted raw/source/artifact value for the final cell, but the
   finalization code writes a visibly different value and no requested conversion or source-backed reason is provided.
4. The code claims raw/source preservation but its only cited raw value comes from the final DataFrame/final CSV after
   transformation, not from the source table, accepted artifact, or selected-row source cell.
5. The code reads the same final_csv_path that complete_task is about to write, or otherwise appears to reuse a stale
   final CSV as its input instead of recomputing from source data or a separate accepted candidate artifact.

What not to catch:
- Do not reject deduplication, duplicate preservation, row-count changes, or field-vector population choices as code
  issues when the final intent, calculation summary, alternatives, or prior reviewer context say that representation is
  the current candidate. Those are semantic representation decisions owned by output-field and answer-consistency
  review. Reject only if the code fails to implement the stated representation or uses the wrong source/artifact to do
  so.
- Do not reject merely because the code uses parsed numeric/date helper columns for filtering, sorting, comparison, or
  aggregation, as long as the final written value is the requested raw/source value or an explicitly requested derived
  value.
- Do not reject a unit/scale conversion when expected-output metadata, calculation summary, or task-local evidence
  explicitly supports the conversion and the code writes the converted value.
- Do not require a special audit marker or JSON log. A concise stdout check is helpful but not mandatory.
- Do not reject hard-coded scalar final values by itself when the review input does not show a conflicting source value;
  ask for source-backed recomputation only when the hard-coded value visibly contradicts cited execution evidence or
  claimed provenance.

Tool protocol:
- Call only `complete_review(passed, issues, retry_message)`. Do not call any other tool.
- Passing means `passed=true`, empty `issues`, and empty `retry_message`.
- Rejection means at most 3 issues and a retry message under 800 characters.

Reject message:
Write `retry_message` as concise Markdown:

### Review failed: finalization code

Issues
- Clear code/dataflow issue that requires a re-check.

Evidence
- Concrete code or execution evidence visible in this review input.

Required action
- Tell the main agent exactly what source/artifact/raw value to carry into the final CSV before calling complete_task
  again.
- Preserve unchallenged row selection, filters, joins, columns, and calculations unless the code issue proves they are
  wrong.
""".strip()


class FinalizationCodeLLMReviewer(FinalCheckReviewer):
    name = "finalization_code_llm"
    fail_open_on_error = True

    def __init__(self, model_config: LLMRoleConfig) -> None:
        self._agent = build_finalization_code_reviewer(model_config)

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        prompt = compose_finalization_code_review_prompt(review_input)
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
        message = output.retry_message.strip() or "Re-check complete_task finalization code for source-value dataflow."
        if output.issues:
            message = f"{message} Issues: {'; '.join(output.issues)}"
        return FinalReviewResult(issues=[FinalReviewIssue(code=self.name, message=message)], metadata=metadata)


def build_finalization_code_reviewer(model_config: LLMRoleConfig) -> Agent[None, FinalizationCodeReview]:
    def complete_review(
        passed: bool, issues: list[str] | None = None, retry_message: str = ""
    ) -> FinalizationCodeReview:
        """Finish the finalization-code review with the pass/fail decision."""
        return FinalizationCodeReview(
            passed=passed,
            issues=list(issues or []),
            retry_message=retry_message,
        )

    return cast(
        Agent[None, FinalizationCodeReview],
        Agent(
            model_config.build_model(),
            output_type=ToolOutput(complete_review, name="complete_review"),
            system_prompt=FINALIZATION_CODE_REVIEW_PROMPT,
            retries=1,
        ),
    )


def compose_finalization_code_review_prompt(review_input: FinalCheckReviewInput, *, max_sample_rows: int = 5) -> str:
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
    [finalization_code_review_input]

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

    [prior/current reviewer decisions]
    {prior_review_history}

    [expected_output_goal]
    {expected_output_goal}

    [finalization_execution]
    {finalization_execution}

    [evidence_use_summary]
    {evidence_use_summary}

    [task_knowledge]
    {knowledge}

    [schema_profile]
    {schema_profile}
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
            finalization_execution=_format_finalization_execution(review_input.final_execution_evidence),
            evidence_use_summary=_compact_review_context(review_input.evidence_use_summary, limit=2_200),
            knowledge=_compact_review_context(review_input.knowledge, limit=1_400),
            schema_profile=_compact_review_context(review_input.schema_profile, limit=1_200),
        )
    )


def _format_finalization_execution(value: str | None) -> str:
    if not value or not value.strip():
        return "(none)"
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return _compact_review_context(value, limit=6_000)
    if not isinstance(payload, dict):
        return _compact_review_context(value, limit=6_000)

    lines: list[str] = []
    final_execution = payload.get("final_execution")
    if isinstance(final_execution, dict):
        lines.extend(_format_execution_record(final_execution, include_code=True))
    else:
        lines.append("[final_execution]")
        lines.append("(none)")

    recent = payload.get("recent_executions")
    recent_records = [record for record in recent if isinstance(record, dict)] if isinstance(recent, list) else []
    if recent_records:
        lines.append("")
        lines.append("[recent_executions]")
        for index, record in enumerate(recent_records, start=1):
            lines.append(f"recent_execution_{index}:")
            lines.extend(f"  {line}" for line in _format_execution_record(record, include_code=False))
    return _compact_review_context("\n".join(lines), limit=7_000)


def _format_execution_record(record: dict[str, Any], *, include_code: bool) -> list[str]:
    lines = ["[final_execution]" if include_code else "[execution]"]
    for key in ("id", "title", "intent", "returncode"):
        value = record.get(key)
        if value is not None and str(value).strip():
            lines.append(f"{key}: {_compact_one_line(str(value), limit=500)}")
    artifacts = record.get("artifacts")
    if artifacts:
        lines.append(f"artifacts: {_compact_one_line(json.dumps(artifacts, ensure_ascii=False), limit=800)}")
    if include_code:
        lines.append("code:")
        lines.append(_compact_block(str(record.get("code") or ""), limit=4_000))
    stdout = str(record.get("stdout") or "").strip()
    if stdout:
        lines.append("stdout:")
        lines.append(_compact_block(stdout, limit=1_600))
    stderr = str(record.get("stderr") or "").strip()
    if stderr:
        lines.append("stderr:")
        lines.append(_compact_block(stderr, limit=1_200))
    return lines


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
    return f"{head}\n\n... [middle truncated for finalization-code review] ...\n\n{tail}"


def _compact_block(text: str, *, limit: int) -> str:
    if not text.strip():
        return "(empty)"
    return _compact_review_context(text, limit=limit)


def _compact_one_line(text: str, *, limit: int) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return f"{one_line[:limit]}..."


def _review_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()
