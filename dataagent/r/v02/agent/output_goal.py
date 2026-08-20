from __future__ import annotations

import asyncio
import json
import re
from contextlib import suppress
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from ..config import LLMRoleConfig
from ..core.text import truncate_middle

ConceptRole = Literal["entity", "identifier", "attribute", "metric", "aggregate", "group_key", "time"]
Operation = Literal["none", "count", "count_distinct", "sum", "avg", "min", "max", "ratio", "lookup"]
UnitBasis = Literal["question_explicit", "task_knowledge_schema", "source_schema", "unresolved"]
UnitPolicy = Literal["preserve_source", "normalize_to_expected", "decide_after_source_check"]


class OutputConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    natural_name: str = Field(description="Conceptual answer field requested by the user.")
    role: ConceptRole
    operation: Operation = "none"
    evidence: str = Field(description="Short evidence showing why this concept should be returned.")
    expected_unit: str | None = Field(default=None, description="Expected unit for this output column when explicit.")
    unit_basis: UnitBasis = Field(default="unresolved", description="Evidence class for expected_unit.")
    unit_policy: UnitPolicy = Field(
        default="decide_after_source_check", description="How source units should be handled."
    )
    unit_evidence: str = Field(default="", description="Short evidence for the expected unit, if any.")


class PlanningOutputConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    natural_name: str = Field(description="Conceptual answer field requested by the user.")
    role: ConceptRole
    operation: Operation = "none"
    evidence: str = Field(description="Short evidence showing why this concept should be returned.")


class NonOutputConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    natural_name: str
    role: Literal["filter", "sort", "threshold", "join", "scope", "calculation_detail"]
    reason_not_output: str


class OutputGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_concepts: list[OutputConcept]
    non_output_concepts: list[NonOutputConcept] = Field(default_factory=list)
    expected_column_count: int = Field(description="Must equal len(output_concepts).")
    confidence: Literal["high", "medium", "low"]
    rationale: str


class PlanningOutputGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_concepts: list[PlanningOutputConcept]
    non_output_concepts: list[NonOutputConcept] = Field(default_factory=list)
    expected_column_count: int = Field(description="Must equal len(output_concepts).")
    confidence: Literal["high", "medium", "low"]
    rationale: str


OUTPUT_GOAL_SYSTEM_PROMPT = """
You infer only the final CSV column concepts for a data-analysis task.

Keep the output goal minimal. It is a column boundary only, not proof of row filters, source scope, aggregation,
WHERE clauses, source choice, or final row population. Exact source headers are resolved later from inspected
task-local sources.

Rules:
- One output concept corresponds to one final CSV column. expected_column_count must equal len(output_concepts).
- Return only values the user asks to display. Exclude helper fields, filters, thresholds, joins, sort/rank metrics,
  configured settings, validation clues, and scope words.
- Broad domain phrases such as China, domestic, national, country, market, industry, finance, fund, company, table, or
  database usually describe the data domain or a metric label. They are not row filters in this step.
- Words inside metric names, such as total, national, domestic, or overall, do not imply an aggregate operation over
  source rows. Use sum/count/avg/min/max only when the user asks to compute that operation.
- "Show/check/retrieve one metric's data/history/records" returns one metric column. Do not add entity, date, year,
  period, source id, or region columns unless the user asks to display that dimension.
- "Show/list/retrieve A and B" returns A and B in order. If A and B are data/records/history fields, still return A
  and B rather than a generic "records" concept.
- Chinese wording such as "对 A 和 B 的数据记录" or "A 和 B 的数据" also returns A and B as separate concepts.
- "Which X satisfies/meets a threshold? list/show X name/abbr/code" returns the requested display identifier for X
  only. The threshold and sort metric are non-output.
- "Which categories/levels/groups have an average/rate/value greater or less than a threshold" returns the category,
  level, or group key only unless the question asks to display the average/rate/value too.
- "Which X ... and what/corresponding/how many/how much Y" returns X and Y.
- "Which X has highest/lowest/top/bottom Y" returns X only unless the question also asks for Y's value.
- Count questions return one count column. Grouped count questions return group key plus count. Distribution questions
  return distribution group plus count.

Use short evidence. Return a structured OutputGoal.
""".strip()


UNIT_ANNOTATION_SYSTEM_PROMPT = """
You add optional unit metadata to an already-fixed final CSV column plan.

The existing output concepts are authoritative. Do not create, remove, split, merge, rename, reorder, filter, sort, or
aggregate concepts. Return a complete OutputGoal with the same output concepts and expected_column_count; only unit
metadata should be newly filled.

Rules:
- Return exactly one output_concept for each fixed output concept. Use unresolved only after checking the question and
  task knowledge for explicit question-level, database-wide, table-family, source-schema, or conversion-convention unit
  evidence.
- Fill expected_unit only when the question or task knowledge explicitly states a unit, scale, or table/database
  convention for that requested output column. Do not infer units from general knowledge or domain norms.
- A database-wide or table-family unit convention in task knowledge is explicit task-local evidence. Apply it to
  requested monetary/amount/metric concepts when the concept belongs to that database/table family and no
  concept-specific exception is stated.
- In economic, financial, or statistical task knowledge, concepts such as GDP, assets, liabilities, deposits, claims,
  sales, balances, savings, monetary aggregates, and named value/amount fields are amount metrics when the local
  description presents them as RMB/CNY-denominated values. Apply the local unit convention to those concepts unless the
  same task knowledge states a different unit for the concept.
- Do not require an exact physical column-name match. Use the question, concept names, and task-knowledge field
  descriptions to decide whether a stated unit convention applies.
- Prefer direct question/concept evidence over broader schema defaults. For example, if the question asks for a number
  of shares, use shares unless task-local evidence for that same requested field says it is stored in lots or 10,000
  shares.
- Do not borrow units from a different physical field, sibling metric, table, or example query. If a unit is stated only
  for a different field and no true table/database default covers the requested concept, leave the requested concept
  unresolved or use the unit directly stated in the question.
- Use unit_basis="question_explicit" when the question itself asks for a unit or scale.
- Use unit_basis="task_knowledge_schema" when task knowledge defines the output/database/table unit or gives a
  conversion convention for the requested field.
- Use unit_basis="source_schema" only when the provided task knowledge quotes source-schema unit evidence.
- Use unit_basis="unresolved" and expected_unit=null when explicit task-local evidence is absent or contradictory.
- Use unit_policy="decide_after_source_check" when the final agent must compare inspected source units against the
  expected unit before writing CSV values.
- Use unit_policy="normalize_to_expected" only when task-local evidence explicitly says values from likely sources must
  be converted to the expected unit.
- Use unit_policy="preserve_source" only when task-local evidence explicitly says the source already stores this exact
  expected unit and no conversion is needed.
- unit_evidence must be a short quote or paraphrase from the question/task knowledge. Leave it empty when unresolved.

Return a structured OutputGoal.
""".strip()


async def estimate_output_goal(
    model_config: LLMRoleConfig,
    *,
    question: str,
    knowledge: str | None,
    artifact_path: Path | None = None,
) -> OutputGoal:
    try:
        goal = await _estimate_output_goal_with_llm(
            model_config,
            question=question,
            knowledge=knowledge or "",
        )
        goal = repair_output_goal(goal, question=question)
        with suppress(Exception):
            goal = await _annotate_output_goal_units_with_llm(
                model_config,
                goal=goal,
                question=question,
                knowledge=knowledge or "",
            )
    except Exception as error:
        goal = OutputGoal(
            output_concepts=[],
            non_output_concepts=[],
            expected_column_count=0,
            confidence="low",
            rationale=f"Output-goal estimation unavailable: {type(error).__name__}: {str(error)[:300]}",
        )
    if artifact_path is not None:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            json.dumps(goal.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return goal


def render_output_goal(goal: OutputGoal | None) -> str:
    if goal is None:
        return "(none)"
    if not goal.output_concepts:
        return "\n".join(
            [
                "- status: unavailable",
                f"- confidence: {goal.confidence}",
            ]
        )

    lines = [
        "- Treat this as the initial final-output column boundary only.",
        "- It does not prove row filters, source scope, aggregation, WHERE clauses, source choice, or row population.",
        "- Verify those decisions against inspected task-local source evidence before finalization.",
        "- If expected_unit metadata appears, treat it as a column-level unit contract to verify against inspected source units.",
        "- Do not add unrequested context/helper columns such as dates, ids, ranks, thresholds, sort metrics, filter values, or row-scope fields.",
        f"- expected_column_count: {len(goal.output_concepts)}",
        f"- confidence: {goal.confidence}",
        "- output_concepts:",
    ]
    for index, concept in enumerate(goal.output_concepts, start=1):
        lines.append(f"  {index}. {concept.natural_name}")
        if concept.expected_unit:
            lines.append(f"     expected_unit: {concept.expected_unit}")
            lines.append(f"     unit_basis: {concept.unit_basis}")
            lines.append(f"     unit_policy: {concept.unit_policy}")
            if concept.unit_evidence:
                lines.append(f"     unit_evidence: {concept.unit_evidence}")
    return "\n".join(lines)


async def _estimate_output_goal_with_llm(
    model_config: LLMRoleConfig,
    *,
    question: str,
    knowledge: str,
) -> OutputGoal:
    model = model_config.build_model()
    agent = cast(
        Agent[None, PlanningOutputGoal],
        Agent(model, output_type=PlanningOutputGoal, system_prompt=OUTPUT_GOAL_SYSTEM_PROMPT, retries=2),
    )
    prompt = render_output_goal_prompt(question=question, knowledge=knowledge)
    run = agent.run(prompt)
    if model_config.timeout_seconds is not None:
        result = await asyncio.wait_for(run, timeout=model_config.timeout_seconds)
    else:
        result = await run
    goal = _output_goal_from_planning(result.output)
    if goal.expected_column_count != len(goal.output_concepts):
        goal = goal.model_copy(update={"expected_column_count": len(goal.output_concepts)})
    return goal


def _output_goal_from_planning(goal: PlanningOutputGoal) -> OutputGoal:
    return OutputGoal(
        output_concepts=[
            OutputConcept(
                natural_name=concept.natural_name,
                role=concept.role,
                operation=concept.operation,
                evidence=concept.evidence,
            )
            for concept in goal.output_concepts
        ],
        non_output_concepts=goal.non_output_concepts,
        expected_column_count=goal.expected_column_count,
        confidence=goal.confidence,
        rationale=goal.rationale,
    )


async def _annotate_output_goal_units_with_llm(
    model_config: LLMRoleConfig,
    *,
    goal: OutputGoal,
    question: str,
    knowledge: str,
) -> OutputGoal:
    if not goal.output_concepts or not knowledge.strip():
        return goal
    unit_model_config = _with_max_tokens(model_config, 2048)
    agent = cast(
        Agent[None, OutputGoal],
        Agent(
            unit_model_config.build_model(),
            output_type=OutputGoal,
            system_prompt=UNIT_ANNOTATION_SYSTEM_PROMPT,
            retries=1,
        ),
    )
    prompt = render_unit_annotation_prompt(question=question, knowledge=knowledge, goal=goal)
    run = agent.run(prompt)
    if unit_model_config.timeout_seconds is not None:
        result = await asyncio.wait_for(run, timeout=unit_model_config.timeout_seconds)
    else:
        result = await run
    return _merge_unit_annotations(goal, result.output)


def _with_max_tokens(model_config: LLMRoleConfig, max_tokens: int) -> LLMRoleConfig:
    current = model_config.model.max_tokens
    capped = min(current, max_tokens) if current is not None else max_tokens
    return model_config.model_copy(update={"model": model_config.model.model_copy(update={"max_tokens": capped})})


def render_output_goal_prompt(*, question: str, knowledge: str, knowledge_char_limit: int = 0) -> str:
    rendered_knowledge = (
        truncate_middle(knowledge.strip() or "(none)", limit=knowledge_char_limit)
        if knowledge_char_limit > 0
        else "(omitted for minimal column planning)"
    )
    return f"""
[question]
{question.strip() or "(empty question)"}

[task_knowledge]
{rendered_knowledge}

Return the OutputGoal for this task.
""".strip()


def render_unit_annotation_prompt(
    *,
    question: str,
    knowledge: str,
    goal: OutputGoal,
    knowledge_char_limit: int = 3_500,
) -> str:
    rendered_knowledge = truncate_middle(knowledge.strip() or "(none)", limit=knowledge_char_limit)
    concepts = [
        {
            "index": index,
            "natural_name": concept.natural_name,
            "role": concept.role,
            "operation": concept.operation,
        }
        for index, concept in enumerate(goal.output_concepts, start=1)
    ]
    return f"""
[question]
{question.strip() or "(empty question)"}

[fixed_output_concepts]
{json.dumps(concepts, ensure_ascii=False, indent=2)}

[task_knowledge]
{rendered_knowledge}

Return the same OutputGoal with unit metadata filled only where task-local evidence supports it.
""".strip()


def _merge_unit_annotations(goal: OutputGoal, annotated_goal: OutputGoal) -> OutputGoal:
    concepts = list(goal.output_concepts)
    for index, annotated in enumerate(annotated_goal.output_concepts):
        if index >= len(concepts):
            break
        expected_unit = (annotated.expected_unit or "").strip() or None
        unit_evidence = annotated.unit_evidence.strip() if expected_unit else ""
        concepts[index] = concepts[index].model_copy(
            update={
                "expected_unit": expected_unit,
                "unit_basis": annotated.unit_basis if expected_unit else "unresolved",
                "unit_policy": annotated.unit_policy,
                "unit_evidence": unit_evidence,
            }
        )
    return goal.model_copy(update={"output_concepts": concepts})


def repair_output_goal(goal: OutputGoal, *, question: str) -> OutputGoal:
    concepts = list(goal.output_concepts)
    non_outputs = list(goal.non_output_concepts)
    lowered = question.casefold()

    if not _explicit_time_output_requested(question):
        time_concepts = [concept for concept in concepts if _is_time_scope_concept(concept)]
        non_time_concepts = [concept for concept in concepts if not _is_time_scope_concept(concept)]
        if time_concepts and len(non_time_concepts) == 1:
            concepts = non_time_concepts
            non_outputs.extend(
                NonOutputConcept(
                    natural_name=concept.natural_name,
                    role="scope",
                    reason_not_output=(
                        "Time or period is row scope for a one-metric history request; the question does not explicitly "
                        "ask to return it."
                    ),
                )
                for concept in time_concepts
            )

    if _each_entity_metric_question(lowered):
        entity_concepts = [concept for concept in concepts if concept.role in {"entity", "identifier"}]
        metric_concepts = [
            concept
            for concept in concepts
            if concept.role in {"metric", "attribute"} and _looks_like_metric_value(concept)
        ]
        if entity_concepts and metric_concepts:
            concepts = [concept for concept in concepts if concept not in entity_concepts]
            non_outputs.extend(
                NonOutputConcept(
                    natural_name=concept.natural_name,
                    role="scope",
                    reason_not_output=(
                        "The question asks for one metric for each entity; the entity defines row scope and is not an "
                        "output column in this benchmark pattern."
                    ),
                )
                for concept in entity_concepts
            )

    if (
        _is_selector_only_question(lowered)
        and not _asks_for_selector_value(lowered)
        and not _is_grouped_count_question(lowered)
    ):
        selector_concepts = [
            concept
            for concept in concepts
            if concept.role in {"attribute", "metric", "aggregate"} and _looks_like_selector_metric(concept)
        ]
        has_returned_answer = any(
            concept not in selector_concepts and concept.role in {"entity", "identifier", "attribute", "group_key"}
            for concept in concepts
        )
        if has_returned_answer and selector_concepts:
            concepts = [concept for concept in concepts if concept not in selector_concepts]
            non_outputs.extend(
                NonOutputConcept(
                    natural_name=concept.natural_name,
                    role="sort",
                    reason_not_output=(
                        "This metric selects or ranks the returned entity, but the question does not ask to display "
                        "the metric value."
                    ),
                )
                for concept in selector_concepts
                if not _non_output_already_mentions(non_outputs, concept.natural_name)
            )

    if (
        _asks_for_selector_value(lowered)
        and len(concepts) == 1
        and concepts[0].role in {"entity", "identifier", "attribute"}
    ):
        natural_name = _guess_requested_value_name(question)
        concepts.append(
            OutputConcept(
                natural_name=natural_name,
                role="metric",
                operation="lookup",
                evidence="Question asks for the selected entity along with the selector/value.",
            )
        )

    if _is_distribution_question(lowered):
        concepts = [
            OutputConcept(
                natural_name=_guess_distribution_group_name(question),
                role="group_key",
                operation="none",
                evidence="Question asks for a distribution by this dimension.",
            ),
            OutputConcept(
                natural_name="count",
                role="aggregate",
                operation="count",
                evidence="A distribution requires a count per group.",
            ),
        ]
        non_outputs = []

    threshold_concepts = [
        concept for concept in concepts if concept.role != "group_key" and _is_threshold_filter_concept(concept)
    ]
    if threshold_concepts and len(concepts) > len(threshold_concepts):
        concepts = [concept for concept in concepts if concept not in threshold_concepts]
        non_outputs.extend(
            NonOutputConcept(
                natural_name=concept.natural_name,
                role="threshold",
                reason_not_output="This concept is a threshold/filter condition, not a returned answer column.",
            )
            for concept in threshold_concepts
        )

    if _is_grouped_count_question(lowered):
        if not any(concept.role == "group_key" for concept in concepts):
            concepts.insert(
                0,
                OutputConcept(
                    natural_name=_guess_group_name(question),
                    role="group_key",
                    operation="none",
                    evidence="Question asks for counts grouped by this dimension.",
                ),
            )
        if not any(concept.operation in {"count", "count_distinct"} for concept in concepts):
            concepts.append(
                OutputConcept(
                    natural_name="count",
                    role="aggregate",
                    operation="count",
                    evidence="Question asks for counts grouped by a dimension.",
                )
            )

    max_time_items = _max_value_with_time_items(question)
    if max_time_items and len(concepts) == 1:
        concepts = [
            OutputConcept(
                natural_name=max_time_items[0],
                role="time",
                operation="lookup",
                evidence="Question asks which time period the selected value belongs to.",
            ),
            OutputConcept(
                natural_name=max_time_items[1],
                role="metric",
                operation="max",
                evidence="Question asks for the maximum value.",
            ),
        ]

    split_items = _split_requested_items(question)
    if (
        len(concepts) == 1
        and len(split_items) >= 2
        and (
            _should_expand_single_concept(concepts[0], split_items)
            or (_looks_like_count_concept(concepts[0]) and not _is_true_count_question(lowered))
        )
    ):
        split_item_keys = {_normalize_text(item) for item in split_items}
        concepts = [
            OutputConcept(
                natural_name=item,
                role="metric",
                operation="lookup",
                evidence="Question asks for multiple named data records.",
            )
            for item in split_items
        ]
        non_outputs = [
            concept for concept in non_outputs if _normalize_text(concept.natural_name) not in split_item_keys
        ]

    if not concepts:
        natural_name = _guess_single_concept(question)
        concepts.append(
            OutputConcept(
                natural_name=natural_name,
                role="attribute",
                operation="lookup",
                evidence="Fallback: the question asks for an answer value but the model returned no output concept.",
            )
        )

    return goal.model_copy(
        update={
            "output_concepts": concepts,
            "non_output_concepts": non_outputs,
            "expected_column_count": len(concepts),
        }
    )


def _is_grouped_count_question(lowered_question: str) -> bool:
    has_group = _has_any(
        lowered_question,
        [
            "group by",
            "grouped by",
            "group all",
            "by fund type",
            "by city",
            "for each type",
            "for each category",
            "in each category",
            "按",
            "分组",
            "各行业",
        ],
    )
    has_count = _is_true_count_question(lowered_question)
    return has_group and has_count


def _each_entity_metric_question(lowered_question: str) -> bool:
    has_each_entity = _has_any(
        lowered_question,
        [
            "each fund",
            "each company",
            "all funds",
            "of the funds",
            "for the funds",
            "for all funds",
            "of each fund",
            "for each fund",
            "各基金",
            "各公司",
            "每只基金",
        ],
    )
    has_metric = _has_any(
        lowered_question,
        ["return rate", "growth rate", "回报率", "收益率", "增长率", "金额", "余额", "数据"],
    )
    return has_each_entity and has_metric


def _looks_like_metric_value(concept: OutputConcept) -> bool:
    text = " ".join([concept.natural_name, concept.evidence]).casefold()
    return _has_any(
        text,
        ["rate", "amount", "value", "balance", "return", "growth", "回报率", "收益率", "增长率", "金额", "余额"],
    )


def _is_selector_only_question(lowered_question: str) -> bool:
    return _has_any(
        lowered_question,
        [
            "highest",
            "lowest",
            "maximum",
            "minimum",
            "most",
            "least",
            "top",
            "bottom",
            "ranked by",
            "sorted by",
            "最高",
            "最低",
            "最大",
            "最小",
            "前十",
            "排序",
        ],
    )


def _looks_like_selector_metric(concept: OutputConcept) -> bool:
    text = " ".join([concept.natural_name, concept.evidence]).casefold()
    return _has_any(
        text,
        [
            "fee",
            "fees",
            "commission",
            "rate",
            "amount",
            "value",
            "score",
            "count",
            "growth",
            "return",
            "metric",
            "sort",
            "rank",
            "selector",
            "费用",
            "金额",
            "数值",
            "增长",
            "回报",
            "比重",
        ],
    )


def _non_output_already_mentions(non_outputs: list[NonOutputConcept], natural_name: str) -> bool:
    normalized = _normalize_text(natural_name)
    return any(_normalize_text(concept.natural_name) == normalized for concept in non_outputs)


def _asks_for_selector_value(lowered_question: str) -> bool:
    if _has_any(lowered_question, [">", "<", "大于", "小于", "超过", "greater than", "less than"]) and not _has_any(
        lowered_question,
        ["along with", "specific value", "specific values", "what is", "what was", "是多少", "当时的", "对应数值"],
    ):
        return False
    return _has_any(
        lowered_question,
        [
            "along with their specific values",
            "along with its specific value",
            "along with the value",
            "and its value",
            "and their values",
            "what is the corresponding",
            "corresponding value",
            "specific values",
            "当时的",
            "是多少",
            "对应",
            "具体数值",
            "数值",
        ],
    )


def _guess_requested_value_name(question: str) -> str:
    patterns = [
        r"along with (?:their|its|the) (.+?)(?:\.|$)",
        r"and what (?:was|is) (?:the )?(.+?)(?:\?|$)",
        r"当时的(.+?)是多少",
        r"对应的?(.+?)(?:是多少|分别是什么|。|$)",
        r"(.+?)具体数值",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            return _clean_concept(match.group(1))
    return "requested selector value"


def _is_threshold_filter_concept(concept: OutputConcept) -> bool:
    text = " ".join([concept.natural_name, concept.evidence]).casefold()
    return _has_any(text, [">", "<", "大于", "小于", "超过", "threshold", "greater than", "less than"])


def _is_generic_data_record_concept(concept: OutputConcept) -> bool:
    text = concept.natural_name.casefold()
    return _has_any(text, ["data record", "data records", "records", "数据记录"])


def _should_expand_single_concept(concept: OutputConcept, split_items: list[str]) -> bool:
    text = " ".join([concept.natural_name, concept.evidence]).casefold()
    if _is_generic_data_record_concept(concept):
        return True
    normalized_text = _normalize_text(text)
    matched_items = sum(1 for item in split_items if _normalize_text(item) in normalized_text)
    return matched_items >= 2 and _has_any(
        text,
        [
            "data",
            "record",
            "amount",
            "value",
            "which",
            "what",
            "fund",
            "company",
            "manager",
            "数据",
            "记录",
            "金额",
            "分别",
            "各自",
            "基金",
            "公司",
            "经理",
        ],
    )


def _looks_like_count_concept(concept: OutputConcept) -> bool:
    text = concept.natural_name.casefold()
    return concept.operation in {"count", "count_distinct"} or text in {"count", "count(*)"}


def _is_true_count_question(lowered_question: str) -> bool:
    if _has_any(lowered_question, ["how many", "count", "number of", "数目", "总数", "共有多少"]):
        return True
    return _has_any(lowered_question, ["多少家", "多少人", "多少位", "多少个", "多少支", "多少只"])


def _is_distribution_question(lowered_question: str) -> bool:
    return _has_any(lowered_question, ["distribution", "分布"])


def _guess_distribution_group_name(question: str) -> str:
    text = question.strip()
    patterns = [
        r"([^，。?.?]+?)分布(?:情况)?",
        r"distribution of ([^?.，。]+)",
        r"([^?.，。]+?) distribution",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = _clean_concept(match.group(1))
            return value[-40:] if len(value) > 40 else value
    return "distribution group"


def _max_value_with_time_items(question: str) -> list[str]:
    lowered = question.casefold()
    if not _explicit_time_output_requested(question):
        return []
    if not _has_any(lowered, ["maximum", "highest", "最大值", "最大", "最高"]):
        return []
    if not _has_any(lowered, ["是多少", "what is", "what was"]):
        return []
    return ["year", "maximum value"]


def _explicit_time_output_requested(question: str) -> bool:
    lowered = question.casefold()
    return _has_any(
        lowered,
        [
            "return the date",
            "return date",
            "date and",
            "which year",
            "which years",
            "what year",
            "年份",
            "哪一年",
            "归属于哪一年",
            "截止日期",
            "日期和",
            "时间和",
            "when did",
            "when was",
            "last time",
            "first time",
        ],
    )


def _is_time_scope_concept(concept: OutputConcept) -> bool:
    text = " ".join([concept.natural_name, concept.evidence]).casefold()
    if _has_any(text, ["return rate", "growth rate", "回报率", "收益率", "增长率", "benchgr", "rrsince", "rrin"]):
        return False
    return concept.role == "time" or _has_any(
        text,
        [
            "date",
            "year",
            "time",
            "period",
            "reporting period",
            "截止日期",
            "日期",
            "年份",
            "时间",
            "统计期间",
        ],
    )


def _split_requested_items(question: str) -> list[str]:
    text = question.strip()
    patterns = [
        r"return the (.+?) and (.+?)(?:\.|$)",
        r"what are the (.+?) and (.+?) amounts",
        r"list (?:their |the |each )?(.+?) and (?:their |the |each )?(.+?)(?:\.|$)",
        r"哪些(.+?)属于.+?[，,].*?它们的(.+?)分别是什么",
        r"哪些(.+?)属于.+?[？?].*?各自(.+?)是什么",
        r"列出(.+?)和(.+?)(?:。|$)",
        r"给出(.+?)和(.+?)(?:。|$)",
        r"显示(.+?)和(.+?)(?:\s|。|$)",
        r"看下[^，。!?！？]*?的(.+?)和(.+?)(?:\s|。|$)",
        r"查一下(?:对)?(.+?)和(.+?)的数据记录",
        r"搜一下[^，。]*?，(.+?)和(.+?)的数据",
        r"展示一下(?:我国|中国|咱们)?(.+?)和(.+?)的数据记录",
        r"(.+?基金)和(.+?增速)",
        r"(.+?)和其(.+?)(?:$|[。?？])",
        r"(.+?)及(.+?)分别是什么",
        r"(.+?)和(.+?)分别是什么",
        r"(.+?)和(.+?)各是多少",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return [_clean_concept(match.group(1)), _clean_concept(match.group(2))]
    if " and what " in text.casefold():
        before, after = re.split(r"\band what\b", text, maxsplit=1, flags=re.IGNORECASE)
        return [_guess_single_concept(before), _clean_concept(after)]
    return []


def _guess_group_name(question: str) -> str:
    text = question.strip()
    patterns = [
        r"group(?:ed)? by ([^?.，。]+)",
        r"group all .+ by ([^?.，。]+)",
        r"by ([^?.，。]+)",
        r"按([^，。]+?)分组",
        r"每(?:个|种|类)([^，。]+)",
        r"for each ([^?.，。]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return _clean_concept(match.group(1))
    return "group"


def _guess_single_concept(question: str) -> str:
    text = question.strip().rstrip("?？。.")
    patterns = [
        r"show (?:the )?(.+?) data",
        r"retrieve (?:the )?(.+?) data",
        r"what (?:is|are|was|were) (?:the )?(.+)",
        r"which (.+?) (?:has|have|was|were|qualify|meet)",
        r"列出(.+?)的数据记录",
        r"看一下(.+?)数据",
        r"查一下(.+?)的数据",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return _clean_concept(match.group(1))
    return _clean_concept(text[:80])


def _clean_concept(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" ,，.。?？:：;；'\"`")
    prefixes = [
        "the ",
        "their ",
        "its ",
        "corresponding ",
        "specific ",
        "基金",
        "各自",
    ]
    lowered = text.casefold()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return text[len(prefix) :].strip()
    return text[:120]


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "", text.casefold())


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle.casefold() in text for needle in needles)
