from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import cast

from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput
from pydantic_ai.tools import ToolDefinition

from ..config import ModelConfig, RunLimits
from ..core.final_check import (
    FinalCheckMismatchError,
    load_final_check_table,
    read_work_csv_table,
    render_final_csv_retry_guidance,
    save_prediction_candidate,
    write_final_check,
)
from ..core.tables import TableOutput
from ..memory.execution_history import ExecutionHistoryStore
from ..memory.semantic import read_semantic_index, read_semantic_queue
from ..reviewers import (
    AnswerConsistencyLLMReviewer,
    EmptyResultReviewer,
    EvidenceUseLLMReviewer,
    FinalCheckReviewInput,
    FinalizationCodeLLMReviewer,
    OutputFieldLLMReviewer,
    ShapeReviewer,
    render_output_field_review_history,
    run_reviewers,
)
from .capabilities import RepeatedToolCallGate, SingleToolCallPerResponse
from .context_profile import reviewer_evidence_profile, reviewer_schema_profile
from .deps import AgentDeps
from .history import (
    compact_commit_return_history,
    compact_failed_run_python_return_history,
    compact_failed_run_task_return_history,
    compact_repeated_failed_run_python_source_history,
    compact_repeated_run_python_loop_history,
    compact_run_python_return_history,
    compact_run_task_return_history,
    compact_thinking_history,
    sanitize_invalid_tool_call_history,
)
from .schema import CompleteTaskOutput
from .system_prompt import compose_runtime_prompt, runtime_current_date
from .tools.commit import (
    commit_semantic_decision,
    record_run_task_execution,
    render_task_commit_markdown,
)
from .tools.document_profiler import build_document_profile_artifacts
from .tools.movie_agent import ask_movie_agent
from .tools.run_python import RepeatedRunPythonAbort, render_run_python_markdown
from .tools.run_python import run_python as execute_python
from .tools.task_grep import grep_task as grep_task_context
from .tools.task_grep import read_task as read_task_context

MAX_MOVIE_RUN_TASK_CALLS_PER_ATTEMPT = 1
REPEATED_SEMANTIC_COMMIT_SIMILARITY_THRESHOLD = 0.78
REPEATED_SEMANTIC_COMMIT_MATCH_LIMIT = 2


def build_agent(
    model_config: ModelConfig,
    limits: RunLimits,
) -> Agent[AgentDeps, CompleteTaskOutput]:
    async def finalize_csv(
        ctx: RunContext[AgentDeps],
        final_csv_path: str,
        source_files: list[str],
        final_title: str,
        final_intent: str,
        calculation_summary: str,
        column_justifications: list[str],
        alternative_decisions: list[str],
        reasoning_summary: str,
        warning_resolution: str | None,
        final_execution_id: str,
    ) -> dict[str, object]:
        """Review and persist the CSV written by complete_task."""
        try:
            table, final_csv_sha256 = read_work_csv_table(ctx.deps, final_csv_path)
        except FinalCheckMismatchError as error:
            raise ModelRetry(str(error)) from error

        columns = table.columns
        rows = table.rows
        if len(column_justifications) != len(columns):
            raise ModelRetry(
                f"column_justifications must contain exactly one entry per column. "
                f"Got {len(column_justifications)} justifications for {len(columns)} columns. "
                f"Provide one short justification per column quoting the part of the question that requires it, "
                f"or drop columns you cannot justify."
            )
        review_log_dir = ctx.deps.resolved_work_dir() / "reviews"
        evidence_profile = reviewer_evidence_profile(ctx.deps, focus_terms=source_files)
        review_input = FinalCheckReviewInput(
            question=ctx.deps.question,
            knowledge=ctx.deps.knowledge,
            schema_profile=reviewer_schema_profile(ctx.deps),
            columns=columns,
            rows=rows,
            source_files=source_files,
            final_title=final_title,
            final_intent=final_intent,
            calculation_summary=calculation_summary,
            column_justifications=column_justifications,
            alternative_decisions=alternative_decisions,
            reasoning_summary=reasoning_summary,
            warning_resolution=warning_resolution,
            final_execution_id=final_execution_id,
            final_execution_evidence=_final_execution_evidence(ctx.deps, final_execution_id),
            current_date=runtime_current_date(),
            prior_review_history=render_output_field_review_history(review_log_dir),
            evidence_profile=evidence_profile,
            evidence_use_summary=_build_evidence_use_summary(ctx.deps, columns=columns, rows=rows),
            expected_output_goal=ctx.deps.output_goal,
        )

        def persist_candidate_after_evidence_use(reviewer_name: str) -> None:
            if reviewer_name == "evidence_use_llm":
                _persist_final_candidate_csv(ctx.deps, table, final_execution_id)

        review = await run_reviewers(
            review_input,
            reviewers=[
                ShapeReviewer(),
                EmptyResultReviewer(),
                # NOTE: 単一列の重複だけでは source row grain と dedup 要否を判定できないため一時的に外す
                # SingleColumnDuplicateReviewer(),
                OutputFieldLLMReviewer(
                    model_config.output_field_reviewer,
                ),
                FinalizationCodeLLMReviewer(
                    model_config.output_field_reviewer,
                ),
                EvidenceUseLLMReviewer(
                    model_config.output_field_reviewer,
                ),
                AnswerConsistencyLLMReviewer(
                    model_config.output_field_reviewer,
                ),
            ],
            review_log_dir=review_log_dir,
            live_logger=ctx.deps.live_logger,
            timeout_seconds=model_config.output_field_reviewer.timeout_seconds,
            after_passed_reviewer=persist_candidate_after_evidence_use,
        )
        if not review.passed:
            raise ModelRetry(review.retry_message())
        warning_messages: list[str] = []
        warning_messages.extend(_semantic_pending_task_warnings(ctx.deps))
        try:
            final_check = write_final_check(
                ctx.deps,
                columns=columns,
                rows=rows,
                source_files=source_files,
                final_title=final_title,
                final_intent=final_intent,
                calculation_summary=calculation_summary,
                column_justifications=column_justifications,
                alternative_decisions=alternative_decisions,
                reasoning_summary=reasoning_summary,
                warning_resolution=warning_resolution,
                final_csv_path=final_csv_path,
                final_csv_sha256=final_csv_sha256,
                warnings=warning_messages,
            )
            save_prediction_candidate(ctx.deps, load_final_check_table(ctx.deps, require_exists=True))
            return final_check
        except FinalCheckMismatchError as error:
            raise ModelRetry(str(error)) from error

    async def complete_task(
        ctx: RunContext[AgentDeps],
        title: str,
        intent: str,
        code: str | None = None,
        final_csv_path: str | None = None,
        source_files: list[str] | None = None,
        calculation_summary: str | None = None,
        column_justifications: list[str] | None = None,
        alternative_decisions: list[str] | None = None,
        reasoning_summary: str = "",
        warning_resolution: str | None = None,
    ) -> CompleteTaskOutput:
        """Run final deterministic Python code, save the final CSV check, and complete the task.

        The code must recompute the final answer, write the exact CSV under OUTPUT_DIR, and print concise verification.
        final_csv_path must be relative to OUTPUT_DIR.
        Reliable pattern: `paths = load_paths()`, `final_csv_path = "final.csv"`,
        `df.to_csv(paths.output_path(final_csv_path), index=False)`, then pass that same relative string as
        final_csv_path.
        The finalization process removes stale files at final_csv_path before running code. Do not read that same
        final_csv_path as the input artifact; recompute from source data or load a differently named candidate artifact.

        Do not call run_python and complete_task in the same response. Follow the system finalization rules for output
        shape, source-backed column justifications, rejected alternatives, and reviewer feedback responses.
        For direct source-column answers, final code must start from the full in-scope source row population and preserve
        blank/null cells, duplicates, and source order unless an explicit requested filter removes them. Do not finalize
        from a diagnostic non-null/example/top-row DataFrame.
        For document profiler field vectors, the full in-scope source row population means logical data observations,
        not generated section headers, overview/range summaries, metadata/context rows, or other non-observation rows.
        If blank requested cells appear, audit their status, scope note, source text, and source-row identity/date/value
        pattern before deciding whether to preserve them as genuine missing values or exclude them as non-observation
        rows.
        If the question names specific metrics or attributes and asks for their data records, final code must output
        those named fields only. Do not carry every source-table column forward merely because the row population comes
        from complete source records.
        For direct source-row exports, final code must preserve source cell representation. Do not convert timestamps to
        date-only strings, cast floats to ints, round decimals, or rebuild numeric/date values from formatted literals
        unless the question explicitly requests that conversion. Prefer selecting the requested source columns from the
        queried DataFrame and writing them directly to CSV.
        If numeric/date/text parsing is needed for comparison, filtering, or sorting, keep those parsed values in
        working columns only. Write the original requested source cells or reviewed source-display values to the final
        CSV unless the question or task-local output rule explicitly asks for transformed values.
        For multiple scalar aggregates over one population, final code should usually write one wide row with one
        column per requested aggregate. Do not write a `metric,value` long table unless the question or source output
        format asks for metric names as rows.
        For scalar aggregates, max/min/latest selected-row values, and unit/scale conversions, final code should keep
        raw source values, parsed comparison helpers, and final written values visibly separate. Print a concise
        source-to-final check naming the source field/artifact value and the final CSV column/value so reviewers can
        verify that the code did not write a normalized comparison helper or rounded display value by accident.
        For clinical event questions scoped to the current hospital encounter/admission/stay, final code must resolve
        the active encounter from task-local encounter/admission evidence and restrict source events/labs to that HADM
        or stay before selecting first/last/maximum events. If the selected answer is a timestamp source column, write
        the full source timestamp rather than a date-only substring unless the question explicitly asks for date only.
        If expected_output_goal lists expected_unit for numeric output columns, final code must print a compact unit
        audit before writing: raw source cell or evidence, source unit, expected unit, conversion factor or preserve
        decision, converted sample value, and final CSV sample value. Do not simply copy a field-vector numeric artifact
        when its raw cells or evidence show a different unit than the expected unit.
        For percent/rate/ratio/share/proportion numeric answer columns, do not write `%` display strings unless the
        question explicitly asks for display text. Print a scale audit from the source cell/evidence to the final value:
        ratio/share/proportion/fraction outputs should use fractional numeric scale when task-local source/schema
        evidence supports that representation; percent-point outputs should use a numeric percent-point value without
        the percent sign. Keep parsing/comparison helpers separate from final cells.
        If a document source gives only an approximate or rounded requested numeric value and the same record contains
        exact related values that define the requested cell, do not silently write the approximate value as exact. Run a
        focused row-level audit, derive only from an explicit task-local relationship, or record the unresolved
        approximation in alternative_decisions.
        For document-backed lists built from identity/key rows joined to metric/value rows, run a compact coverage audit
        before finalization: compare identity key count, metric key count, joined key count, and any missing keys in
        `_doc_records` or saved candidate artifacts. Do not silently drop near-miss missing keys from an inner join.

        column_justifications must contain exactly one entry per CSV column, in header order, and name the source or
        derivation for that column. If this tool reports an error or warning, call it again with corrected code or a
        non-empty warning_resolution explaining why the warning is acceptable for the question.

        """
        missing_arguments = [
            name
            for name, value in (
                ("code", code),
                ("final_csv_path", final_csv_path),
                ("column_justifications", column_justifications),
            )
            if value is None or value == "" or value == []
        ]
        if missing_arguments:
            joined = ", ".join(missing_arguments)
            raise ModelRetry(
                f"complete_task requires these non-empty arguments: {joined}.\n\n"
                f"{render_final_csv_retry_guidance(final_csv_path)}"
            )
        code = cast(str, code)
        final_csv_path = cast(str, final_csv_path)
        source_files = source_files or []
        calculation_summary = calculation_summary or intent
        column_justifications = cast(list[str], column_justifications)
        alternative_decisions = alternative_decisions or []
        reasoning_summary = reasoning_summary or calculation_summary
        _remove_stale_final_csv(ctx.deps, final_csv_path)
        python_result = execute_python(ctx.deps, title=title, intent=intent, code=code, phase="finalization")
        if python_result.get("kind") == "error":
            raise ModelRetry(_format_python_retry("complete_task Python execution failed", python_result))
        if python_result.get("returncode") != 0:
            raise ModelRetry(
                _format_python_retry("complete_task Python code returned a non-zero exit status", python_result)
            )
        final_execution_id = str(python_result.get("execution_id") or "")
        final_check = await finalize_csv(
            ctx,
            final_csv_path=final_csv_path,
            source_files=source_files,
            final_title=title,
            final_intent=intent,
            calculation_summary=calculation_summary,
            column_justifications=column_justifications,
            alternative_decisions=alternative_decisions,
            reasoning_summary=reasoning_summary,
            warning_resolution=warning_resolution,
            final_execution_id=final_execution_id,
        )
        warnings_value = final_check.get("warnings", [])
        warnings = [str(warning) for warning in warnings_value] if isinstance(warnings_value, list) else []
        blocking_warnings = _blocking_complete_task_warnings(warnings)
        if blocking_warnings and not (warning_resolution or "").strip():
            warning_text = "\n".join(blocking_warnings)
            raise ModelRetry(
                "complete_task saved the final CSV but found advisory warnings. "
                "If the warnings reveal failed lookups or accidental blank rows, fix the code and call complete_task "
                "again. If the warnings are acceptable legitimate answer values, call complete_task again with a "
                f"non-empty warning_resolution.\n\nWarnings:\n{warning_text}"
            )
        return CompleteTaskOutput(reasoning_summary=reasoning_summary)

    agent = cast(
        Agent[AgentDeps, CompleteTaskOutput],
        Agent(
            model_config.main.build_model(request_timeout_seconds=limits.model_request_timeout_seconds),
            output_type=[
                ToolOutput(complete_task, name="complete_task"),
            ],
            deps_type=AgentDeps,
            retries=4,
            prepare_tools=prepare_main_tools,
            capabilities=[
                RepeatedToolCallGate(),
                SingleToolCallPerResponse(limits.max_tool_calls_per_response),
            ],
            history_processors=[
                sanitize_invalid_tool_call_history,
                compact_commit_return_history,
                compact_repeated_failed_run_python_source_history,
                compact_failed_run_python_return_history,
                compact_failed_run_task_return_history,
                compact_repeated_run_python_loop_history,
                compact_run_python_return_history,
                compact_run_task_return_history,
                compact_thinking_history,
            ],
        ),
    )

    # NOTE: multi instruction 非対応 llm に対応
    @agent.system_prompt
    def compose_system_prompt(ctx: RunContext[AgentDeps]) -> str:
        return compose_runtime_prompt(ctx.deps)

    @agent.tool
    async def run_task(
        ctx: RunContext[AgentDeps],
        summary: str,
        steps: list[str],
        expected_output: str,
    ) -> str:
        """Ask the movie agent one focused visual-evidence question.

        Use this tool only when the blocking uncertainty is the visual meaning of video snapshots themselves, such as
        whether a visible number is a reference, threshold, distractor, sample row, selected setting, or sequence
        constraint. Ordinary text/source delegation does not exist in this experiment; use
        grep_task/read_task/profile_document_source/run_python directly for non-visual evidence work.

        run_task routes to a movie specialist that sees all extracted snapshot images and returns visual evidence plus
        query implications. The movie-agent route cannot inspect databases, write CSVs, complete the task, or decide
        the final database row set. Ask for visible row roles, excluded/reference values, and source-checkable candidate
        predicates rather than which final rows or names qualify. For count grain or deduplication, ask for exact visible
        wording and evidence type (active output metric, selected aggregation control, help/instruction text, sample
        row, preview row), not a final `COUNT(*)` versus `COUNT(DISTINCT ...)` decision.
        If run_task returns useful visual evidence, do not call it again for the same visual rule. Use the
        returned text directly, commit the rule or unresolved ambiguity, then continue with grep_task/read_task/run_python.
        Do not pass movie-agent artifact paths to read_task; read_task only accepts refs returned by grep_task.
        If this returns a request-limit error, timeout, token-limit, or no useful findings, do not repeat the same or
        adjacent delegation. Treat same-purpose run_task delegation as closed, then switch to direct
        grep_task/read_task/run_python or finalize with the unresolved risk recorded.

        A response may execute only the configured number of simultaneous tool calls. Prefer one `run_task` at a time
        unless the prompt explicitly allows more and the delegated tasks are genuinely independent.

        Keep the task structure simple:
        - summary: one sentence describing the delegated task.
        - steps: short ordered visual checks the movie agent should try.
        - expected_output: the exact compact result the main agent needs, such as source owners, candidate rows,
          row/count or grain comparisons, artifact paths, unresolved risks, or a recommended next action.
          For boundary/count or annual/batch video questions, ask for candidate comparisons and unresolved evidence,
          not a single asserted final answer unless the setting, operator, and grain are explicit.

        The movie agent cannot finalize the user task. After reading its result, call `commit` for any meaning-level
        decision that affects the final answer, inspect its artifacts with `run_python` if needed, or call
        `complete_task` yourself when the final table is ready.
        """
        budget_warning = _run_task_budget_warning(ctx.deps, summary=summary)
        if budget_warning:
            if _same_reused_run_task_count(ctx.deps, summary) >= 1:
                raise ModelRetry(
                    "This run_task purpose is already closed for this attempt. Do not call run_task again for the "
                    "same or adjacent question. Use the prior delegation result already in history, then choose a "
                    "different tool: grep_task/read_task for lookup, a compact run_python for source checks, or "
                    "complete_task if the final table is known. If evidence is incomplete, record the risk in "
                    "alternative_decisions instead of requesting another delegation."
                )
            record_run_task_execution(
                ctx.deps,
                summary=summary,
                steps=steps,
                expected_output=expected_output,
                result=budget_warning,
            )
            return budget_warning
        repeated_failure = _same_run_task_failure(ctx.deps, summary)
        if repeated_failure:
            if _same_reused_run_task_count(ctx.deps, summary) >= 1:
                raise ModelRetry(
                    "This failed run_task path is already closed. Do not call run_task again. Continue with "
                    "grep_task/read_task, compact run_python, or complete_task using unresolved risk notes."
                )
            record_run_task_execution(
                ctx.deps,
                summary=summary,
                steps=steps,
                expected_output=expected_output,
                result=repeated_failure,
            )
            return repeated_failure
        result = await ask_movie_agent(
            ctx.deps,
            question=summary,
            focus="\n".join(steps),
            expected_output=expected_output,
        )
        _record_run_task_failure_if_needed(
            ctx.deps,
            summary=summary,
            result=result,
        )
        record_run_task_execution(
            ctx.deps,
            summary=summary,
            steps=steps,
            expected_output=expected_output,
            result=result,
        )
        return result

    @agent.tool
    def grep_task(
        ctx: RunContext[AgentDeps],
        query: str,
        scopes: list[str] | None = None,
        types: list[str] | None = None,
        case_sensitive: bool = False,
        max_hits: int = 20,
    ) -> str:
        """Search task-local prompt context and source catalog with exact text matching.

        scopes may include context and/or source. types may include context types such as movie_context or
        task_knowledge, and source types such as sqlite_table or document_source. The result is JSON with hits
        containing ref, kind, type, where, and text. Use read_task with a returned ref to inspect nearby lines, schema
        columns, or document helper-row counts. Prefer this before run_python for source discovery, schema lookup, and
        prompt-context text lookup. When task knowledge names a source/table that is missing from SQLite, search that
        exact source/table hint across all source types before trying similarly named proxy tables.
        """
        result = grep_task_context(
            ctx.deps,
            query=query,
            scopes=scopes,
            types=types,
            case_sensitive=case_sensitive,
            max_hits=max_hits,
        )
        _raise_repeated_lookup_retry(result)
        return result

    @agent.tool
    def read_task(ctx: RunContext[AgentDeps], ref: str, around: int = 5, max_chars: int = 4000) -> str:
        """Read details for a grep_task ref.

        Context refs return neighboring prompt-context lines. Source refs return schema columns or document helper-row
        counts. The ref must come from grep_task; file paths, database paths, and guessed document names are invalid.
        Use run_python for exact row inspection, joins, calculations, and final CSV creation.
        """
        result = read_task_context(ctx.deps, ref=ref, around=around, max_chars=max_chars)
        _raise_repeated_lookup_retry(result)
        return result

    @agent.tool
    def profile_document_source(
        ctx: RunContext[AgentDeps],
        source_name_or_doc_path: str,
        target_fields: dict[str, list[str]] | None = None,
        artifact_prefix: str = "document_profile",
        max_candidates_per_record_field: int = 5,
        build_agent_field_vector: bool = True,
    ) -> str:
        """Create document source profile and field-candidate artifacts under OUTPUT_DIR.

        Use this after grep_task/read_task identifies a document-backed source, before writing custom document parsers
        or broad run_python extraction code. This tool does not decide the final answer. It builds source-backed
        artifacts for agent review:
        - records CSV: one bundled source record per row with record_key, source_order, paragraph ids, sections, and
          text preview.
        - field candidates CSV: candidate number/label evidence per requested field and record, with raw values,
          numeric values when available, scores, evidence snippets, and `candidate_needs_agent_review` status.
        - coverage CSV: candidate coverage by requested field.
        - agent field-vector CSV: optional LLM-reviewed per-record field binding artifact for contextual value
          extraction; verify uncertain or blank cells before finalizing.

        `source_name_or_doc_path` may be the exact table_hint/source name from read_task or the exact doc_path.
        `target_fields` maps each requested output field to source label terms gathered from the question, task
        knowledge, schema examples, or visible evidence. Use the requested final answer label as the dict key when the
        question names one, and put internal schema aliases or English field names in the term list. Use broad terms to
        collect candidates, then make contextual field-binding decisions yourself from the artifact evidence; do not
        treat the highest score as automatically final. If the tool reports ambiguous source matches, use grep_task/
        read_task to choose the exact source first.
        """
        return build_document_profile_artifacts(
            ctx.deps,
            source_name_or_doc_path=source_name_or_doc_path,
            target_fields=target_fields,
            artifact_prefix=artifact_prefix,
            max_candidates_per_record_field=max_candidates_per_record_field,
            build_agent_field_vector=build_agent_field_vector,
        )

    @agent.tool
    def run_python(ctx: RunContext[AgentDeps], title: str, intent: str, code: str) -> str:
        """Run deterministic Python code for analysis.

        Use this for source-row queries, calculations, joins, filtering, exact aggregation, artifact creation, and final
        verification. Prefer grep_task/read_task first when you only need source names, schema columns, document source
        entries, movie-note lines, task-knowledge text, or other prompt-context lookup. Provide a short title and
        precise intent so the execution can be reviewed later.

        The process runs with cwd set to the prepared task context directory. Prefer this short path helper:
        `from dataagent_helper import load_paths`; then use `paths = load_paths()` for paths.context, paths.task,
        paths.output, and paths.prediction.
        For SQLite reads, prefer `from dataagent_helper import read_sqlite` with `?` placeholders and `params`.
        Do not interpolate source or question values into SQL strings. Use params only for values, not table or column
        names. For inspected table/column names, import `quote_identifier` from dataagent_helper before constructing
        identifier-specific SQL such as `PRAGMA table_info(...)`.
        For document helper tables such as `_doc_records`, `_doc_key_values`, and
        `_doc_numbers`, first choose the exact `doc_path` for the named source and include it
        in the query. For document-only field vectors, use `_doc_records` or a saved candidate artifact to estimate
        the source-record population before finalizing from metric-label paragraphs.
        For generated prose split across identity and metric/detail paragraphs, prefer
        `from dataagent_helper import bundle_doc_records_by_key, infer_document_record_key_candidates`;
        `bundle_doc_records_by_key(doc_path)` returns logical records with `record_key`, `paragraph_ids`,
        `section_titles`, and concatenated `text`. Use this before writing broad custom joins; inspect
        `infer_document_record_key_candidates(doc_path)` if key recovery looks sparse.
        For document-backed source profiling or field-vector candidate extraction, prefer the dedicated
        `profile_document_source` tool before writing custom Python. It creates record, candidate, coverage, and missing
        artifacts without requiring a long parser. Use run_python after that to inspect or finalize from those artifacts.
        Good first document-bundling script: import `load_paths`, `bundle_doc_records_by_key`, and
        `infer_document_record_key_candidates`; set the exact `doc_path`; call `bundle_doc_records_by_key(doc_path)`;
        print its shape and `record_key`/`paragraph_count` sample; save it under OUTPUT_DIR as bundled_records.csv.
        Then validate the row count and samples against task-local evidence, and parse requested fields from the
        per-record `text` column in a later focused call.
        For quoted display labels, abbreviated names, market names, symbols, or aliases, import
        `extract_doc_label_value_candidates` and call it on bundled records with task wording in `target_terms`; it
        handles common quote pairs and returns `record_key`, `value`, `label_phrase`, `evidence`, and `confidence`.
        Use its candidates as evidence to inspect, not as an automatic final choice. Do not use this quoted-label helper
        for unquoted numeric metrics, percentages, rates, or thresholds; parse those selector fields separately from
        bundled text or `_doc_numbers`, then join labels and metrics by `record_key`.
        If a custom quote parser returns zero rows, hits quote-escaping syntax errors, or creates an oversized tool
        payload, stop editing that parser and call `extract_doc_label_value_candidates(...)` instead.
        Use cases: entity/detail split prose joins target identity paragraphs to detail paragraphs; document field
        vectors use bundled records as the candidate population; evidence-defined subset exports parse labels and
        selection metrics from bundled text before applying only task-supported selection rules. Before finalizing a
        filtered export, compare selector-metric coverage with bundled record count and treat narrow parser coverage as
        unresolved unless task-local evidence says the metric is only present for that subset.
        `record_id`, `paragraph_id`, and `section_title` are document-local. Parsed record evidence in `_doc_records`
        lives inside JSON text columns; parse them instead of treating generated labels as SQL columns.
        `read_sqlite(...)` returns a pandas DataFrame. Use `.columns.tolist()`, `.head().to_string(index=False)`,
        `.iterrows()`, or `.itertuples()` instead of iterating over the DataFrame as row tuples.

        Available environment variables are absolute path strings and remain valid for compatibility:
        - CONTEXT_DIR: prepared task context directory; structured sources are restored into SQLite.
        - TASK_DIR: prepared task directory containing task.json.
        - OUTPUT_DIR: writable directory for temporary artifacts and final CSV candidates.

        Use relative paths listed in current_directory_files, context_overview, or source_manifest.md exactly as shown.
        Do not guess database paths. Follow the system workflow for small scripts, staged artifacts, compact terminal
        output, and indexed document helper tables.
        Hard rule: keep analysis code at or below 80 lines and 4,000 characters. The tool will not execute larger
        analysis scripts. Do not paste raw source text, embed large literal payloads, write large parser programs, or
        combine schema inspection, broad parsing, joining, verification, and final CSV writing in one call. Use one
        small step per call and persist intermediate artifacts under OUTPUT_DIR.
        Do not access the network. Do not modify input files.

        If you call this tool with identical code twice in a row, repeated calls return only warnings instead of
        executing Python. If you keep repeating it after those warnings, the current attempt is aborted so the next
        attempt can continue from prior evidence. Use the previous result, change the code for a new hypothesis, or
        proceed to complete_task.

        The tool result is returned as Markdown. Read the status line first, then the result block, message, and any
        next_action.
        """
        result = execute_python(ctx.deps, title=title, intent=intent, code=code)
        if result.get("warning_type") == "DocumentProfilerRequired":
            raise ModelRetry(
                "Manual document helper extraction is blocked until profile_document_source creates reviewable "
                "source-record and field-candidate artifacts. Your next tool call should be profile_document_source "
                "with the exact document source/table_hint/doc_path and target_fields from the question, task "
                "knowledge, example SQL, or visible evidence. After that, use run_python only for focused inspection "
                "or finalization from the generated artifacts."
            )
        if result.get("attempt_abort_required"):
            raise RepeatedRunPythonAbort(str(result.get("message") or "Repeated identical run_python code."))
        return render_run_python_markdown(result)

    @agent.tool
    def commit(
        ctx: RunContext[AgentDeps],
        task_id: str,
        message: str,
        ambiguous: str,
        new_tasks: list[str],
    ) -> str:
        """Persist one meaning-level analysis decision and update the executable analysis task queue.

        Use this after a run_python result, context overview, or task knowledge confirms a semantic decision that
        affects the answer.
        For ambiguous video-derived numeric predicates, do not commit a single natural predicate after testing only that
        predicate. First compare field-to-field, field-presence/non-null, and concrete strict/inclusive per-field
        boundary candidates that are supported by visible source values and not marked as reference/distractor.
        A comparison that only reports field-to-field counts and null counts is incomplete when active standard/query
        screenshots contain visible numeric source values that could be boundaries.
        If no compared predicate uses a concrete visible numeric value from an active, non-reference source field, do
        not commit that the ambiguous numeric rule has been resolved.

        task_id: the exact id of the executable task you just completed. Use only currently pending ids copied from
        the [semantic_tasks] runtime section or the returned Markdown tasks section. Do not use run titles, plan step
        numbers, prior attempt task names, or completed task ids.
        message: what you understood or organized, including the source-backed reason.
        ambiguous: what remains unclear, what else could be true, or why this interpretation might be risky.
        new_tasks: concrete executable analysis task descriptions only for blocking uncertainties that can change final
        rows, columns, source ownership, grain, units, or cell values. Prefer an empty list when a direct source field,
        final row population, and output columns are already known. Do not include ids such as task-2; the system assigns
        ids. Do not create non-null/latest/summary/filter tasks for a direct requested source-field vector unless the
        question explicitly asks for that selection. Do not create generic verify/return/finalize tasks after the final
        rows, columns, source ownership, grain, and values are evidence-backed.

        Do not use this for mechanical execution notes. For example, "loaded the database" is not useful; "the requested
        amount maps to invoice.total rather than payment.amount because knowledge.md defines invoice total as the billed
        amount" is useful.

        The tool result is returned as Markdown. It includes lightweight commit_agent_hints every time, and includes a
        commit_agent_audit section only when the committed claim looks suspicious against the latest tool evidence. Its
        tasks section is the current executable analysis task queue.
        Each item has a system-generated id and a description. Your next commit must use the exact id of one task you
        actually completed from this section.
        """
        _raise_repeated_semantic_commit_retry(ctx.deps, message=message, ambiguous=ambiguous)
        result = commit_semantic_decision(
            ctx.deps,
            task_id=task_id,
            message=message,
            ambiguous=ambiguous,
            new_tasks=new_tasks,
        )
        if result.get("kind") == "error":
            raise ModelRetry(str(result.get("message") or "Invalid semantic commit."))
        return render_task_commit_markdown(
            ctx.deps,
            result,
            new_tasks=new_tasks,
            messages=ctx.messages,
            commit_arguments={
                "task_id": task_id,
                "message": message,
                "ambiguous": ambiguous,
                "new_tasks": new_tasks,
            },
        )

    @agent.output_validator
    def require_final_check(ctx: RunContext[AgentDeps], output: CompleteTaskOutput, /) -> CompleteTaskOutput:
        try:
            load_final_check_table(ctx.deps, require_exists=True)
        except FinalCheckMismatchError as error:
            raise ModelRetry(str(error)) from error
        return output

    return agent


def prepare_main_tools(ctx: RunContext[AgentDeps], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    if _has_movie_frames(ctx.deps) and not _run_task_execution_records(ctx.deps):
        return tools
    return [tool for tool in tools if tool.name != "run_task"]


def _has_movie_frames(deps: AgentDeps) -> bool:
    frame_root = deps.task_dir / "movie_frames"
    return frame_root.is_dir() and any(frame_root.rglob("*.png"))


def _raise_repeated_lookup_retry(result: str) -> None:
    lower = result.casefold()
    if "repeated_grep_task_query" in lower and "do not call grep_task with it again" in lower:
        raise ModelRetry(
            "The exact grep_task query/scope/type combination in this response already triggered a repeated-query "
            "warning in this attempt and is now blocked. Use the earlier search hits, read a returned ref, run a "
            "focused Python source/schema query, commit the unresolved source conflict, or finalize."
        )
    if "repeated_read_task_ref" in lower and "do not call read_task with it again" in lower:
        raise ModelRetry(
            "The exact read_task ref/around/max_chars combination in this response already triggered a repeated-ref "
            "warning in this attempt and is now blocked. Use the earlier returned text, search a genuinely different "
            "query, run a focused Python source/schema query, commit the unresolved evidence gap, or finalize."
        )


def _raise_repeated_semantic_commit_retry(deps: AgentDeps, *, message: str, ambiguous: str) -> None:
    try:
        recent_records = read_semantic_index(deps)
    except Exception:
        return
    if _semantic_commit_repetition_count(recent_records, message=message, ambiguous=ambiguous) < (
        REPEATED_SEMANTIC_COMMIT_MATCH_LIMIT
    ):
        return
    raise ModelRetry(
        "Repeated semantic commit loop detected and commit is now blocked for this response. Recent commits already "
        "record the same unresolved risk. Do not create another semantic task for the same uncertainty. Use a different "
        "evidence surface with grep_task/read_task/run_python, call complete_task if the final table is known, or let "
        "the attempt fail cleanly with the unresolved risk in alternative_decisions."
    )


def _semantic_commit_repetition_count(
    recent_records: list[dict[str, object]],
    *,
    message: str,
    ambiguous: str,
) -> int:
    current_text = _semantic_commit_repetition_text(message, ambiguous)
    if not _semantic_commit_has_unresolved_marker(current_text):
        return 0
    matches = 0
    for record in reversed(recent_records[-6:]):
        recent_text = _semantic_commit_repetition_text(
            str(record.get("message") or ""),
            str(record.get("ambiguous") or ""),
        )
        if not _semantic_commit_has_unresolved_marker(recent_text):
            continue
        if _semantic_commit_similarity(current_text, recent_text) >= REPEATED_SEMANTIC_COMMIT_SIMILARITY_THRESHOLD:
            matches += 1
    return matches


def _semantic_commit_repetition_text(message: str, ambiguous: str) -> str:
    text = f"{message} {ambiguous}".casefold()
    text = re.sub(r"\d+", "0", text)
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text)
    return " ".join(text.split())


def _semantic_commit_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def _semantic_commit_has_unresolved_marker(text: str) -> bool:
    return any(
        marker in text
        for marker in (
            "ambiguous",
            "uncertain",
            "unresolved",
            "not visible",
            "not explicitly",
            "not confirmed",
            "might",
            "could",
            "need to",
            "needs to",
            "risk",
            "unclear",
            "不确定",
            "可能",
            "未解决",
            "不明确",
            "需要",
        )
    )


def _final_execution_evidence(deps: AgentDeps, final_execution_id: str) -> str:
    if not final_execution_id:
        return "(none)"
    store = ExecutionHistoryStore.from_deps(deps)
    try:
        final_record = store.load_record(
            final_execution_id,
            keys=["id", "title", "intent", "code", "returncode", "stdout", "stderr", "artifacts"],
            max_text_chars=4_000,
        )
    except Exception as error:
        return f"(unavailable: {type(error).__name__}: {error})"
    payload = {
        "final_execution": final_record,
        "recent_executions": _recent_execution_records(store, final_execution_id, max_records=4),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _persist_final_candidate_csv(deps: AgentDeps, table: TableOutput, final_execution_id: str) -> Path:
    work_dir = deps.resolved_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)
    suffix = re.sub(r"[^A-Za-z0-9_.-]+", "_", final_execution_id).strip("._-")
    path = work_dir / (f"candidate_final_{suffix}.csv" if suffix else "candidate_final.csv")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(table.columns)
        writer.writerows(table.rows)
    return path


def _build_evidence_use_summary(deps: AgentDeps, *, columns: list[str], rows: list[list[str]]) -> str:
    lines: list[str] = []
    lines.append("[final_table]")
    lines.append(f"- columns: {json.dumps(columns, ensure_ascii=False)}")
    lines.append(f"- row_count: {len(rows)}")
    lines.append(f"- blank_counts: {json.dumps(_blank_counts(columns, rows), ensure_ascii=False)}")
    lines.append(f"- nonblank_counts: {json.dumps(_nonblank_counts(columns, rows), ensure_ascii=False)}")
    lines.append(f"- sample_rows: {json.dumps(rows[:5], ensure_ascii=False)}")

    doc_profile_dir = deps.resolved_work_dir() / "doc_profile"
    if not doc_profile_dir.is_dir():
        lines.append("[document_profile_artifacts]")
        lines.append("- none")
        return "\n".join(lines)

    field_vectors = sorted(doc_profile_dir.glob("*_agent_field_vector.csv"))[:4]
    coverage_files = sorted(doc_profile_dir.glob("*_field_coverage.csv"))[:4]
    lines.append("[document_profile_artifacts]")
    if not field_vectors and not coverage_files:
        lines.append("- none")

    for path in field_vectors:
        lines.extend(_summarize_field_vector(path, base=deps.resolved_work_dir()))
    for path in coverage_files:
        lines.extend(_summarize_coverage_file(path, base=deps.resolved_work_dir()))
    return "\n".join(lines)


def _blank_counts(columns: list[str], rows: list[list[str]]) -> dict[str, int]:
    counts = dict.fromkeys(columns, 0)
    for row in rows:
        for index, column in enumerate(columns):
            value = row[index] if index < len(row) else ""
            if not str(value).strip():
                counts[column] += 1
    return counts


def _nonblank_counts(columns: list[str], rows: list[list[str]]) -> dict[str, int]:
    counts = dict.fromkeys(columns, 0)
    for row in rows:
        for index, column in enumerate(columns):
            value = row[index] if index < len(row) else ""
            if str(value).strip():
                counts[column] += 1
    return counts


def _summarize_field_vector(path: Path, *, base: Path) -> list[str]:
    try:
        artifact_rows = _read_csv_dict_rows(path, limit=200)
    except Exception as error:
        return [f"- field_vector: {_relative_artifact_path(path, base)} unavailable ({type(error).__name__}: {error})"]
    if not artifact_rows:
        return [f"- field_vector: {_relative_artifact_path(path, base)} empty"]

    columns = list(artifact_rows[0].keys())
    value_columns = [
        column
        for column in columns
        if column not in {"record_key", "source_order", "scope_note", "agent_status"}
        and not column.endswith("__evidence")
        and not column.endswith("__status")
    ]
    lines = [
        f"- field_vector: {_relative_artifact_path(path, base)}",
        f"  rows_read: {len(artifact_rows)}",
        f"  columns: {json.dumps(columns[:24], ensure_ascii=False)}",
    ]
    for column in value_columns[:8]:
        evidence_column = f"{column}__evidence"
        status_column = f"{column}__status"
        nonblank_count = sum(1 for row in artifact_rows if _has_text(row.get(column, "")))
        samples: list[dict[str, str]] = []
        for row in artifact_rows:
            if len(samples) >= 3:
                break
            if not _has_text(row.get(column, "")):
                continue
            samples.append(
                {
                    "record_key": _truncate_text(row.get("record_key", ""), 80),
                    "value": _truncate_text(row.get(column, ""), 120),
                    "status": _truncate_text(row.get(status_column, ""), 80),
                    "evidence": _truncate_text(row.get(evidence_column, ""), 160),
                }
            )
        blank_samples: list[dict[str, str]] = []
        for row in artifact_rows:
            if len(blank_samples) >= 3:
                break
            if _has_text(row.get(column, "")):
                continue
            blank_samples.append(
                {
                    "record_key": _truncate_text(row.get("record_key", ""), 80),
                    "status": _truncate_text(row.get(status_column, ""), 80),
                    "scope_note": _truncate_text(row.get("scope_note", ""), 200),
                    "agent_status": _truncate_text(row.get("agent_status", ""), 80),
                    "evidence": _truncate_text(row.get(evidence_column, ""), 160),
                }
            )
        status_counts = (
            _value_counts(row.get(status_column, "") for row in artifact_rows) if status_column in columns else {}
        )
        format_profile = _field_value_format_profile(artifact_rows, column)
        lines.append(
            "  value_column: "
            + json.dumps(
                {
                    "name": column,
                    "nonblank_count": nonblank_count,
                    "blank_count": len(artifact_rows) - nonblank_count,
                    "status_counts": status_counts,
                    "format_profile": format_profile,
                    "samples": samples,
                    "blank_samples": blank_samples,
                },
                ensure_ascii=False,
            )
        )
    return lines


def _summarize_coverage_file(path: Path, *, base: Path) -> list[str]:
    try:
        rows = _read_csv_dict_rows(path, limit=20)
    except Exception as error:
        return [f"- coverage: {_relative_artifact_path(path, base)} unavailable ({type(error).__name__}: {error})"]
    return [
        f"- coverage: {_relative_artifact_path(path, base)}",
        f"  rows: {json.dumps(rows[:8], ensure_ascii=False)}",
    ]


_PERCENT_VALUE_RE = re.compile(r"^\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*%\s*$")
_THOUSANDS_VALUE_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_APPROXIMATE_VALUE_RE = re.compile(
    r"(?:\babout\b|\baround\b|\bapproximately\b|\bapprox\.?\b|\broughly\b|约为?|大约|左右|近|约计)",
    re.IGNORECASE,
)


def _field_value_format_profile(rows: list[dict[str, str]], column: str) -> dict[str, object]:
    values = [_trimmed_text(row.get(column, "")) for row in rows]
    nonblank_values = [value for value in values if value]
    percent_samples: list[dict[str, str]] = []
    thousands_samples: list[dict[str, str]] = []
    approximate_samples: list[dict[str, str]] = []
    percent_count = 0
    thousands_count = 0
    approximate_count = 0

    for row, value in zip(rows, values, strict=False):
        if not value:
            continue
        percent_decimal = _percent_decimal_fraction(value)
        if percent_decimal is not None:
            percent_count += 1
            if len(percent_samples) < 3:
                percent_samples.append(
                    {
                        "record_key": _truncate_text(row.get("record_key", ""), 80),
                        "raw": _truncate_text(value, 120),
                        "decimal_fraction": percent_decimal,
                    }
                )
        if _THOUSANDS_VALUE_RE.match(value):
            thousands_count += 1
            if len(thousands_samples) < 3:
                thousands_samples.append(
                    {
                        "record_key": _truncate_text(row.get("record_key", ""), 80),
                        "raw": _truncate_text(value, 120),
                        "numeric": value.replace(",", ""),
                    }
                )
        evidence = _trimmed_text(row.get(f"{column}__evidence", ""))
        if _APPROXIMATE_VALUE_RE.search(value) or _APPROXIMATE_VALUE_RE.search(evidence):
            approximate_count += 1
            if len(approximate_samples) < 3:
                approximate_samples.append(
                    {
                        "record_key": _truncate_text(row.get("record_key", ""), 80),
                        "value": _truncate_text(value, 120),
                        "evidence": _truncate_text(evidence, 160),
                    }
                )

    return {
        "nonblank_count": len(nonblank_values),
        "percent_display_count": percent_count,
        "percent_samples": percent_samples,
        "thousands_separator_count": thousands_count,
        "thousands_samples": thousands_samples,
        "approximate_value_count": approximate_count,
        "approximate_samples": approximate_samples,
    }


def _percent_decimal_fraction(value: str) -> str | None:
    match = _PERCENT_VALUE_RE.match(value)
    if not match:
        return None
    raw_number = match.group(1).replace(",", "")
    try:
        decimal_value = float(raw_number) / 100
    except ValueError:
        return None
    return f"{decimal_value:.12g}"


def _trimmed_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _read_csv_dict_rows(path: Path, *, limit: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {str(key): "" if value is None else str(value) for key, value in row.items() if key is not None}
            )
            if len(rows) >= limit:
                break
    return rows


def _value_counts(values: Iterable[object]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value).strip() or "(blank)"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _has_text(value: object) -> bool:
    return bool(str(value).strip())


def _truncate_text(value: object, limit: int) -> str:
    text = str(value).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _relative_artifact_path(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _remove_stale_final_csv(deps: AgentDeps, relative_path: str) -> None:
    base = deps.resolved_work_dir().resolve()
    path = (base / relative_path).resolve()
    if base != path and base not in path.parents:
        return
    if path.is_file():
        path.unlink()


def _recent_execution_records(
    store: ExecutionHistoryStore,
    final_execution_id: str,
    *,
    max_records: int,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    index = store.read_index()
    final_index = next(
        (position for position, entry in enumerate(index) if entry.get("id") == final_execution_id),
        len(index),
    )
    for entry in index[max(0, final_index - max_records) : final_index]:
        execution_id = str(entry.get("id") or "")
        if not execution_id:
            continue
        try:
            records.append(
                store.load_record(
                    execution_id,
                    keys=["id", "title", "intent", "returncode", "stdout", "stderr", "artifacts"],
                    max_text_chars=2_000,
                )
            )
        except Exception:
            continue
    return records


def _run_task_budget_warning(deps: AgentDeps, *, summary: str) -> str:
    mode = "movie"
    limit = MAX_MOVIE_RUN_TASK_CALLS_PER_ATTEMPT
    records = [record for record in _run_task_execution_records(deps) if record.get("mode") == mode]
    count = len(records)
    if count < limit:
        return ""
    label = "movie-agent"
    prior_result = _latest_successful_run_task_result(records)
    if prior_result:
        return "\n".join(
            [
                "## Movie Agent Result",
                "",
                "- status: completed",
                f"- delegated_task: {summary}",
                "- reused_prior_result: true",
                "",
                "### message",
                f"The {label} delegation budget is closed for this attempt after {count} prior call(s). No new "
                "delegation ran. The reusable_prior_result below is the available delegation evidence; use it instead "
                "of calling run_task again.",
                "",
                "### reusable_prior_result",
                prior_result,
                "",
                "### next_action",
                "Use this prior result with grep_task/read_task, a compact run_python comparison, or complete_task. "
                "Do not call run_task again for the same purpose in this attempt.",
            ]
        )
    return "\n".join(
        [
            "## Run Task Result",
            "",
            "- status: warning",
            f"- delegated_task: {summary}",
            "",
            "### message",
            f"The {label} run_task delegation budget closed for this attempt after {count} prior call(s).",
            "",
            "### next_action",
            "Do not call run_task again for this attempt. Use grep_task/read_task, a compact run_python comparison, or "
            "complete_task with unresolved risk recorded in alternative_decisions.",
        ]
    )


def _same_run_task_failure(deps: AgentDeps, summary: str) -> str:
    normalized_summary = " ".join(summary.split()).casefold()
    if not normalized_summary:
        return ""
    for record in reversed(_run_task_failure_records(deps)[-4:]):
        if record.get("mode") == "movie":
            return "\n".join(
                [
                    "## Movie Agent Result",
                    "",
                    "- status: warning",
                    f"- delegated_task: {summary}",
                    "",
                    "### message",
                    "A movie-agent delegation recently failed in this attempt. It was not run again.",
                    "",
                    "### next_action",
                    "Treat the movie-agent path as closed for this attempt. Use existing video context notes, "
                    "grep_task/read_task, or a compact run_python source comparison. If the missing visual evidence "
                    "could still change the answer, record that risk in alternative_decisions instead of repeating "
                    "movie-agent delegation.",
                ]
            )
    return ""


def _same_reused_run_task_count(deps: AgentDeps, summary: str) -> int:
    mode = "movie"
    normalized_summary = " ".join(summary.split()).casefold()
    if not normalized_summary:
        return 0
    count = 0
    for record in reversed(_run_task_execution_records(deps)):
        if record.get("mode") != mode:
            continue
        record_summary = " ".join(str(record.get("summary") or "").split()).casefold()
        if record_summary != normalized_summary:
            break
        result = str(record.get("result") or "")
        if "reused_prior_result: true" not in result and "run_task delegation budget closed" not in result:
            break
        count += 1
    return count


def _run_task_execution_records(deps: AgentDeps) -> list[dict[str, str]]:
    path = deps.resolved_work_dir() / "run_task_history.jsonl"
    if not path.exists():
        return []
    records: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        records.append(
            {
                "mode": str(payload.get("mode") or "movie"),
                "summary": str(payload.get("summary") or ""),
                "result": str(payload.get("result") or ""),
            }
        )
    return records


def _latest_successful_run_task_result(records: list[dict[str, str]]) -> str:
    for record in reversed(records):
        result = record.get("result", "")
        if "- status: success" in result or "- status: completed" in result:
            return result[:6000]
    return ""


def _record_run_task_failure_if_needed(
    deps: AgentDeps,
    *,
    summary: str,
    result: str,
) -> None:
    if not _is_run_task_closed_failure(result):
        return
    path = _run_task_failure_log_path(deps)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "summary": " ".join(summary.split()).casefold(),
        "mode": "movie",
    }
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _is_run_task_closed_failure(result: str) -> bool:
    lower = result.casefold()
    closed_markers = [
        "- status: error",
        "error_type",
        "request-limit",
        "request limit",
        "request_limit",
        "token-limit",
        "token limit",
        "token_limit",
        "timeout",
        "timed out",
        "no useful findings",
        "no-useful-findings",
        "no_useful_findings",
    ]
    return any(marker in lower for marker in closed_markers)


def _run_task_failure_records(deps: AgentDeps) -> list[dict[str, str]]:
    path = _run_task_failure_log_path(deps)
    if not path.exists():
        return []
    records: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            records.append(
                {
                    "summary": str(payload.get("summary") or ""),
                    "mode": str(payload.get("mode") or ""),
                }
            )
    return records


def _run_task_failure_log_path(deps: AgentDeps) -> Path:
    return deps.resolved_work_dir() / "run_task_failures.jsonl"


def _semantic_pending_task_warnings(deps: AgentDeps, *, limit: int = 5) -> list[str]:
    queue = read_semantic_queue(deps)
    pending = [item for item in queue["pending"] if item.get("id") and item.get("description")]
    if not pending:
        return []

    visible = [
        f"{item.get('id')}: {item.get('description')}"
        for item in pending[:limit]
        if item.get("id") and item.get("description")
    ]
    suffix = f" (+{len(pending) - limit} more)" if len(pending) > limit else ""
    return [
        "Semantic analysis tasks remain pending before finalization. Complete or explicitly address these executable "
        "tasks before submitting, or provide warning_resolution explaining why they are no longer needed: "
        + " | ".join(visible)
        + suffix
    ]


def _format_python_retry(prefix: str, python_result: dict[str, object]) -> str:
    stdout = str(python_result.get("stdout") or "").strip()
    stderr = str(python_result.get("stderr") or "").strip()
    message = str(python_result.get("message") or "").strip()
    parts = [
        prefix
        + ". Fix the finalization code and call complete_task again. If the final rows, columns, and values were "
        "already settled by prior analysis, handoff, or a candidate artifact, preserve those decisions and correct only "
        "the mechanical path/import/SQL/connection/CSV-writing issue.",
        render_final_csv_retry_guidance(),
    ]
    if message:
        parts.append(f"message: {message}")
    next_action_hint = str(python_result.get("next_action_hint") or "").strip()
    if next_action_hint:
        parts.append(f"next_action:\n{next_action_hint}")
    result = "\n".join(chunk for chunk in (stdout, stderr) if chunk)
    if result:
        parts.append(f"result:\n{result[-4000:]}")
    return "\n\n".join(parts)


def _blocking_complete_task_warnings(warnings: list[str]) -> list[str]:
    return [
        warning
        for warning in warnings
        if not warning.startswith("Semantic analysis tasks remain pending before finalization.")
    ]
