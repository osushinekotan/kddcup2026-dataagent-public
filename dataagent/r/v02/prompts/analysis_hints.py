from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import gettempdir
from typing import Any, cast

from ..config.constants import (
    DEFAULT_COMMIT_HINT_CANDIDATE_TOP_K,
    DEFAULT_COMMIT_HINT_TOP_K,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_TASK_HINT_CANDIDATE_TOP_K,
    DEFAULT_TASK_HINT_FULL_TOP_K,
    EMBEDDING_MODEL_PATH_ENV,
    HINT_AGENT_TIMEOUT_SECONDS,
)
from ..config.llm import LLMRoleConfig, ModelConfig
from ..context.llm_agent import agentic_completion_sync

HINT_VECTOR_STORE_DIR_ENV = "DATAAGENT_HINT_VECTOR_STORE_DIR"
HINT_COLLECTION_NAME = "analysis_hints_e_v01"
HINT_AGENT_SYSTEM_PROMPT = """
You rerank canonical analysis hints for a data-analysis agent.

Use only the provided question/context/commit text and retrieved canonical hints. Do not solve the task, do not invent
source facts, and do not create new benchmark-specific rules. Your primary job is to select the most relevant canonical
hint ids. The main agent will receive the canonical hint text for those selected ids.

Return JSON only with this shape:
{
  "selected_hint_ids": ["hint id", "..."],
  "task_specific_checks": ["optional short paraphrase of selected canonical checks", "..."],
  "discarded_hint_ids": ["hint id", "..."],
  "risk_notes": ["short risk note", "..."],
  "do_not_assume": ["short prohibition", "..."]
}

Rules:
- selected_hint_ids and discarded_hint_ids must be ids from the retrieved hints.
- task_specific_checks are audit notes only. Do not add source names, field names, SQL formulas, filters, joins, or
  thresholds unless the same instruction appears in a selected canonical hint.
- Do not include concrete candidate answers, row counts, source values, field values, or final-answer preferences in
  task_specific_checks, risk_notes, or do_not_assume. Those sections may only restate selected canonical checks.
- Prefer 1 to 3 selected hints.
- Do not select a count-only hint unless the question asks for a count/how many/number, or the current commit context is
  explicitly resolving count grain.
- Include do_not_assume entries when retrieved hints warn against a tempting but unsupported shortcut.
- If no retrieved hint is useful, return empty selected_hint_ids and explain the risk in risk_notes.
""".strip()

ALWAYS_ON_SHORT_HINTS: tuple[str, ...] = (
    "No overfit pattern guards: do not add task-wording, column-name, candidate-value, or prior-failure pattern matches to decide answers; inspect source evidence and verify the output contract instead.",
    "No safe fallback answers: do not replace unresolved source evidence with an intuitive aggregate, proxy, non-null subset, deduped subset, rounded values, or representative rows.",
    "Direct source-column answer: output the requested column only, at native source row grain, preserving order, duplicates, and blank/null cells.",
    "Preview vs final vector: inspecting non-null rows is diagnostic only; final direct-field vectors must use the full source row set unless the question asks for non-null/available values.",
    "Column economy: keep dates, years, ids, names, filter fields, selector metrics, and helper columns out unless the question asks for them.",
    "Ordered lists: when the question says to list Y ordered by X, X is a selector/sort metric, not an output column, unless it asks to show X.",
    "Source representation: preserve source strings, timestamps, numeric precision, labels, percent/ratio scale, and row order unless task-local evidence asks for conversion.",
    "Raw answer cells: parse numbers or dates for internal comparison only; write the inspected raw/source-display answer cells unless a requested conversion is source-backed.",
    "Source display exactness: preserve internal spaces and punctuation in requested names/codes/abbreviations; do not prettify source display strings.",
    "Blank row preservation: full source vectors keep blank/all-null rows unless the task explicitly asks for non-null, valid, available, or filtered records.",
    "Document blank-row audit: preserve blank requested cells for genuine source records, but first exclude profiler rows that are only section headers, overview/range summaries, metadata, or other non-observation rows.",
    "Event tie ordering: when multiple events share the same final timestamp, break ties with source/event id or original source order, not arbitrary row order.",
    "Numeric CSV cells: for numeric answer values, write plain numeric strings without thousands separators unless the question asks for display-form text.",
    "No invented outlier filters: do not discard a source-backed numeric max/min with an arbitrary cutoff or anomaly judgment unless task-local evidence marks it invalid.",
    "No unsupported rollups: country, industry, domain, or table-scope words do not authorize summing lower-grain rows when the requested source field already exists.",
    "Aggregate absence: if no source-backed total/overall row exists, do not invent one by summing lower-grain rows unless aggregation is explicitly requested.",
    "Metric label vs row scope: broad words such as national, domestic, country, industry, global, or total can be part of a source metric/source name; classify them before changing row grain or inventing an aggregate.",
    "Natural-language noun evidence: amount/value/size/data, 金额/数值/金额大小, people/persons/人数/多少人 name the metric or entity domain, but do not by themselves select latest/current, non-null-only, distinct, aggregate, or one-row grain.",
    "Count grain: compare result-row `COUNT(*)` with distinct-entity counts before choosing; nouns like people/companies or wording like 多少人 do not imply distinct by themselves.",
    "Count coverage: for threshold/count questions, count the full qualifying source population; do not count only rows whose values your parser successfully extracted unless missing rows are source-proven non-qualifying.",
    "Count grain final choice: if a result table, report preview, example SQL, or active panel exposes record/result-row count for the same filter, prefer it over distinct entities unless the requested count is explicitly unique/independent/deduplicated.",
    "Event/history counts: repeated rows for the same company/person/fund still count as source records unless the task explicitly asks for unique entities.",
    "Grouped counts: for grouped answers, audit grouped `COUNT(*)` and grouped distinct-entity counts side by side; do not output distinct counts just because the group contains companies, people, funds, or managers.",
    "Aggregate output shape: multiple requested scalar aggregates usually belong in one wide row with one column per aggregate; use `metric,value` rows only when that row dimension is requested.",
    "Boundary audit: if a threshold/cutoff comes from a sample or boundary row, compare strict and inclusive operators before finalizing.",
    "Video scope: classify clues as selected setting, visible result/export row, preview sample, boundary example, summary metric, or unavailable state before expanding scope.",
    "Video displayed-value answer: when the question asks according to the video/detail page for one named entity and the requested labels and cells are visible, finalize those visible values; pending export only affects hidden full-list scope.",
    "Unresolved video predicates: do not weaken an unread threshold, batch, or standard to non-null rows, field presence, all broad-period rows, or a natural field comparison without source/video support.",
    "Annual/batch video scope: identify the selected setting first; years inside preview rows are not automatically the configured batch.",
    "Batch row scope: if a video or source defines multiple snapshots/rows for a batch, keep all selected rows unless it asks for a representative, latest, year-end, aggregate, or single snapshot.",
    "Period setting vs exact date: a configured year/batch/window usually filters the source period; do not require exact preview dates unless the question asks for those exact dates.",
    "Timestamp tie-breaks: for latest/last event ties, avoid descending ids unless local evidence says larger ids are later; prefer source order or ascending event/source row id.",
    "Source unit preservation: a source unit label usually describes the stored values; do not divide or multiply direct source numbers unless local evidence says the stored scale differs.",
    "Normalized comparison vs final value: if units are normalized only to choose max/min, write the selected row's raw requested value in the final CSV unless normalized output is requested.",
    "Exact metric/window: do not substitute a semantically nearby return, rate, amount, or performance field for a requested source field or time window; verify the exact metric/window owner before finalizing.",
    "After source-backed rows/columns are known, run only checks that can change the CSV, then finalize instead of broadening for reassurance.",
    "Data-record column economy: when the question names specific metrics or attributes, output only those named fields; do not export every source-table column just because it asks for data records.",
    "Blank source rows: for native field vectors, all-blank requested rows are still in-scope unless the question asks for non-null, available, valid, or filtered values.",
    "Movie-only run_task: use run_task only for focused video-snapshot questions; use grep_task/read_task/profile_document_source/run_python for text/source work.",
    "Movie-agent result reuse: after a successful movie-agent answer, reuse the visual rule and switch to source checks; do not ask the same movie question again.",
    "Movie delegation closure: after request-limit, timeout, token-limit, or no-useful-findings from run_task, close that movie-agent path before switching tools.",
    "Closed movie result reuse: when run_task returns reused_prior_result or reusable_prior_result, use that prior result as evidence instead of calling run_task again.",
    "If a tool returns the same context, parser shape, or request-limit error repeatedly, close that path and switch evidence strategy.",
    "Oversized parser stop: after a malformed or oversized run_python call, split into smaller artifact-writing steps instead of resending a long parser.",
    "Repeated Python loop stop: after a repeated-code warning, use the prior result or write genuinely different code; do not rerun the same payload.",
    "Reviewer retry scope: when review objects only to extra columns or CSV representation, reuse the accepted row artifact and change only the columns/format.",
    "Mechanical finalization recovery: after final rows/columns are known, invalid commit ids, blocked repeated calls, or validation retries should lead to corrected `complete_task`, not renewed source discovery.",
    "Retry handoff repair: when a previous-attempt handoff names a saved final candidate and reviewer objection, preserve unchallenged rows/values and repair only the challenged representation or finalization issue.",
    "Named source fallback: if task knowledge names a table/source that is absent from SQLite, grep the exact source/table hint across all source types before trying near-match proxy tables.",
    "Source availability audit: verify whether a named source is a SQLite table or document_source/table_hint before querying; a no-such-table error should route to document helpers, not near-match tables.",
    "Question-field ownership: if video UI labels and the user question use different words for a grouped field, inspect source_manifest/task_knowledge for source columns matching the question semantics (for example nature/type/category/status) before locking onto the video label.",
    "Source column search: use grep_task against source scope for exact or translated column names as well as table names; source hits include schema-column previews and can reveal the table that owns the requested field.",
    "Entity owner before field owner: a matching column name is not enough; the source table must also own the requested entity population, so do not answer a fund-company, fund, manager, patient, stock, or custodian question from a different entity table just because it has a tempting field.",
    "Document split rows: if dates/scope metadata, identity labels, and requested values appear in separate document sections, join them by stable record id before declaring values missing.",
    "Document field-vector population: for document-backed source vectors, identify the full source record population first, then left-join requested metric values; metric keyword hits alone are not the final row set.",
    "Nullable document vectors: when a document-backed field vector asks for data generally, preserve one row per source record and blank cells for missing requested values; do not shrink to only metric-bearing rows.",
    "Sparse document metric values: if exact values are found for only a few source records, output the full nullable vector instead of switching to preliminary/nearby metrics or looping on broader text patterns.",
    "Document sparse helpers: empty `_doc_key_values` or a small metric-hit count is not evidence that the answer is missing; inspect `_doc_records`, `_doc_paragraphs`, `_doc_numbers`, and split sections by stable ids.",
    "Document record bundling: for split prose documents, try `from dataagent_helper import bundle_doc_records_by_key, infer_document_record_key_candidates` and call `bundle_doc_records_by_key(doc_path)` before writing broad custom joins.",
    "Document vector helper: for direct document-backed field vectors, try `reconstruct_doc_field_vector(doc_path, target_terms, output_column=...)` and inspect unmatched rows before custom regex loops.",
    "Document reconstruction coverage: when identity rows and metric rows are split, build separate keyed artifacts and audit unmatched keys before finalizing a much smaller joined subset.",
    "Document inner-join risk: if a document join loses only a few otherwise in-scope keys, inspect those missing keys before treating the joined subset as complete.",
    "Document stable ids: record keys may be described as record, file, archive, registry, tracking code, unit, item, or their local-language equivalents; do not rely on one exact label.",
    "Document label-value separators: source prose may put a value after spaces, punctuation, local-language particles, or no separator; test extraction on snippets before applying it globally.",
    "Quoted display labels: for fund/security names in prose, use quoted-label candidates with target terms like 通称/简称/证券简称, and parse numeric metrics in a separate artifact joined by record_key.",
    "Document metric binding: when a record paragraph has many numbers, bind the answer value to the requested metric label and section; do not let record ids, counts, ranks, preliminary values, or other metric sections overwrite it.",
    "Label-bound extrema: for document max/min, build candidates bound to the requested label first; reject record ids, row numbers, counts, years, and neighboring-field numbers before taking extrema.",
    "Document total metric binding: for total/overall AUM or scale, prefer general total labels over subtype paragraphs and audit small first-number candidates against larger same-record total values before filtering.",
    "Stable join keys first: when helper tables expose source codes or internal ids, join by those keys before using fuzzy display-name matching.",
    "Document identity recovery: after code/id joins, recover metric-bearing records with missing or malformed ids by exact source-name joins before excluding them; audit duplicate names.",
    "Join key recovery: if filtered metric rows lack the downstream join key, search same-source code-map rows keyed by record_id before falling back to names.",
    "Output display owner: if the answer-side source table has the requested display field, output that field's source value rather than a lookup-side descriptive name.",
    "Short-name outputs: for short name, abbreviation, ticker, code, or symbol requests, prefer source fields explicitly named short/abbr/display/trading/market/security code over full/legal names.",
    "Display alias exactness: do not manually expand or prettify abbreviations; if a source display/abbr field exists, copy its exact stored string even when prose contains a longer descriptive name.",
    "Entity display outputs: for generic which-company/fund/security/entity answers, prefer the selected row's source display/common/abbreviated name over full/legal names unless the full name is requested.",
    "Document column-set audit: before saying a join key is unavailable, inspect distinct helper-table column sets from the named document, not just the first matching rows.",
    "Max/min completeness audit: count all rows with the requested numeric field before applying date/year completeness filters; year-bearing labels can answer year questions.",
    "Coverage audit before exclusion: if all inspected metric rows qualify but identity rows outnumber metric rows, inspect unmatched `_doc_records`/IDs before treating them as excluded.",
    "Document canonical tables: prefer cleaned document-level/index tables with stable row keys over page-local snippets when both expose the requested metric.",
    "Source-backed extrema: do not discard a requested max/min candidate only because its magnitude or unit label looks inconsistent; verify source unit and write the raw requested value unless conversion is asked.",
    "Document-backed sources: if a named source is not a SQLite table, search document_source entries before treating the source as unavailable.",
    "Document-source hit: once the named source is found as a document_source, inspect helper tables directly instead of repeatedly checking for a missing SQLite table.",
    "Document source ownership: after an exact document_source hit, keep helper/raw-text parsing scoped to that doc_path before searching unrelated documents.",
    "Document parsing: after a compound parser extracts zero rows, switch to separate field hit counts and keyed joins instead of retrying the same all-fields-in-one pattern.",
    "Document scalar fallback: empty parsed table rows do not prove missing; for scalar/max/min amounts, inspect document numbers with nearby label/date context before using proxies or empty output.",
    "No empty placeholder CSV: an empty final CSV is valid only for a source-backed empty result set; missing unreadable source values are an unresolved-source outcome, not a zero-row answer.",
)


@dataclass(frozen=True)
class AnalysisHint:
    title: str
    description: str
    reason: str
    exceptions: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutedAnalysisHint:
    hint: AnalysisHint
    score: float
    hint_id: str


@dataclass(frozen=True)
class HintAgentPack:
    selected_hint_ids: tuple[str, ...]
    task_specific_checks: tuple[str, ...]
    discarded_hint_ids: tuple[str, ...]
    risk_notes: tuple[str, ...]
    do_not_assume: tuple[str, ...]


@dataclass(frozen=True)
class _HintRouterState:
    model: Any
    collection: Any
    hints_by_id: dict[str, AnalysisHint]


ANALYSIS_HINTS: tuple[AnalysisHint, ...] = (
    AnalysisHint(
        title="Source-row field values",
        description=(
            "When the question asks to show, check, list, find, or return a source data field, preserve the source row "
            "population for that field. Keep blank/null requested cells and repeated values unless the question asks to "
            "filter, deduplicate, aggregate, summarize, rank, or select a smaller set."
        ),
        reason=(
            "Many benchmark answers are source-field vectors: the evaluator compares the requested column values, "
            "including blanks, row multiplicity, and source order."
        ),
        exceptions=(
            "Filter nulls only when non-null, valid, available, top/bottom, maximum/minimum, latest, or another selection "
            "criterion is explicit.",
            "Aggregate only when the question asks for a count, total, average, distribution, summary, ranking, or group.",
        ),
        checks=(
            "Compare `COUNT(*)` with `COUNT(requested_field)` before filtering blanks.",
            "If the final answer is a single requested source field, output that field only.",
            "If the source field has many rows, a one-row latest/max/min/profile answer is wrong unless the question asks for that selection.",
            "For time-series fields, no date in the question means all in-scope source rows, not the latest row.",
            "Do not silently change the task to 'rows with data' or 'non-null values' when the question asks for the "
            "field generally.",
            "Do not silently change the task to a country/national/overall total when the source already exposes the "
            "requested field at lower grain and no explicit aggregate instruction or exact aggregate row is present.",
            "A preview query may print non-null examples, but final code should re-query the full source field without "
            "`WHERE requested_field IS NOT NULL` unless non-null/available values are requested.",
            "If source-domain wording suggests a higher-level total but no source-backed total row exists, keep the "
            "native field vector instead of creating a derived aggregate.",
            "If preserving blanks, duplicates, or raw precision feels less human-friendly, still preserve them; the "
            "source vector is the answer unless task-local evidence requires a transformation.",
            "Do not sort, round, deduplicate, or drop blank cells unless a source-backed rule requires it.",
        ),
    ),
    AnalysisHint(
        title="Source value representation",
        description=(
            "When final cells come directly from source fields, keep the inspected source representation: full date/time "
            "strings, decimal scale, numeric precision, casing, and labels. Do not coerce timestamps to date-only values, "
            "floats to integers, or source strings to prettier labels unless task-local evidence asks for that conversion."
        ),
        reason="Correct row selection can still score poorly when source values are reformatted away from their stored form.",
        exceptions=(
            "Use a converted representation when the question asks for it, task knowledge defines the output format, or "
            "the source field is only an internal code that must be mapped by local evidence.",
        ),
        checks=(
            "Before finalizing a direct source column, compare the saved CSV values with the raw queried values.",
            "For date/time fields, keep visible time components when the source stores them.",
            "For numeric fields, avoid integer casts, rounding, or string cleanup unless a requested calculation requires it.",
            "For numeric answer cells copied from formatted document text, remove thousands separators while preserving "
            "the value and decimal precision.",
            "Treat source unit labels as metadata about the inspected values. Do not scale direct source values up or "
            "down merely because a unit label is visible.",
            "For direct REAL/float source fields, write queried source values through to the CSV instead of rebuilding "
            "the column from rounded Python literals or display-cleaned values.",
            "Do not remove binary-float-looking precision artifacts from source values unless the task explicitly asks "
            "for rounded presentation.",
        ),
    ),
    AnalysisHint(
        title="Metric label versus row scope",
        description=(
            "Broad scope words in a question, source name, metric label, table title, or document heading may describe "
            "the metric family or source owner rather than a row filter. Before changing row grain, classify whether "
            "words such as national, domestic, country, industry, global, total, overall, or market-wide are metric/source "
            "labels, requested output fields, row-scope filters, or explicit aggregation instructions."
        ),
        reason=(
            "A plausible human interpretation can turn a source-backed field vector into a missing national/overall row "
            "or an invented rollup even when the source records already own the requested metric values."
        ),
        exceptions=(
            "Use an aggregate or higher-level row when the question explicitly asks to aggregate, sum, total, average, "
            "summarize, group, or return an overall/national row.",
            "Use a higher-level row when the same source exposes an explicit total/overall/national record that matches "
            "the requested metric and output contract.",
        ),
        checks=(
            "First identify the native source record population and the exact requested metric/source label.",
            "For each broad scope word, write whether local evidence makes it a metric/source label, a row filter, an "
            "output column, or an aggregate instruction.",
            "If the requested metric is present for lower-grain source records, preserve that native row vector unless "
            "a source-backed aggregate row or explicit aggregation instruction exists.",
            "If no aggregate row is present, record the unsupported aggregate interpretation as an alternative decision "
            "instead of declaring the native records missing.",
            "Do not infer a national, domestic, country-wide, industry-wide, global, or overall row solely from the "
            "metric name, source title, table title, or domain wording.",
        ),
    ),
    AnalysisHint(
        title="Exact metric and window ownership",
        description=(
            "When the task names or implies a specific metric, rate, return window, amount field, or source column, "
            "verify the exact source owner before finalizing. A same-domain field with a similar label is a proxy, not "
            "the answer, unless task-local evidence says the fields are equivalent."
        ),
        reason=(
            "Many sources contain several related metrics at different windows or grains. Selecting a nearby field can "
            "produce a plausible table with zero matching answer values."
        ),
        exceptions=(
            "Use a mapped field when task knowledge, schema comments, source examples, or local documentation explicitly "
            "define it as the requested metric.",
        ),
        checks=(
            "Before writing the final CSV, name the exact source column, helper label, or document phrase that owns the requested metric/window.",
            "If multiple related fields exist, print their non-null counts and sample values side by side before choosing.",
            "Do not use broad labels such as return, performance, growth, amount, or rate when the question specifies a narrower window or source field.",
            "For direct field-vector requests, preserve the exact chosen source column's row population and blanks rather than switching to a more populated nearby field.",
            "If the exact requested metric cannot be located, treat that as unresolved source ownership rather than substituting a semantic neighbor.",
        ),
    ),
    AnalysisHint(
        title="Amount and size wording",
        description=(
            "Words such as amount, size, value, records, data, history, trend, 金额, 数值, 金额大小, 人数, or 多少人 "
            "usually name the requested metric or entity domain. They do not by themselves ask for "
            "min/max/latest/current/average/count profile rows, non-null-only rows, one-row scalar collapse, or "
            "distinct-entity grain."
        ),
        reason="A statistical profile can replace the requested source-field vector with extra unrequested columns.",
        exceptions=(
            "Return statistics when the question asks for maximum, minimum, latest, earliest, average, count, range, "
            "summary, distribution, comparison, or another derived statistic.",
        ),
        checks=(
            "Before creating profile rows, quote the wording that asks for each profile statistic.",
            "Do not infer latest/current from an unspecified time-series question; latest/most recent/current must be "
            "asked or source-defined.",
            "For Chinese noun phrases such as 金额大小, 数值, 人数, or 多少人, decide output shape and grain from "
            "source rows, examples, output contracts, active panels, and explicit selectors, not from the noun alone.",
            "If no statistic is requested, write the source field as the final CSV column.",
            "If a field has blank or null cells, preserve those cells unless valid/non-null/available values are requested.",
        ),
    ),
    AnalysisHint(
        title="Latest event tie-breaks",
        description=(
            "For last/latest/most recent event, procedure, treatment, diagnosis, order, or history questions, first "
            "select the maximum source timestamp. If several rows share that timestamp, resolve the tie from source "
            "order, event id, row id, or task-local ordering evidence instead of choosing an arbitrary row."
        ),
        reason=(
            "Event tables often contain multiple actions at the same recorded time. Sorting by timestamp alone, or by "
            "descending ids without evidence that larger ids are later, can select a different same-time event."
        ),
        exceptions=(
            "Use descending id order only when task-local documentation, schema notes, or source rows establish that "
            "larger ids represent later ordering within equal timestamps.",
        ),
        checks=(
            "Print all rows tied at the maximum timestamp before choosing the final event.",
            "Inspect source row order, event/procedure/treatment ids, cost/order fields, or rowid values as candidate "
            "tie-breakers.",
            "Prefer original source order or ascending event/source row id when no task-local evidence says larger ids "
            "are later within the same timestamp.",
            "Record the rejected same-time candidates in `alternative_decisions` when the tie-break can change the answer.",
            "Keep timestamp and id tie-breaker columns out of the final CSV unless the question asks to show them.",
        ),
    ),
    AnalysisHint(
        title="Entity display field selection",
        description=(
            "When a row selection returns an entity and the source exposes both full/legal names and short/common/display "
            "names, use the display-oriented source field for generic which-company, which-fund, or which-security "
            "answers unless the question asks for a full, legal, official, or registered name."
        ),
        reason=(
            "Source tables often store both a formal entity name and the shorter display value used as the answer label; "
            "returning the wrong representation can miss the requested answer even when the row selection is correct."
        ),
        exceptions=(
            "Use the full/legal/official name when that representation is requested or no display/common/abbreviated "
            "field exists for the selected row.",
        ),
        checks=(
            "Inspect candidate name fields for the selected row before finalizing an entity name.",
            "Prefer source fields whose names indicate abbreviation, short name, display name, common name, trading name, "
            "market name, ticker, symbol, or local equivalents.",
            "Keep selector metrics and context fields out of the final CSV unless requested.",
        ),
    ),
    AnalysisHint(
        title="Final answer column economy",
        description=(
            "The final CSV should contain only necessary answer columns. Dates, years, names, ids, join keys, sort "
            "metrics, source labels, and context fields stay internal unless requested as answer fields."
        ),
        reason="Extra context columns can make an otherwise correct value column score as a wrong answer.",
        exceptions=(
            "Include a context column when the question asks for it, when it is the group key of a grouped answer, or "
            "when the answer itself is a record-context pair.",
        ),
        checks=(
            "For each final column, point to question wording or task-local output-field guidance that requires it.",
            "In wording like 'of/for these records, show their X', treat the records as row scope and X as the answer.",
            "For which/who/which names/list-the-X questions, return the requested identifiers or names only; selector "
            "metrics, thresholds, ranks, dates, and filter fields stay internal unless the question asks to show them.",
            "For ordered or ranked lists, keep the ordering metric internal unless the question asks to display that "
            "metric value as an answer column.",
            "For one-column entity/name lists selected by a filter or standard, write distinct display values unless "
            "the question asks for source records, rows, cases, or occurrences.",
            "For count-only questions, do not add the counted entity, filter values, sample rows, or diagnostic columns "
            "to the final CSV.",
        ),
    ),
    AnalysisHint(
        title="Boundary and count-grain audit",
        description=(
            "For threshold, cutoff, standard, eligibility, qualification, or screening-count tasks, check both boundary "
            "inclusion and count grain before finalizing. Boundary examples can identify candidate values, but they do "
            "not prove whether equality is included or excluded."
        ),
        reason=(
            "A result can have the right source and field but fail because it includes the boundary row or collapses "
            "source records into distinct entities without evidence."
        ),
        exceptions=(
            "Skip the comparison only when task-local text or source output labels explicitly define the comparison "
            "operator and count grain.",
        ),
        checks=(
            "For numeric thresholds, compute compact counts for `<`, `<=`, `>`, and `>=` only around the candidate "
            "boundary when the operator is not explicit.",
            "For screening counts, compare `COUNT(*)` and `COUNT(DISTINCT entity_id)` under the same filters before "
            "choosing the final grain.",
            "Use distinct counts only when unique, distinct, deduplicated, independent, or one-row-per-entity wording "
            "modifies the requested count itself; help text or sample rows mentioning deduplication are not enough "
            "unless an active final result/output/statistic label owns that count.",
            "If a boundary row is shown as a sample, preview, included row, or nearest case, treat its equality status "
            "as unresolved until checked against panel labels, source output labels, or the visible configured result.",
            "Keep diagnostic comparison rows out of the final CSV unless the question asks for them.",
        ),
    ),
    AnalysisHint(
        title="Video configured standard scope lock",
        description=(
            "For video, dashboard, configuration, saved-plan, active-filter, eligibility, qualification, or configured "
            "standard tasks, classify each clue before expanding the row set: selected setting/filter, visible result "
            "or export row, boundary example, displayed summary metric, preview sample, unavailable/loading state, or "
            "background database evidence."
        ),
        reason=(
            "Configured-result questions often ask for the panel's visible or exported scope, not every database row "
            "matching one inferred predicate."
        ),
        exceptions=(
            "Use the full database row set when the video, question, task knowledge, or visible export says the "
            "configured result is the complete filtered table.",
            "Use a selected setting as a database filter when the setting itself is visible or task-local evidence "
            "defines it as the active rule for all result rows.",
        ),
        checks=(
            "Before a broad database query, write which evidence type owns the answer scope and why.",
            "Treat included, qualified, matched, rejected, or boundary rows as row-level evidence, not a threshold "
            "definition by itself, unless the setting or task text says the example defines the cutoff.",
            "If the threshold, cutoff, standard, or panel setting is referenced but not visible, use included rows, "
            "duplicated examples, minimum displayed values, and database distributions only as hypotheses to verify "
            "against active filter labels, source fields, and output shape.",
            "If visible result/export rows answer the question, use those rows as primary scope and query source data "
            "only to fill requested fields, verify units, or resolve identities.",
            "If the requested output is the displayed field value for one visible entity, a detail-card cell is answer "
            "evidence; do not demote it to a mere preview sample only because a later export task is pending.",
            "If the configured batch, active selection, or source-backed batch definition contains multiple snapshots "
            "or rows, preserve those rows as the answer scope unless task-local wording asks for a representative, "
            "latest, year-end, aggregate, or single snapshot.",
            "If a preview/export says rows are loading or estimated, visible rows are examples rather than complete "
            "scope unless the panel says otherwise.",
            "When the panel indicates hidden, loading, estimated, queued, or exported rows, do not finalize only the "
            "visible examples unless the question asks for shown examples.",
            "For hidden configured exports with visible included/qualified examples and one relevant numeric source "
            "field, test an inclusive lower-bound candidate from the visible example value when no explicit cutoff is "
            "available; record the cutoff ambiguity in `alternative_decisions`.",
            "If you expand from visible examples to hidden database rows, record the task-local evidence proving that "
            "the full database expansion is the requested result scope.",
            "Keep thresholds, selector metrics, status labels, and filter values out of the final CSV unless they are "
            "requested answer fields.",
        ),
    ),
    AnalysisHint(
        title="Count-only answer discipline",
        description=(
            "For how many/count/共有多少 questions, return the requested count only. Keep detail rows in artifacts unless "
            "the question also asks for the list."
        ),
        reason="Large detail tables can exhaust context after the count is already known.",
        checks=(
            "Before finalizing, name the count owner: visible summary metric, visible result-row label, example SQL "
            "grain, source row set, or explicitly selected entity grain.",
            "For configured scheme/filter counts where result-row and distinct-entity grains are both plausible, query "
            "COUNT(*) and COUNT(DISTINCT ...) side by side before finalizing.",
            "After the count pair is source-backed, choose by task-local grain labels and finalize; do not run broad "
            "distribution analysis unless it can change the active filters.",
            "For video/panel questions, prefer a directly displayed count or summary metric over a broader proxy "
            "database count only when the displayed metric clearly owns the requested grain.",
            "If a displayed histogram, bin table, or summary uses record count, row count, count(*), or 记录数 labels, "
            "preserve that record-count grain; a noun naming people, funds, companies, or other joined entities does "
            "not by itself make the count distinct.",
            "For grouped count outputs, compute grouped `COUNT(*)` and grouped distinct-entity counts in the same audit. "
            "If the group labels match but the counts differ, prefer `COUNT(*)` unless the requested count itself is "
            "explicitly unique, independent, deduplicated, or one row per entity.",
            "For configured scheme or dashboard count questions, words such as manager, person, people, 人, or 基金经理 "
            "do not resolve a conflict between visible independent-entity count and visible record/result-row count.",
            "Treat an independent/unique-entity summary as a competing grain when task knowledge, a result table, a "
            "report preview, or example SQL defines the same requested count as result rows, source records, or COUNT(*).",
            "If an active panel or report shows both an independent/unique count and a record/result count for the same "
            "filter, choose the record/result count for a generic how-many-satisfy answer unless the question attaches "
            "unique/independent/deduplicated wording to the requested count.",
            "When the question asks how many items satisfy a scheme, filter, or screening rule and does not explicitly "
            "ask for unique/independent entities, preserve the configured result-row or source-record count when that "
            "grain is exposed for the same active filters.",
            "A visible independent/unique label such as 独立经理数 is a separate summary metric unless the question asks "
            "for that exact metric; do not let it override a generic satisfy-the-filter count.",
            "Words such as people, managers, persons, 人, or 基金经理 are not explicit unique-count instructions by "
            "themselves; they only name the entity domain until task-local output labels define the count grain.",
            "Chinese count wording such as 多少人 usually names the entity domain, not the aggregation grain. Decide "
            "distinct-person versus result-record count from active output labels, example SQL, configured charts, and "
            "whether the same entity can independently qualify or fail across multiple source records.",
            "For event, history, change, schedule, subscription, share, or snapshot-style tables, repeated rows for the "
            "same entity remain countable source records unless unique/deduplicated wording is attached to the count.",
            "When task knowledge gives example SQL for the same count concept, preserve its aggregate grain such as "
            "COUNT(*) versus COUNT(DISTINCT ...) unless the current question or active panel explicitly overrides it.",
            "Use distinct-entity counts only when unique, distinct, deduplicated, independent, 独立, or one-row-per-entity "
            "wording is attached to the requested count itself.",
            "If result-row count and distinct-entity count are both source-backed and task-local labels do not resolve "
            "the grain after one focused comparison, state it as a source conflict in `alternative_decisions` if you "
            "finalize one grain.",
            "A supported zero is a valid count-only answer; do not remove filters or broaden to looser labels merely to "
            "avoid zero.",
            "After a count is source-backed and the required filters, label, and count grain have been checked, "
            "finalize instead of listing every matching row.",
        ),
    ),
    AnalysisHint(
        title="Threshold count coverage",
        description=(
            "For count questions controlled by a configured standard, threshold, eligibility line, admission line, "
            "screening rule, or filter, count the complete qualifying source population. Do not use the number of rows "
            "whose metric value was successfully extracted as the final count unless missing rows are source-proven "
            "outside the rule."
        ),
        reason=(
            "Document and video-configured count tasks can look solved when every extracted value qualifies, but a "
            "partial extractor may have skipped in-scope rows whose values need recovery or a different evidence surface."
        ),
        exceptions=(
            "Use extracted-value count directly when task-local evidence defines the export as populated-value rows, or "
            "when each missing source row has been inspected and shown not to qualify.",
        ),
        checks=(
            "Compare the candidate source population count, metric-bearing/extracted count, and qualifying count before finalization.",
            "If all extracted rows qualify but extracted rows are fewer than the candidate population, inspect unmatched "
            "rows instead of finalizing the extracted count.",
            "For video-configured filters, keep the visible operator and boundary separate from parser coverage; a "
            "correct threshold does not prove full row coverage.",
            "If values are split across document sections or helper tables, search unmatched keys by stable id/name "
            "before treating them as non-qualifying.",
            "Finalize a one-row count only after row coverage, operator/boundary, and count grain are all source-backed.",
        ),
    ),
    AnalysisHint(
        title="Bounded verification before finalization",
        description=(
            "After a candidate final row set, column set, count, or output artifact is source-backed, verify only the "
            "constraints that can change the CSV: source ownership, scope, filters, grain, requested columns, units or "
            "scale, and date or metric window."
        ),
        reason=(
            "Long tasks often lose a plausible answer when verification repeats the same checks or broadens into "
            "unrelated exploration instead of resolving named risks."
        ),
        exceptions=(
            "Continue analysis only when a named unresolved source, field, value, grain, null policy, precision rule, "
            "or reviewer objection could change final rows, columns, or cell values.",
        ),
        checks=(
            "For large source-field vectors, finalize after writing the artifact and checking row scope, requested "
            "columns, and source representation instead of debating helper columns.",
            "If `complete_task` or `run_python` fails mechanically, keep the row scope and output columns unchanged "
            "while fixing paths, imports, connections, or CSV writing.",
            "If a reviewer rejects only extra columns or representation, reload the successful candidate artifact and "
            "select the requested columns instead of rebuilding the source query or parser.",
            "If movie-agent `run_task` returns a request-limit error, timeout, or no useful findings, do not repeat "
            "the same visual question. Continue locally or finalize with the unresolved risk recorded.",
            "If closed `run_task` output includes `reused_prior_result` or `reusable_prior_result`, treat that block "
            "as the completed movie-agent answer and move to direct evidence work or finalization.",
            "If `read_task` rejects a file path or database path, first locate a valid grep_task ref; do not keep "
            "retrying guessed paths as read refs.",
            "If `read_task` returns a repeated-ref warning, use the earlier schema/context text and switch to focused "
            "run_python or finalization instead of reading the same ref again.",
            "If `run_python` reports repeated identical code, trust the warning. Either write a visibly different, "
            "minimal script or use the prior result; do not restate the intended fix and submit the same payload.",
            "After a repeated-code warning, use the prior evidence or a genuinely different script instead of "
            "continuing the loop.",
            "If `run_python` reports an oversized script, do not resend the same long parser. Split the work into "
            "small schema/sample, candidate-artifact, join/filter, and finalization calls.",
            "If document search returns a no-progress or budget advisor, trust it as a stop signal for that search path. "
            "Use prior evidence, inspect source catalog entries, switch to deterministic source checks, or finalize with "
            "the unresolved risk recorded in `alternative_decisions`.",
            "If two focused attempts repeat the same parser shape or row-count impasse, stop the loop and use "
            "`alternative_decisions` to record the unresolved risk unless a complete source-backed artifact is available.",
            "If a plausible alternative could still change rows or values, record it in `alternative_decisions` and "
            "explain why the finalized choice is still the best source-backed answer.",
        ),
    ),
    AnalysisHint(
        title="Fund performance field vectors",
        description=(
            "For mutual-fund performance questions asking for return, growth, yield, or 回报率/收益率 data such as "
            "RRSinceThisYear, RRThisWeek, RRThisMonth, RRInThreeMonth, RRInSixMonth, RRInSingleYear, or similar fields, "
            "return the requested source metric vector at its native row grain unless the question asks for a summary "
            "or displayed fund identities."
        ),
        reason=(
            "Adding fund names, dates, ids, or summary statistics to a direct metric-vector answer can change the scored "
            "content even when those fields were useful during inspection."
        ),
        exceptions=(
            "Include a fund name, code, date, or group key only when the question explicitly asks which fund, asks for a "
            "grouped table, or source output guidance defines that identifier as an answer column.",
        ),
        checks=(
            "Bind the metric to the requested time window, such as 今年以来/year-to-date versus week/month/quarter/year.",
            "After writing and verifying the metric vector artifact, finalize it in the next action; do not reopen "
            "whether helper identifiers should be added.",
            "Preserve the source field scale, precision, row order, and blank cells unless a task-local output rule says "
            "to transform them.",
        ),
    ),
    AnalysisHint(
        title="Preserve source display names",
        description=(
            "For requested names, abbreviations, labels, codes, titles, advisors, companies, funds, securities, schools, "
            "and people, copy the exact source display string. Do not strip suffixes, generic nouns, legal-form words, "
            "or domain labels unless the source field itself stores that shortened value."
        ),
        reason=(
            "The evaluator often matches the source display field exactly; a human-readable shortened alias can score as "
            "a different value."
        ),
        exceptions=(
            "Normalize only when the question asks for normalized names, when task knowledge defines a canonical output "
            "field with a different display form, or when source evidence explicitly says two forms are interchangeable "
            "for the requested output field.",
        ),
        checks=(
            "Before finalizing a name, compare the candidate against nearby source fields, section titles, key/value "
            "rows, and identity paragraphs.",
            "If a source field name contains `abbr`, `name`, `display`, `secuabbr`, `investadvisorabbrname`, or similar, "
            "return that exact value rather than a manually shortened alias.",
            "When the question asks for a short name, abbreviation, ticker, code, symbol, market name, trading name, or "
            "a local-language equivalent such as 简称, prefer source fields that explicitly encode that display form over "
            "full or legal names.",
            "For fund/security/company outputs, fields such as market_short_name, trading_short_name, short_name, "
            "SecuAbbr, ChiNameAbbr, abbreviation, display_name, or ticker-like code fields are stronger answer fields "
            "than full_name, legal_name, ChiName, or descriptive titles.",
        ),
    ),
    AnalysisHint(
        title="Aggregate grain requires evidence",
        description=(
            "Do not create a national, overall, total, or higher-level aggregate merely because the exact aggregate row "
            "is absent. Prefer the source rows that contain the requested field unless task-local evidence defines the "
            "aggregation."
        ),
        reason="Summing lower-grain rows can change source ownership and can double-count nested or mixed-grain records.",
        exceptions=(
            "Aggregate when the question explicitly asks to sum/group/count, or when source documentation states that "
            "the lower-grain rows are additive and are the intended source for the aggregate.",
        ),
        checks=(
            "Search for exact aggregate rows before deriving them.",
            "If a country, sector, table, or domain phrase only describes the table scope while the question asks to show "
            "records/data for one field, return that source field vector at its native row grain.",
            "Do not sum province, region, product, fund, company, or record rows into an overall answer unless the "
            "question asks for total/sum/aggregate or task-local evidence defines that rollup.",
            "If no aggregate row exists and no aggregation rule is given, record the derived aggregate as a rejected "
            "alternative and return source values when they are the best source-backed answer.",
        ),
    ),
    AnalysisHint(
        title="Document-backed named sources",
        description=(
            "If a question or task knowledge names a source that is missing as a SQLite table, check indexed documents "
            "and document helper tables for the same table hint before using a semantically similar table."
        ),
        reason="Some sources are present only as PDF/Markdown prose, and near-match tables can have different grain.",
        exceptions=("Use a near-match table only when local evidence says it is equivalent for the requested field.",),
        checks=(
            "Call `grep_task` with scopes=['source'] for the exact source name or its most specific literal terms, then `read_task` for a returned ref.",
            "Use `_doc_files`, `_doc_records`, `_doc_paragraphs`, `_doc_numbers`, and `_doc_key_values` to locate "
            "document-backed source rows.",
            "For split prose records, prefer the helper `bundle_doc_records_by_key(doc_path)` from `dataagent_helper` "
            "to reconstruct one row per logical record before writing custom `_doc_records`/`_doc_paragraphs` joins.",
            "Treat substitution from a different-grain table with only a similar name as a source conflict.",
        ),
    ),
    AnalysisHint(
        title="Document-backed field vectors",
        description=(
            "For document-backed questions that ask for one field or metric across source records, separate row "
            "population discovery from metric extraction. First identify the full in-scope source records, then "
            "left-join requested values by stable id, source order, or another inspected alignment key."
        ),
        reason=(
            "Keyword searches for the requested metric usually find value-bearing evidence, not the complete source row "
            "population. Finalizing only those hits can drop blank rows or records whose metric is described in another "
            "section."
        ),
        exceptions=(
            "Use only metric-bearing rows when the question explicitly asks for non-null, available, filtered, top/bottom, "
            "or thresholded records.",
        ),
        checks=(
            "Count the identity/source-record population and the metric/value population separately before finalization.",
            "Use `_doc_records`, `_doc_key_values`, named-document paragraphs, or another stable-key scan to "
            "build the source-record population instead of using only metric-label paragraphs.",
            "If `_doc_key_values` is empty or sparse, continue with `_doc_records`, `_doc_paragraphs`, and "
            "`_doc_numbers` for the same `doc_path`; sparse helpers are a parsing limitation, not missing-source proof.",
            "When identity and metric sections are split, call `bundle_doc_records_by_key(doc_path)` to get `record_key`, "
            "`paragraph_ids`, `section_titles`, and concatenated `text`; inspect `infer_document_record_key_candidates(doc_path)` "
            "if the chosen keys look sparse or wrong.",
            "For full field vectors, left-join values onto the full record population and preserve blank cells for "
            "in-scope records whose requested metric is absent or explicitly missing.",
            "Before preserving blank profiler rows, inspect their status, scope note, source text, and identity/date/value "
            "pattern. Exclude rows that are only generated section headers, overview/range summaries, metadata/context, "
            "or other non-observation rows; keep genuine source records with missing requested values blank.",
            "If a document record lacks the requested value after one bounded raw-text check, keep that record with a "
            "blank requested cell for field-vector questions; do not drop it or switch to another metric that has data.",
            "If exact requested values are found for only a small subset, write the full nullable vector with blanks for "
            "the rest rather than retrying broad text parsers, substituting preliminary/annualized/nearby metrics, or "
            "delegating extraction.",
            "Preserve source order, precision, and blank cells when the task asks for the field vector rather than a "
            "filtered list.",
            "If metric hits cover fewer records than the source population, inspect unmatched keys before deciding they "
            "are out of scope.",
            "A literal field-code or label search is a value-evidence query; do not let it define the complete row set by "
            "itself.",
            "When several metric/window phrases are present in the same bundled record, bind the final value to the "
            "requested window phrase before using it. Do not let five-year, ten-year, latest, current, daily, or generic "
            "performance values substitute for each other.",
        ),
    ),
    AnalysisHint(
        title="Document key-value evidence",
        description=(
            "When `read_task` shows a document-backed source has `_doc_key_values` but no parsed table rows, inspect "
            "the key/value helper rows before broad paragraph parsing. Key/value rows are often the right evidence for "
            "settings, dates, identifiers, company attributes, manager attributes, and single-value lookups."
        ),
        reason=(
            "Starting with all-paragraph text reconstruction after a key/value evidence pack already contains the "
            "requested value can create loops, partial extraction, or wrong-row evidence."
        ),
        exceptions=(
            "Use paragraph row reconstruction when the question asks for many rows or fields that are not represented "
            "by the key/value helper rows.",
        ),
        checks=(
            "Query `_doc_key_values` for the target entity name, target field name, synonyms, and the exact `doc_path` "
            "or table hint returned by `read_task`.",
            "For a single requested value, combine the key/value row with its nearby paragraph/context text and finalize "
            "when no competing candidate remains.",
            "Do not switch to a semantically similar structured table unless local evidence proves the same source and "
            "grain.",
        ),
    ),
    AnalysisHint(
        title="Generated prose record boundaries",
        description=(
            "For generated PDF/Markdown prose, identify record boundaries and stable ids before parsing values. Split "
            "multi-record paragraphs into record-sized segments. If one document section carries row dates, scope, "
            "units, or batch metadata and another carries requested metric values, join the sections by stable record "
            "id before deciding the value is unavailable."
        ),
        reason=(
            "Paragraph-level text parsing can join a date, entity, or metric from the wrong generated record, while same-row "
            "keyword searches can miss valid evidence when generated tables split row metadata from values."
        ),
        checks=(
            "Join split identity/metric sections by record id, unit id, inner code, item number, or another stable key.",
            "If available, start from `bundle_doc_records_by_key(doc_path)` rather than requiring the entity name and "
            "requested metric to co-occur in one paragraph.",
            "When a date or batch row has a stable id but no requested value, query value-bearing rows for the same id "
            "instead of searching for the date and field name in the same row.",
            "When identity labels, dates/windows, and metrics are split across helper rows, build a compact wide table "
            "keyed by stable id before filtering, ranking, or declaring a source missing.",
            "Do not finalize from a parser whose names, dates, or metric labels still contain trailing prose.",
        ),
    ),
    AnalysisHint(
        title="Fund company establishment evidence",
        description=(
            "For mutual-fund questions about fund company, advisor, investadvisor, or asset-management company "
            "establishment dates or founding attributes, document-backed outline sources may hold the answer as prose or "
            "key/value evidence rather than a normal table column."
        ),
        reason=(
            "These questions often need one attribute of a named company; broad reconstruction of all companies is "
            "unnecessary once the exact company's source-backed date or attribute is found."
        ),
        exceptions=(
            "Reconstruct all company rows only when the question asks for a complete list, distribution, or comparison "
            "across companies.",
        ),
        examples=(
            "Source names and hints such as `mf_investadvisoroutline`, investadvisor, fund company, advisor outline, "
            "establishment date, found date, or registered date should route to document key/value/prose inspection.",
        ),
        checks=(
            "Search document helpers with both the company/advisor name and establishment-date terms.",
            "Return the source display field for the company/advisor, such as `InvestAdvisorAbbrName`, preserving suffixes "
            "like fund/company/advisor when they appear in the source value.",
            "If the final answer asks only for the company name or only for the date, keep the other field out of the "
            "final CSV unless requested.",
            "After one exact company attribute is resolved, commit with `new_tasks=[]` unless a named ambiguity could "
            "change the value.",
        ),
    ),
    AnalysisHint(
        title="Document row reconstruction",
        description=(
            "When the requested rows exist only in PDF/Markdown prose, reconstruct rows deliberately instead of relying "
            "on one brittle parser. Persist candidate rows with paragraph/line ids, requested fields, and unresolved "
            "fields under OUTPUT_DIR."
        ),
        reason="A partial parser can miss rows, blank cells, source order, or unit/scale details while looking plausible.",
        exceptions=(
            "Use a small direct extraction only when the question asks for one value and evidence fully covers it.",
        ),
        checks=(
            "Inspect helper-table schemas before accessing tuple attributes; use dict/column access for pandas rows.",
            "Before writing a broad parser over `_doc_records` and `_doc_paragraphs`, try `bundle_doc_records_by_key(doc_path)` "
            "and parse its concatenated `text` per `record_key`.",
            "Test extraction logic on a literal snippet, then apply it to all candidate paragraphs.",
            "When extracting labeled ids or metrics from prose, allow label-value separators such as whitespace, colon, punctuation, local-language particles, and adjacent text; do not assume one exact separator.",
            "After extraction, compare the number of candidate record paragraphs with the number of extracted labeled values and inspect any missing snippets.",
            "If several numeric values appear for one record, save the chosen value with the nearby label phrase and reject record ids, ranks, counts, preliminary/corrected-away values, and values from other metric sections.",
            "If the same stable key appears in multiple document sections, choose the section whose heading or nearby label owns the requested metric before deduplicating or overwriting values.",
            "If candidate paragraphs or record ids outnumber extracted rows, inspect the missing rows before finalizing.",
            "Before finalization, print candidate row count, extracted row count, missing requested-field count, and "
            "scale/unit decisions.",
        ),
    ),
    AnalysisHint(
        title="Document helper table coverage",
        description=(
            "Generated document context can contain document-level/index tables, page-local snippets, and narrative "
            "paragraphs for the same records. Compare their key coverage before finalizing a filtered list, ranking, or "
            "top/bottom selection."
        ),
        reason=(
            "A page-local table may omit one or two valid records, while a cleaned index table can preserve stable "
            "record ids, source codes, and normalized metric labels needed for the answer."
        ),
        checks=(
            "When identity rows outnumber metric rows, inspect unmatched identity keys before excluding them.",
            "When all parsed metric rows satisfy the requested threshold, missing metric rows are unresolved evidence, "
            "not proof that the corresponding identity rows fail the threshold.",
            "Before finalizing a filtered document list that is only a few rows smaller than the identity/key population, "
            "print unmatched keys, query `_doc_records`/`_doc_key_values`, and inspect whether another helper section contains their "
            "requested metric or display field.",
            "For each unmatched key, use stable codes/names from record text or ID rows to search alternate structured "
            "sources; accept a completion only when the alternate field label/window matches the requested metric.",
            "If document-level/index and page-local tables both expose the requested metric, prefer the table with "
            "stable row keys and broader source-record coverage, then use snippets only to verify units or labels.",
            "When an amount cell has nearby unit words or explanatory notes, use that source unit for ranking and "
            "comparison instead of a bare normalized-looking number that contradicts the note.",
            "Save unmatched-key artifacts and inspect a compact sample before finalizing a row set that is only slightly "
            "smaller than the identity population.",
        ),
    ),
    AnalysisHint(
        title="Stable-code joins before fuzzy names",
        description=(
            "For joined answers, prefer stable source keys such as internal codes, security codes, archive ids, unit ids, "
            "or record ids over fuzzy name or abbreviation matching whenever helper tables expose those keys."
        ),
        reason=(
            "Document display names can be longer, translated, or descriptive, while downstream structured tables often "
            "store the exact requested abbreviation or label under a stable code."
        ),
        checks=(
            "Before fuzzy name matching, inspect whether both sides expose an internal id, security code, source code, "
            "record id, archive id, unit id, or another stable key.",
            "If filtered metric rows lack the downstream join key, search the same source for a record-id keyed code-map "
            "or identity table and carry that key into the join artifact.",
            "Inspect distinct helper-table column sets in the named document before concluding that a stable join key is "
            "unavailable.",
            "Use the lookup-side name only to find or verify the row; if the answer-side table owns the requested output "
            "display field, output that answer-side source value.",
            "When a stable-code join returns fewer rows than expected, compare unmatched keys once before falling back to "
            "display-name matching.",
            "Do not replace a source abbreviation with a longer document title unless the question asks for the longer "
            "title or the answer source lacks the requested display field.",
        ),
    ),
    AnalysisHint(
        title="Source-backed extremum values",
        description=(
            "For maximum/minimum/top/bottom questions over a source numeric field, treat extreme source-backed values as "
            "candidates to verify, not as outliers to discard merely because they are much larger, comma-formatted, or "
            "stored under a unit label."
        ),
        reason=(
            "The benchmark often expects the exact source row that owns the requested extremum; filtering it out as an "
            "outlier or scaling it into a different unit changes both the selected row and the final value."
        ),
        checks=(
            "Sort by a numeric normalization only for comparison, but keep the selected row's raw requested value for "
            "the final CSV unless the question requests a converted unit.",
            "Count all rows with the requested numeric field before filtering to rows with exact reporting dates; do not "
            "drop a winning row when a year-bearing period label is enough for the requested output.",
            "Do not require an exact reporting date when the question asks for a year and the same row has a source-backed "
            "fiscal year, year field, or year-bearing label.",
            "If one candidate is much larger than others, inspect its source row, unit label, and nearby context before "
            "discarding it.",
            "Do not add a cutoff such as a maximum plausible value or anomaly filter unless task-local evidence marks "
            "that row invalid, duplicated, out of scope, misparsed, or stored in a different unit that must be normalized.",
            "If a helper column name includes a unit, treat that as metadata about the source values unless local "
            "evidence says the stored cells use a different base unit.",
            "For superlatives, include only the requested winning field(s), not the selector metric, unless the question "
            "asks to display the selector metric too.",
        ),
    ),
    AnalysisHint(
        title="Label-bound document extrema",
        description=(
            "For document-backed maximum/minimum/top/bottom questions, build numeric candidates that are explicitly "
            "bound to the requested metric label, field name, table section, or same-record phrase before taking the "
            "extremum. Do not take min/max over every number mentioned near the document."
        ),
        reason=(
            "Generated document helper tables contain record ids, row numbers, dates, counts, neighboring fields, and "
            "other financial metrics. A global numeric min/max can select ids or unrelated small numbers instead of the "
            "requested metric."
        ),
        exceptions=(
            "Use a broader numeric search only as a diagnostic surface, then filter candidates back to the requested "
            "label/section before finalizing.",
        ),
        checks=(
            "For each requested metric, save candidates with raw value, nearby label text, section/title, record key, "
            "unit, and rejection reason for non-metric numbers.",
            "Reject numbers that are only record ids, row ids, page numbers, years/dates, ranks, counts, or values "
            "bound to a neighboring metric label.",
            "If the maximum looks plausible but the minimum is tiny, audit whether the tiny value is actually bound to "
            "the requested metric label before accepting it.",
            "Compute extrema separately for each requested metric; do not let candidates for one field overwrite another.",
            "Write the selected row's raw requested source value in the final CSV unless the question asks for unit "
            "conversion or a derived normalized value.",
        ),
    ),
    AnalysisHint(
        title="Record-id anchored document extraction",
        description=(
            "Some documents split one logical table across sections: identity paragraphs name the entity, later "
            "paragraphs give transaction fields, and still later paragraphs give before/after holdings. Use record ids, "
            "archive ids, item numbers, paragraph ids, and section titles as join keys across those sections."
        ),
        reason=(
            "Searching only the entity name can find the identity section but miss the metric section, because later "
            "paragraphs may mention only the record id and field values."
        ),
        exceptions=(
            "Use direct entity-name extraction when each paragraph already contains the entity and all requested fields.",
        ),
        checks=(
            "Persist record ids after filtering the target entity, code, company, security, or fund.",
            "Use `bundle_doc_records_by_key(doc_path)` to carry those record ids across identity, transaction, metric, "
            "and before/after holding paragraphs; do not require all requested evidence to appear in the same paragraph.",
            "Search later paragraphs for those record ids plus requested field synonyms rather than broad entity-only "
            "terms.",
            "When entity names and requested metrics are in different paragraphs, create separate record-id keyed "
            "artifacts for identities and metrics, then join them and inspect unmatched ids.",
            "If metric-bearing record ids greatly outnumber identity-bearing record ids, do not finalize the small "
            "joined subset. Inspect unmatched ids and repair the identity extraction with raw snippets, alternate name "
            "cues, or section-local record ids.",
            "For financial entities, identity cues may be phrased as short name, trading abbreviation, security "
            "abbreviation, official abbreviation, market name, common name, 简称, 交易简称, 证券简称, 官方简称, 名称进行交易, "
            "or 通称为. Use these only to extract display names for already matched record ids.",
            "Normalize quote characters such as “”, ‘’, 「」, and 『』 before extracting quoted display names. If a "
            "parser fails with a syntax or quoting error, switch to normalized strings or delimiter splits instead of "
            "resubmitting the same parser.",
            "Do not require the metric paragraph to repeat the entity name when a verified record id links it to the "
            "identity paragraph.",
            "Preserve rows with unresolved requested fields as blank cells when the source row is in scope.",
        ),
    ),
    AnalysisHint(
        title="Temporal-window metric labels",
        description=(
            "For rate/return/growth metrics in prose, bind each percent to the requested window: daily/today, week, "
            "month, quarter, three-month, six-month, year-to-date, annual, etc."
        ),
        reason="Generated paragraphs often mention several time windows near each other.",
        checks=(
            "Accept a percent only when nearby words name the requested window.",
            "Treat suspicious daily values as likely longer-window captures until verified.",
            "If the same extractor keeps mixing daily values with other numeric values, inspect one raw metric paragraph "
            "and switch to a narrower label-bound extraction rather than rerunning the broad extractor.",
            "If generated prose does not contain the configured field code literally, map the field code to nearby "
            "window wording such as on the day, recent trading day, today, or single-day, then join those metric "
            "paragraphs to identity paragraphs by stable record id.",
            "For configured export lists, build an identity map from record-id paragraphs first, then build a metric "
            "map from window-labeled metric paragraphs, join by record id, filter by the configured threshold, and sort "
            "by the configured metric. Do not finalize from identity paragraphs alone.",
            "For generated document exports, `bundle_doc_records_by_key(doc_path)` usually provides the record-id keyed "
            "identity/metric join table; parse fund names and metric labels from that bundled text before falling back "
            "to separate paragraph joins.",
            "If a nonempty joined export has fewer ids than the metric map, inspect unmatched metric ids once and "
            "broaden identity-name cues before finalizing.",
        ),
    ),
    AnalysisHint(
        title="Share-transfer pre-holding fields",
        description=(
            "For stock share-transfer questions asking pre-transfer holding quantity or ratio, map source fields such as "
            "`SumBeforeTran` and `PCTBeforeTran` to prose like held before the transaction, before-transfer shares, "
            "pre-transfer holding percentage, or percentage of total share capital before the transaction."
        ),
        reason=(
            "Document prose may describe transfer size first and transferor before/after holdings later. The requested "
            "pre-transfer fields are the before-holding values, not the transferred share amount or transferred-share "
            "ratio."
        ),
        exceptions=(
            "Use transfer amount and transfer-to-holder ratio only as a derived fallback when direct before-holding "
            "phrases are absent and the derivation is source-backed.",
        ),
        examples=(
            "Chinese cues include `交易前`, `在本次交易前`, `转让前`, `持有`, `占总股本`, `持股比例`, `出让前持股数量`, and `出让前持股比例`.",
        ),
        checks=(
            "After identifying the target security code, extract all in-scope transfer record ids in source order.",
            "For document-backed share-transfer prose, use `bundle_doc_records_by_key(doc_path)` so the security-code "
            "identity paragraph can be joined to the later transfer and before-holding paragraphs for the same record id.",
            "For each record id, look for the transferor before-holding paragraph and write `SumBeforeTran` and "
            "`PCTBeforeTran`; convert displayed percents like 1.55% to ratio form such as 0.0155 when the source field "
            "is a PCT/ratio field.",
            "Preserve the source precision for before-transfer quantities and ratios; do not round ratio fields to a "
            "short display percentage unless that display format is explicitly requested.",
            "Keep blank cells for rows whose before-holding quantity or ratio is explicitly missing.",
        ),
    ),
    AnalysisHint(
        title="Percentage and ratio scale",
        description=(
            "For percent, ratio, share, growth-rate, or proportion fields, inspect whether the source stores percent "
            "points such as `1.55` or fractional ratios such as `0.0155`. Preserve the source-field scale in the final "
            "CSV unless the question asks for display conversion."
        ),
        reason="Documents may say `1.55%` while a structured field or expected source representation stores `0.0155`.",
        exceptions=(
            "Keep percent points when source definitions or sample values show the field itself is stored on a 0-100 "
            "scale.",
        ),
        checks=(
            "Inspect min/max and representative values of comparable percent-like fields.",
            "For task-local field names such as PCT, ratio, share, or proportion, check whether the source field expects "
            "a fraction even when prose displays a percent sign.",
            "For filtering or threshold comparisons, convert the question/video threshold into the source field's scale "
            "before comparing; for example a 5% threshold becomes 0.05 for a fractional ratio field.",
            "Preserving source scale in the final CSV does not mean comparing a displayed percent threshold without "
            "unit conversion.",
            "Record the rejected scale in `alternative_decisions` before finalizing.",
        ),
    ),
    AnalysisHint(
        title="Fund manager scale source",
        description=(
            "For mutual-fund questions about a manager's management scale, distinguish person-level total scale from "
            "return/scale-by-period tables. A return-scale table with time intervals is not automatically equivalent to "
            "a person-level total net-value scale source."
        ),
        reason="The same manager can appear many times by fund type or time interval; substituting that grain can inflate counts.",
        exceptions=(
            "Use the return/scale table only when task-local evidence says its row grain and metric are the requested "
            "manager scale.",
        ),
        examples=(
            "A task-knowledge source like `mf_fmscaleanalysisn.totalfundnv` describes person-level total scale.",
            "`mf_fmretscaleanalysis.TotalAUM` is period/type return-scale context unless evidence proves equivalence.",
        ),
        checks=(
            "If the named person-level scale source is missing as a table, inspect document-backed source entries with `grep_task`.",
            "Do not deduplicate a period/type table into a person-level table without source-backed equivalence.",
        ),
    ),
    AnalysisHint(
        title="Movie configured result scope",
        description=(
            "For video tasks, distinguish panel settings, active annual/batch selections, visible result/export rows, "
            "boundary examples, displayed summary metrics, preview samples, unavailable states, and the full database."
        ),
        reason="A configured dashboard answer can differ from all database rows satisfying one inferred predicate.",
        checks=(
            "Classify the visible evidence type before choosing row scope.",
            "Use visible result rows or displayed summary metrics as primary evidence when they answer the question.",
            "For annual, batch, saved-plan, or configured-scope panels, identify the selected setting first; do not treat "
            "a few preview/sample rows as the complete batch unless the panel marks them as the full result/export.",
            "Do not use the year/date found inside preview rows as the active batch year unless the panel, selected "
            "setting, footer, or task-local note says that row field is the configured batch selector.",
            "If the question asks for the configured annual/batch/export result and the panel suggests hidden, queued, "
            "loading, estimated, or exported rows, reconstruct the full source-backed result set from the selected "
            "setting rather than returning only visible preview cards.",
            "When a visible preview table contains a Year/date column, do not assume those sample years are the selected "
            "annual batch. First look for the active batch setting or footer instruction; then query the source by that "
            "configured batch scope.",
            "Do not infer a hidden threshold from one boundary example without checking whether the final output should "
            "be unique entities, records, a visible preview, or a complete configured export.",
            "For binned numeric filters, use explicit included/excluded interval labels to find the transition boundary. "
            "If an interval is below-threshold/excluded and the next interval is included, test the shared edge between "
            "those intervals rather than the excluded interval's lower edge.",
            "For count grain, do not let a broad overview metric such as independent/unique override an active filtered "
            "chart or configured result that labels its counts as records/rows/items.",
            "If the panel says to refer to a setting that is not visible, treat the cutoff as unresolved rather than "
            "fully proven when reconstructing it from a qualifying row.",
            "If a database scan returns many more rows than the visible/configured evidence, pause and justify the "
            "scope change before finalizing.",
            "Use all database rows only when the video/question says the configured result is that full filtered table.",
        ),
    ),
)


def render_analysis_hints_section(
    *,
    heading: str = "## Analysis Hints",
    intro: str | None = None,
    hints: Sequence[AnalysisHint] = ANALYSIS_HINTS,
) -> str:
    if not hints:
        return ""
    lines = [heading]
    if intro is not None:
        lines.extend(["", intro])
    for hint in hints:
        lines.extend(["", f"### {hint.title}"])
        lines.append(f"- Description: {hint.description}")
        lines.append(f"- Reason: {hint.reason}")
        if hint.exceptions:
            lines.append("- Exceptions:")
            lines.extend(f"  - {item}" for item in hint.exceptions)
        if hint.examples:
            lines.append("- Examples:")
            lines.extend(f"  - {item}" for item in hint.examples)
        if hint.checks:
            lines.append("- Checks:")
            lines.extend(f"  - {item}" for item in hint.checks)
    return "\n".join(lines)


def render_analysis_hints_lite_section(
    *,
    heading: str = "## Analysis Hints",
    intro: str | None = None,
    hints: Sequence[AnalysisHint] = ANALYSIS_HINTS,
) -> str:
    if not hints:
        return ""
    lines = [heading]
    if intro is not None:
        lines.extend(["", intro])
    for hint in hints:
        lines.append(f"- {hint.title}: {hint.description}")
    return "\n".join(lines)


def render_short_analysis_hints_section(*, hints: Sequence[str] = ALWAYS_ON_SHORT_HINTS) -> str:
    if not hints:
        return ""
    lines = [
        "## Always-On Short Hints",
        "",
        (
            "These compact checks are always visible, even when the hint router selects a smaller task-specific set. "
            "Use them as a quick pre-finalization audit; full routed hints below take priority when present."
        ),
    ]
    lines.extend(f"- {hint}" for hint in hints)
    return "\n".join(lines)


def render_task_analysis_hints(
    *,
    query: str | None = None,
    full_top_k: int = DEFAULT_TASK_HINT_FULL_TOP_K,
    candidate_top_k: int = DEFAULT_TASK_HINT_CANDIDATE_TOP_K,
    model_config: ModelConfig | None = None,
) -> str:
    short_hints = render_short_analysis_hints_section()
    full_count = max(0, full_top_k)
    candidate_count = max(full_count, candidate_top_k)
    routed_hints = route_analysis_hints(query or "", top_k=candidate_count)
    if model_config is not None and routed_hints:
        synthesized = _render_hint_agent_section(
            query=query or "",
            routed_hints=routed_hints,
            model_config=model_config.hint_agent,
            mode="initial_task",
        )
        if synthesized:
            return "\n\n".join(part for part in (short_hints, synthesized) if part)

    full_hints = tuple(routed.hint for routed in routed_hints[:full_count])
    full_hint_titles = {hint.title for hint in full_hints}
    lite_hints = tuple(hint for hint in ANALYSIS_HINTS if hint.title not in full_hint_titles)

    if not full_hints:
        return short_hints

    lines = [
        "## Analysis Hints",
        "",
        (
            "Selected by the local Chroma embedding hint router from the question and task context. Apply the full "
            "hints as primary decision checks; use the remaining hint titles as a secondary checklist."
        ),
        "",
        "### Full hints",
    ]
    for routed in routed_hints[:full_count]:
        hint = routed.hint
        lines.extend(["", f"#### {hint.title}"])
        lines.append(f"- Match score: {routed.score:.3f}")
        lines.append(f"- Description: {hint.description}")
        lines.append(f"- Reason: {hint.reason}")
        if hint.exceptions:
            lines.append("- Exceptions:")
            lines.extend(f"  - {item}" for item in hint.exceptions)
        if hint.examples:
            lines.append("- Examples:")
            lines.extend(f"  - {item}" for item in hint.examples)
        if hint.checks:
            lines.append("- Checks:")
            lines.extend(f"  - {item}" for item in hint.checks)
    lines.extend(["", "### Other hint titles"])
    lines.append("; ".join(hint.title for hint in lite_hints) if lite_hints else "(none)")
    return "\n\n".join(part for part in (short_hints, "\n".join(lines)) if part)


def render_commit_analysis_hints(
    *,
    query: str | None = None,
    top_k: int = DEFAULT_COMMIT_HINT_TOP_K,
    candidate_top_k: int = DEFAULT_COMMIT_HINT_CANDIDATE_TOP_K,
    model_config: ModelConfig | None = None,
) -> str:
    routed_hints = route_commit_analysis_hints(query or "", top_k=max(top_k, candidate_top_k))
    if model_config is not None and routed_hints:
        synthesized = _render_hint_agent_section(
            query=query or "",
            routed_hints=routed_hints,
            model_config=model_config.hint_agent,
            mode="semantic_commit",
        )
        if synthesized:
            return synthesized

    if routed_hints:
        return render_analysis_hints_section(
            heading="Analysis Hints reminder:",
            intro=(
                "Selected by the local Chroma embedding hint router for the current commit context. Reapply these "
                "mandatory checks to source ownership, grain, final columns, null handling, and rejected alternatives."
            ),
            hints=tuple(routed.hint for routed in routed_hints[:top_k]),
        )
    return ""


def _render_hint_agent_section(
    *,
    query: str,
    routed_hints: Sequence[RoutedAnalysisHint],
    model_config: LLMRoleConfig,
    mode: str,
) -> str:
    pack = _synthesize_hint_pack(query=query, routed_hints=routed_hints, model_config=model_config, mode=mode)
    if pack is None:
        return ""

    selected = set(pack.selected_hint_ids)
    discarded = set(pack.discarded_hint_ids)
    if not selected and not pack.task_specific_checks and not pack.risk_notes and not pack.do_not_assume:
        return ""

    candidates_by_id = {routed.hint_id: routed for routed in routed_hints}
    lines = [
        "## Analysis Hints",
        "",
        (
            "Retrieved by the local Chroma hint router, then reranked by a hint agent. The operational guidance below is "
            "canonical hint text only; the hint agent may select hints but must not decide task facts or answers."
        ),
    ]
    if selected:
        lines.extend(["", "### Selected canonical hints"])
        for hint_id in pack.selected_hint_ids:
            routed = candidates_by_id.get(hint_id)
            if routed is None:
                continue
            lines.extend(
                [
                    "",
                    f"#### `{hint_id}` {routed.hint.title}",
                    f"- Retrieval score: {routed.score:.3f}",
                    f"- Description: {routed.hint.description}",
                    f"- Reason: {routed.hint.reason}",
                ]
            )
            if routed.hint.exceptions:
                lines.append("- Exceptions:")
                lines.extend(f"  - {item}" for item in routed.hint.exceptions)
            if routed.hint.examples:
                lines.append("- Examples:")
                lines.extend(f"  - {item}" for item in routed.hint.examples)
            if routed.hint.checks:
                lines.append("- Checks:")
                lines.extend(f"  - {item}" for item in routed.hint.checks)
    if discarded:
        lines.extend(["", "### Discarded retrieved hints"])
        for hint_id in pack.discarded_hint_ids:
            routed = candidates_by_id.get(hint_id)
            if routed is None:
                continue
            lines.append(f"- `{hint_id}` {routed.hint.title}")
    return "\n".join(lines)


def _synthesize_hint_pack(
    *,
    query: str,
    routed_hints: Sequence[RoutedAnalysisHint],
    model_config: LLMRoleConfig,
    mode: str,
) -> HintAgentPack | None:
    prompt = _hint_agent_user_prompt(query=query, routed_hints=routed_hints, mode=mode)
    try:
        content = _call_hint_agent(prompt, model_config=model_config)
        payload = _parse_hint_agent_json(content)
    except Exception:
        return None
    valid_hint_ids = {routed.hint_id for routed in routed_hints}
    selected_hint_ids = _validated_hint_ids(payload.get("selected_hint_ids"), valid_hint_ids, limit=3)
    if not selected_hint_ids:
        return None
    discarded_hint_ids = _validated_hint_ids(
        payload.get("discarded_hint_ids"),
        valid_hint_ids - set(selected_hint_ids),
        limit=6,
    )
    pack = HintAgentPack(
        selected_hint_ids=tuple(selected_hint_ids),
        task_specific_checks=tuple(_validated_text_items(payload.get("task_specific_checks"), limit=7)),
        discarded_hint_ids=tuple(discarded_hint_ids),
        risk_notes=tuple(_validated_text_items(payload.get("risk_notes"), limit=4)),
        do_not_assume=tuple(_validated_text_items(payload.get("do_not_assume"), limit=4)),
    )
    return pack


def _hint_agent_user_prompt(*, query: str, routed_hints: Sequence[RoutedAnalysisHint], mode: str) -> str:
    payload = {
        "mode": mode,
        "question_context_or_commit": _compact_text(query, limit=8_000),
        "retrieved_hints": [
            {
                "hint_id": routed.hint_id,
                "title": routed.hint.title,
                "retrieval_score": round(routed.score, 4),
                "description": _compact_text(routed.hint.description, limit=900),
                "reason": _compact_text(routed.hint.reason, limit=700),
                "exceptions": list(routed.hint.exceptions),
                "examples": list(routed.hint.examples),
                "checks": list(routed.hint.checks),
            }
            for routed in routed_hints
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _call_hint_agent(prompt: str, *, model_config: LLMRoleConfig) -> str:
    model = model_config.model
    timeout_seconds = model_config.model_request_timeout_seconds or HINT_AGENT_TIMEOUT_SECONDS
    timeout_seconds = min(timeout_seconds, HINT_AGENT_TIMEOUT_SECONDS)
    return agentic_completion_sync(
        model,
        content=prompt,
        system_prompt=HINT_AGENT_SYSTEM_PROMPT,
        seed=1024,
        max_tokens=model.max_tokens,
        timeout_seconds=timeout_seconds,
    )


def _parse_hint_agent_json(content: str) -> dict[str, Any]:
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
        raise ValueError("Hint agent output is not an object.")
    return payload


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


def _validated_text_items(value: object, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        text = _compact_text(str(item), limit=360) if isinstance(item, str) else ""
        if text and text not in items:
            items.append(text)
        if len(items) >= limit:
            break
    return items


def route_commit_analysis_hints(
    query: str, *, top_k: int = DEFAULT_COMMIT_HINT_TOP_K
) -> tuple[RoutedAnalysisHint, ...]:
    return route_analysis_hints(query, top_k=top_k)


def route_analysis_hints(query: str, *, top_k: int) -> tuple[RoutedAnalysisHint, ...]:
    clean_query = " ".join(query.split())
    if not clean_query or top_k <= 0 or not ANALYSIS_HINTS:
        return ()

    state = _hint_router_state()
    if state is None:
        return ()

    query_embedding = _query_embedding(state.model, clean_query)
    if not query_embedding:
        return ()

    try:
        result = state.collection.query(
            query_embeddings=[query_embedding],
            n_results=max(1, top_k),
            include=["distances"],
        )
    except Exception:
        return ()

    ids = _first_result_list(result.get("ids")) if isinstance(result, dict) else []
    distances = _first_result_list(result.get("distances")) if isinstance(result, dict) else []
    routed: list[RoutedAnalysisHint] = []
    for hint_id, distance in zip(ids, distances, strict=False):
        normalized_hint_id = str(hint_id)
        hint = state.hints_by_id.get(normalized_hint_id)
        if hint is None:
            continue
        routed.append(RoutedAnalysisHint(hint=hint, score=_distance_to_score(distance), hint_id=normalized_hint_id))
    return tuple(routed[:top_k])


def warm_analysis_hint_router() -> bool:
    """Build the embedding-backed hint router once before concurrent task execution."""
    return _hint_router_state() is not None


@lru_cache(maxsize=1)
def _hint_router_state() -> _HintRouterState | None:
    model_path = Path(os.environ.get(EMBEDDING_MODEL_PATH_ENV, DEFAULT_EMBEDDING_MODEL_PATH))
    if not model_path.exists():
        return None

    try:
        from chromadb import PersistentClient
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None

    try:
        model = SentenceTransformer(str(model_path))
        store_dir = _hint_vector_store_dir()
        store_dir.mkdir(parents=True, exist_ok=True)
        client = PersistentClient(path=str(store_dir), settings=Settings(anonymized_telemetry=False))
        collection = client.get_or_create_collection(
            name=HINT_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        existing_ids = _existing_collection_ids(collection)
        if existing_ids:
            collection.delete(ids=existing_ids)
        hint_ids = [_hint_id(index, hint) for index, hint in enumerate(ANALYSIS_HINTS)]
        embeddings = _passage_embeddings(model, [_analysis_hint_routing_text(hint) for hint in ANALYSIS_HINTS])
        if len(embeddings) != len(hint_ids):
            return None
        collection.add(
            ids=hint_ids,
            documents=[_analysis_hint_routing_text(hint) for hint in ANALYSIS_HINTS],
            embeddings=cast(Any, embeddings),
            metadatas=[{"title": hint.title} for hint in ANALYSIS_HINTS],
        )
    except Exception:
        return None

    return _HintRouterState(
        model=model,
        collection=collection,
        hints_by_id=dict(zip(hint_ids, ANALYSIS_HINTS, strict=True)),
    )


def _hint_vector_store_dir() -> Path:
    configured = os.environ.get(HINT_VECTOR_STORE_DIR_ENV)
    if configured:
        return Path(configured)
    return Path(gettempdir()) / "dataagent_hint_vector_store" / "e_v01"


def _hint_id(index: int, hint: AnalysisHint) -> str:
    slug = "-".join(hint.title.casefold().split())
    return f"hint-{index:03d}-{slug}"


def _existing_collection_ids(collection: Any) -> list[str]:
    try:
        result = collection.get(include=[])
    except Exception:
        return []
    ids = result.get("ids") if isinstance(result, dict) else None
    return [str(value) for value in ids] if isinstance(ids, list) else []


def _analysis_hint_routing_text(hint: AnalysisHint) -> str:
    parts = [
        hint.title,
        hint.description,
        hint.reason,
        *hint.exceptions,
        *hint.examples,
        *hint.checks,
    ]
    return "\n".join(part for part in parts if part)


def _passage_embeddings(model: Any, documents: Sequence[str]) -> list[list[float]]:
    try:
        embeddings = model.encode(
            [f"passage: {document}" for document in documents],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
    except Exception:
        return []
    return [_as_vector(embedding) for embedding in embeddings]


def _query_embedding(model: Any, query: str) -> list[float]:
    try:
        embedding = model.encode(f"query: {query}", show_progress_bar=False, normalize_embeddings=True)
    except Exception:
        return []
    return _as_vector(embedding)


def _as_vector(value: object) -> list[float]:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        return []
    vector: list[float] = []
    for item in value:
        if not isinstance(item, str | int | float):
            return []
        vector.append(float(item))
    return vector


def _first_result_list(value: object) -> list[Any]:
    if not isinstance(value, list) or not value:
        return []
    first = value[0]
    return first if isinstance(first, list) else []


def _compact_text(text: str, *, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    if limit <= 20:
        return clean[:limit]
    half = (limit - 5) // 2
    return clean[:half].rstrip() + " ... " + clean[-half:].lstrip()


def _distance_to_score(value: object) -> float:
    if not isinstance(value, int | float):
        return 0.0
    return max(0.0, 1.0 - float(value))
