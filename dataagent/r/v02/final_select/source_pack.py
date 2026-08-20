from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..config.constants import (
    FINAL_SELECTION_COLUMN_SAMPLE_VALUES,
    FINAL_SELECTION_DISAGREEMENT_SAMPLE_VALUES,
    FINAL_SELECTION_INLINE_TABLE_MAX_ROWS,
    FINAL_SELECTION_SOURCE_PACK_CHAR_LIMIT,
)
from ..core.tables import TableOutput, normalize_cell
from ..core.text import truncate_middle
from ..verify.source_pack import (
    load_final_check_payload,
    load_finalization_code,
    load_pass_semantic_commits,
    load_task_evidence_notes,
)


class ColumnProfile(BaseModel):
    name: str
    row_count: int
    nonblank_count: int
    distinct_count: int
    samples: list[str]


class ColumnAgreement(BaseModel):
    left_column: str
    right_column: str


class ColumnDisagreement(BaseModel):
    left_column: str
    right_column: str
    left_only_values: list[str]
    right_only_values: list[str]


class ColumnDiff(BaseModel):
    left_label: str
    right_label: str
    agreed: list[ColumnAgreement]
    disagreements: list[ColumnDisagreement]
    left_only_columns: list[str]
    right_only_columns: list[str]
    row_counts: list[int]


class FinalSelectionCandidateInput(BaseModel):
    """pass outcome から組み立てる最終採用 judge 入力の1候補分。"""

    model_config = ConfigDict(frozen=True)

    pass_index: int
    table: TableOutput
    status: str
    prediction_path: str | None = None
    run_dir: str | None = None
    salvaged_error: str | None = None
    error: str | None = None
    final_check: dict[str, Any] | None = None
    finalization_code: dict[str, Any] | None = None
    semantic_commits: list[str] = Field(default_factory=list)
    verification_record: dict[str, Any] | None = None

    def label(self) -> str:
        return f"pass_{self.pass_index}"


class FinalSelectionSourcePack(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    output_goal: str | None
    knowledge: str | None
    evidence_notes: str = ""
    candidates: list[dict[str, Any]]
    diffs: list[ColumnDiff]
    rendered_tables: list[str]

    def render_for_agent(self) -> str:
        lines: list[str] = ["[question]", self.question.strip() or "(empty question)", ""]
        if self.output_goal:
            lines.extend(["[expected_output_goal]", self.output_goal.strip(), ""])
        if self.knowledge:
            lines.extend(["[task_knowledge]", self.knowledge.strip(), ""])
        if self.evidence_notes:
            lines.extend(["[task_evidence_notes]", self.evidence_notes.strip(), ""])
        for candidate, rendered_table in zip(self.candidates, self.rendered_tables, strict=True):
            lines.extend([f"[{candidate['label']}]", _render_candidate(candidate), "", rendered_table, ""])
        lines.extend(["[candidate_diffs]", _render_diffs(self.diffs)])
        return truncate_middle("\n".join(lines).strip(), limit=FINAL_SELECTION_SOURCE_PACK_CHAR_LIMIT)


def build_final_selection_source_pack(
    *,
    question: str,
    output_goal: str | None,
    knowledge: str | None,
    context_dir: Path,
    candidates: list[FinalSelectionCandidateInput],
) -> FinalSelectionSourcePack:
    ordered = sorted(candidates, key=lambda candidate: candidate.pass_index)
    return FinalSelectionSourcePack(
        question=question,
        output_goal=output_goal,
        knowledge=knowledge,
        evidence_notes=load_task_evidence_notes(context_dir),
        candidates=[_candidate_payload(candidate) for candidate in ordered],
        diffs=_build_pairwise_diffs(ordered),
        rendered_tables=[_render_table(candidate.table, label=candidate.label()) for candidate in ordered],
    )


def read_prediction_table(path: Path) -> TableOutput | None:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
    except (OSError, csv.Error):
        return None
    if not rows:
        return None
    return TableOutput(
        columns=[str(column) for column in rows[0]],
        rows=[[str(cell) for cell in row] for row in rows[1:]],
    )


def build_candidate_from_pass(
    *,
    pass_index: int,
    table: TableOutput,
    status: str,
    prediction_path: Path,
    run_dir: Path | None,
    salvaged_error: str | None,
    error: str | None,
    verification_record: dict[str, Any] | None,
) -> FinalSelectionCandidateInput:
    work_dir = run_dir / "work" if run_dir is not None else None
    return FinalSelectionCandidateInput(
        pass_index=pass_index,
        table=table,
        status=status,
        prediction_path=str(prediction_path),
        run_dir=str(run_dir) if run_dir is not None else None,
        salvaged_error=salvaged_error,
        error=error,
        final_check=load_final_check_payload(work_dir) if work_dir is not None else None,
        finalization_code=load_finalization_code(work_dir) if work_dir is not None else None,
        semantic_commits=load_pass_semantic_commits(work_dir) if work_dir is not None else [],
        verification_record=verification_record,
    )


def tables_equivalent(a: TableOutput, b: TableOutput) -> bool:
    return sorted(canonical_column_vectors(a)) == sorted(canonical_column_vectors(b))


def all_tables_equivalent(candidates: list[FinalSelectionCandidateInput]) -> bool:
    if len(candidates) < 2:
        return True
    first = candidates[0].table
    return all(tables_equivalent(first, candidate.table) for candidate in candidates[1:])


def canonical_column_vectors(table: TableOutput) -> list[tuple[str, ...]]:
    return [
        tuple(sorted(normalize_cell(row[index] if index < len(row) else "") for row in table.rows))
        for index in range(len(table.columns))
    ]


def build_column_diff(left: FinalSelectionCandidateInput, right: FinalSelectionCandidateInput) -> ColumnDiff:
    a = left.table
    b = right.table
    vectors_a = canonical_column_vectors(a)
    vectors_b = canonical_column_vectors(b)
    agreed: list[ColumnAgreement] = []
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    for index_a, vector_a in enumerate(vectors_a):
        for index_b, vector_b in enumerate(vectors_b):
            if index_b in matched_b:
                continue
            if vector_a == vector_b:
                agreed.append(ColumnAgreement(left_column=a.columns[index_a], right_column=b.columns[index_b]))
                matched_a.add(index_a)
                matched_b.add(index_b)
                break

    disagreements: list[ColumnDisagreement] = []
    leftover_a = [index for index in range(len(vectors_a)) if index not in matched_a]
    leftover_b = [index for index in range(len(vectors_b)) if index not in matched_b]
    for index_a in list(leftover_a):
        name_a = a.columns[index_a].strip().casefold()
        pair_index = next(
            (index_b for index_b in leftover_b if b.columns[index_b].strip().casefold() == name_a),
            None,
        )
        if pair_index is None:
            continue
        counter_a = Counter(vectors_a[index_a])
        counter_b = Counter(vectors_b[pair_index])
        disagreements.append(
            ColumnDisagreement(
                left_column=a.columns[index_a],
                right_column=b.columns[pair_index],
                left_only_values=_counter_samples(counter_a - counter_b),
                right_only_values=_counter_samples(counter_b - counter_a),
            )
        )
        leftover_a.remove(index_a)
        leftover_b.remove(pair_index)

    return ColumnDiff(
        left_label=left.label(),
        right_label=right.label(),
        agreed=agreed,
        disagreements=disagreements,
        left_only_columns=[a.columns[index] for index in leftover_a],
        right_only_columns=[b.columns[index] for index in leftover_b],
        row_counts=[len(a.rows), len(b.rows)],
    )


def _build_pairwise_diffs(candidates: list[FinalSelectionCandidateInput]) -> list[ColumnDiff]:
    diffs: list[ColumnDiff] = []
    for left_index, left in enumerate(candidates):
        for right in candidates[left_index + 1 :]:
            diffs.append(build_column_diff(left, right))
    return diffs


def _candidate_payload(candidate: FinalSelectionCandidateInput) -> dict[str, Any]:
    table = candidate.table
    payload: dict[str, Any] = {
        "label": candidate.label(),
        "pass_index": candidate.pass_index,
        "status": candidate.status,
        "salvaged": candidate.salvaged_error is not None or candidate.final_check is None,
        "salvaged_error": candidate.salvaged_error,
        "error": candidate.error,
        "prediction_path": candidate.prediction_path,
        "run_dir": candidate.run_dir,
        "columns": list(table.columns),
        "row_count": len(table.rows),
        "column_profiles": [profile.model_dump() for profile in _column_profiles(table)],
    }
    if candidate.verification_record is not None:
        payload["verification_after_this_pass"] = _compact_verification(candidate.verification_record)
    if candidate.semantic_commits:
        payload["semantic_commits"] = candidate.semantic_commits
    if candidate.finalization_code is not None:
        payload["finalization_code"] = _compact_finalization_code(candidate.finalization_code)
    final_check = candidate.final_check
    if final_check is None:
        payload["finalization_metadata"] = "(salvaged or missing; no finalization metadata)"
        return payload
    for key in (
        "final_title",
        "final_intent",
        "calculation_summary",
        "column_justifications",
        "alternative_decisions",
        "reasoning_summary",
        "warnings",
        "source_files",
    ):
        value = final_check.get(key)
        if value:
            payload[key] = value
    return payload


def _column_profiles(table: TableOutput) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    for index, name in enumerate(table.columns):
        cells = [row[index] if index < len(row) else "" for row in table.rows]
        nonblank = [cell for cell in cells if str(cell).strip()]
        head = cells[: FINAL_SELECTION_COLUMN_SAMPLE_VALUES // 2]
        tail = cells[-(FINAL_SELECTION_COLUMN_SAMPLE_VALUES - len(head)) :] if len(cells) > len(head) else []
        profiles.append(
            ColumnProfile(
                name=name,
                row_count=len(cells),
                nonblank_count=len(nonblank),
                distinct_count=len({normalize_cell(cell) for cell in cells}),
                samples=[str(cell) for cell in [*head, *tail]][:FINAL_SELECTION_COLUMN_SAMPLE_VALUES],
            )
        )
    return profiles


def _compact_verification(record: dict[str, Any]) -> dict[str, Any]:
    verdict = record.get("verdict") or {}
    return {
        "pass_index": record.get("pass_index"),
        "mode": record.get("mode"),
        "verifier_error": record.get("verifier_error"),
        "suspicious": verdict.get("suspicious"),
        "confidence": verdict.get("confidence"),
        "issues": verdict.get("issues") or [],
        "review_markdown": verdict.get("review_markdown") or "",
    }


def _compact_finalization_code(code: dict[str, Any]) -> dict[str, Any]:
    return {
        "execution_id": code.get("id"),
        "returncode": code.get("returncode"),
        "code": str(code.get("code") or "").strip(),
        "stdout": str(code.get("stdout") or "").strip(),
    }


def _render_candidate(candidate: dict[str, Any]) -> str:
    lines = [
        f"- pass_index: {candidate['pass_index']}",
        f"- status: {candidate['status']}",
        f"- salvaged: {candidate['salvaged']}",
        f"- columns: {candidate['columns']}",
        f"- row_count: {candidate['row_count']}",
    ]
    for key in ("salvaged_error", "error", "prediction_path", "run_dir", "finalization_metadata"):
        value = candidate.get(key)
        if value:
            lines.append(f"- {key}: {value}")
    verification = candidate.get("verification_after_this_pass")
    if verification:
        lines.append("- verification_after_this_pass:")
        for key, value in verification.items():
            if value:
                lines.append(f"  - {key}: {value}")
    for key in ("final_title", "final_intent", "calculation_summary", "reasoning_summary"):
        value = candidate.get(key)
        if value:
            lines.append(f"- {key}: {value}")
    for key in ("column_justifications", "alternative_decisions", "warnings", "source_files", "semantic_commits"):
        values = candidate.get(key)
        if values:
            lines.append(f"- {key}:")
            lines.extend(f"  - {item}" for item in values)
    finalization_code = candidate.get("finalization_code")
    if finalization_code:
        lines.append("- finalization_code:")
        for key in ("execution_id", "returncode"):
            lines.append(f"  - {key}: {finalization_code.get(key)}")
        code = str(finalization_code.get("code") or "").strip()
        if code:
            lines.extend(["  ```python", *[f"  {line}" for line in code.splitlines()], "  ```"])
        stdout = str(finalization_code.get("stdout") or "").strip()
        if stdout:
            lines.extend(["  stdout:", *[f"  {line}" for line in stdout.splitlines()]])
    lines.append("- column_profiles:")
    for profile in candidate["column_profiles"]:
        lines.append(
            f"  - `{profile['name']}`: rows={profile['row_count']}, nonblank={profile['nonblank_count']}, "
            f"distinct={profile['distinct_count']}, samples={profile['samples']}"
        )
    return "\n".join(lines)


def _render_table(table: TableOutput, *, label: str) -> str:
    if len(table.rows) > FINAL_SELECTION_INLINE_TABLE_MAX_ROWS:
        return (
            f"[{label}_table]\n(row_count={len(table.rows)} exceeds inline limit; see column_profiles above and read "
            f"`{label}.csv` under OUTPUT_DIR with run_python when exact rows matter)"
        )
    lines = [f"[{label}_table]", ",".join(table.columns)]
    lines.extend(",".join(str(cell) for cell in row) for row in table.rows)
    return "\n".join(lines)


def _render_diffs(diffs: list[ColumnDiff]) -> str:
    if not diffs:
        return "(only one candidate)"
    sections: list[str] = []
    for diff in diffs:
        lines = [
            f"- compare: {diff.left_label} vs {diff.right_label}",
            f"  row_counts: {diff.left_label}={diff.row_counts[0]}, {diff.right_label}={diff.row_counts[1]}",
        ]
        if diff.agreed:
            lines.append("  agreed_columns:")
            lines.extend(f"    - `{item.left_column}` == `{item.right_column}`" for item in diff.agreed)
        if diff.disagreements:
            lines.append("  disagreeing_columns:")
            for item in diff.disagreements:
                lines.append(
                    f"    - `{item.left_column}` vs `{item.right_column}`: "
                    f"{diff.left_label}-only {item.left_only_values} / "
                    f"{diff.right_label}-only {item.right_only_values}"
                )
        if diff.left_only_columns:
            lines.append(f"  {diff.left_label}_only_columns: {diff.left_only_columns}")
        if diff.right_only_columns:
            lines.append(f"  {diff.right_label}_only_columns: {diff.right_only_columns}")
        if not diff.disagreements and not diff.left_only_columns and not diff.right_only_columns:
            lines.append("  (no column-level disagreement detected beyond row ordering)")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _counter_samples(counter: Counter[str]) -> list[str]:
    samples: list[str] = []
    for value, count in counter.most_common():
        samples.extend([value] * min(count, 2))
        if len(samples) >= FINAL_SELECTION_DISAGREEMENT_SAMPLE_VALUES:
            break
    return samples[:FINAL_SELECTION_DISAGREEMENT_SAMPLE_VALUES]
