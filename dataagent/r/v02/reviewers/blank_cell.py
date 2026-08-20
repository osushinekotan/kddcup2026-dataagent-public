from __future__ import annotations

from ..core.tables import normalize_cell
from .base import (
    FinalCheckAdvisoryReviewer,
    FinalCheckReviewer,
    FinalCheckReviewInput,
    FinalReviewIssue,
    FinalReviewResult,
    FinalReviewWarning,
)


class EmptyResultReviewer(FinalCheckReviewer):
    name = "empty_result"

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        columns = [normalize_cell(column) for column in review_input.columns]
        if not columns:
            message = "The final CSV has no columns. Write a parseable CSV with at least one answer column."
            return FinalReviewResult(issues=[FinalReviewIssue(code="empty_result", message=message)])

        if not review_input.rows:
            column_text = ", ".join(columns)
            message = (
                "The final CSV has column headers but zero answer rows "
                f"(columns: {column_text}). This usually means a lookup, filter, join, or extraction failed. "
                "Fix the deterministic CSV code and call complete_task again with at least one data row."
            )
            return FinalReviewResult(issues=[FinalReviewIssue(code="empty_result", message=message)])

        return FinalReviewResult(issues=[])


class BlankCellAdvisoryReviewer(FinalCheckAdvisoryReviewer):
    name = "blank_cell_advisory"

    async def review(self, review_input: FinalCheckReviewInput) -> list[FinalReviewWarning]:
        return review_blank_cells(review_input)


def review_blank_cells(review_input: FinalCheckReviewInput) -> list[FinalReviewWarning]:
    if not review_input.rows:
        columns = [normalize_cell(column) for column in review_input.columns]
        column_text = ", ".join(columns) if columns else "(no columns)"
        message = (
            "The final CSV has column headers but zero answer rows "
            f"(columns: {column_text}). Before completing the task, verify whether the question truly has no matching "
            "answer rows. If this is caused by an overly strict exact match, failed lookup, accidental filter, "
            "precision mismatch, or missing join, fix the deterministic CSV code and call complete_task again. If "
            "zero rows are the legitimate answer, call complete_task again with a non-empty warning_resolution "
            "explaining the source evidence for the empty result."
        )
        return [FinalReviewWarning(code="empty_result", message=message)]

    columns = [normalize_cell(column) for column in review_input.columns]
    blank_counts = [0 for _ in columns]
    partial_blank_rows: list[int] = []
    all_blank_rows: list[int] = []

    for row_index, row in enumerate(review_input.rows):
        blanks = [
            column_index
            for column_index in range(len(columns))
            if column_index >= len(row) or normalize_cell(row[column_index]) == ""
        ]
        if not blanks:
            continue
        for column_index in blanks:
            blank_counts[column_index] += 1
        if len(blanks) == len(columns):
            all_blank_rows.append(row_index + 1)
        else:
            partial_blank_rows.append(row_index + 1)

    blank_columns = [
        f"{columns[index] or f'column_{index + 1}'}={count}" for index, count in enumerate(blank_counts) if count
    ]
    if not blank_columns:
        return []

    affected_rows = sorted({*partial_blank_rows, *all_blank_rows})
    row_preview = ", ".join(str(index) for index in affected_rows[:8])
    if len(affected_rows) > 8:
        row_preview += ", ..."

    if partial_blank_rows:
        message = (
            "Blank cells appear in the final CSV "
            f"({sum(blank_counts)} blank cells across {len(affected_rows)} rows; "
            f"columns: {', '.join(blank_columns)}; sample row numbers: {row_preview}). "
            "Before completing the task, verify whether these blanks are legitimate source values requested by the "
            "question or missing requested attributes introduced by an unmatched join/lookup or accidental "
            "left-join expansion. If they are failed lookups, fix the deterministic CSV code and call "
            "complete_task again. If they are legitimate source blanks, call complete_task again with a non-empty "
            "warning_resolution explaining why the warning is acceptable."
        )
    else:
        message = (
            "Fully blank rows appear in the final CSV "
            f"({len(all_blank_rows)} rows; sample row numbers: {row_preview}). "
            "Before completing the task, verify whether these blank rows are requested answer rows. If they are "
            "accidental empty records, remove them and call complete_task again. If they are legitimate, call "
            "complete_task again with a non-empty warning_resolution explaining why the warning is acceptable."
        )

    return [FinalReviewWarning(code="blank_cells", message=message)]
