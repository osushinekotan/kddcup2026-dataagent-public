from __future__ import annotations

from collections import Counter

from ..core.tables import normalize_cell
from .base import FinalCheckReviewer, FinalCheckReviewInput, FinalReviewIssue, FinalReviewResult


class SingleColumnDuplicateReviewer(FinalCheckReviewer):
    name = "single_column_duplicate"

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        return review_single_column_duplicates(review_input)


def review_single_column_duplicates(review_input: FinalCheckReviewInput) -> FinalReviewResult:
    if len(review_input.columns) != 1:
        return FinalReviewResult(issues=[])

    values = [normalize_cell(row[0]) for row in review_input.rows if row]
    duplicate_values = [value for value, count in Counter(values).items() if value and count > 1]
    if not duplicate_values or _has_duplicate_reason(review_input.alternative_decisions):
        return FinalReviewResult(issues=[])

    shown = ", ".join(f"`{value}`" for value in duplicate_values[:5])
    if len(duplicate_values) > 5:
        shown += ", ..."
    return FinalReviewResult(
        issues=[
            FinalReviewIssue(
                code="single_column_duplicate_rows",
                message=(
                    "The final table has one output column but repeats the same answer value(s): "
                    f"{shown}. If the question or task-local evidence requires unique/deduplicated entities, "
                    "deduplicate the final CSV. If the duplicate rows preserve source row, case, export, or "
                    "configured-result grain, call complete_task again with an `alternative_decisions` entry that "
                    "starts with `duplicate reason:` and explains why repeated one-column values are required."
                ),
            )
        ]
    )


def _has_duplicate_reason(alternative_decisions: list[str]) -> bool:
    prefix = "duplicate reason:"
    return any(_has_substantive_duplicate_reason(str(decision), prefix=prefix) for decision in alternative_decisions)


def _has_substantive_duplicate_reason(decision: str, *, prefix: str) -> bool:
    text = " ".join(decision.strip().split())
    if not text.lower().startswith(prefix):
        return False
    reason = text[len(prefix) :].strip()
    return len(reason.split()) >= 8
