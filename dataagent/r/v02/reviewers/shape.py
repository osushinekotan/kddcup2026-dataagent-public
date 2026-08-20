from __future__ import annotations

from ..core.tables import normalize_cell
from .base import FinalCheckReviewer, FinalCheckReviewInput, FinalReviewIssue, FinalReviewResult


class ShapeReviewer(FinalCheckReviewer):
    name = "shape"

    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        return review_shape(review_input)


def review_shape(review_input: FinalCheckReviewInput) -> FinalReviewResult:
    issues: list[FinalReviewIssue] = []
    normalized_columns = [normalize_cell(column) for column in review_input.columns]

    if not normalized_columns:
        issues.append(
            FinalReviewIssue(
                code="missing_columns",
                message="The final table has no columns; provide the requested answer column or columns.",
            )
        )

    blank_columns = [index for index, column in enumerate(normalized_columns) if not column]
    if blank_columns:
        issues.append(
            FinalReviewIssue(
                code="blank_column",
                message=f"Columns at positions {blank_columns!r} are blank; every output column needs a name.",
            )
        )

    duplicate_columns = sorted(
        {column for column in normalized_columns if column and normalized_columns.count(column) > 1}
    )
    if duplicate_columns:
        issues.append(
            FinalReviewIssue(
                code="duplicate_columns",
                message=f"Duplicate output columns {duplicate_columns!r} look suspicious; keep one column per answer field.",
            )
        )

    for row_index, row in enumerate(review_input.rows):
        if len(row) != len(normalized_columns):
            issues.append(
                FinalReviewIssue(
                    code="row_width_mismatch",
                    message=(
                        f"Row {row_index} has {len(row)} cells but the final table has {len(normalized_columns)} "
                        "columns; make every row match the column count exactly."
                    ),
                )
            )
            break

    if len(review_input.column_justifications) != len(normalized_columns):
        issues.append(
            FinalReviewIssue(
                code="justification_count_mismatch",
                message=(
                    f"column_justifications has {len(review_input.column_justifications)} entries for "
                    f"{len(normalized_columns)} columns; provide exactly one justification per output column in "
                    "column order."
                ),
            )
        )

    blank_justifications = [
        index for index, text in enumerate(review_input.column_justifications) if not str(text).strip()
    ]
    if blank_justifications:
        issues.append(
            FinalReviewIssue(
                code="blank_justification",
                message=(
                    f"Justifications at positions {blank_justifications!r} are blank; explain why each output column "
                    "is requested by the question or required source representation."
                ),
            )
        )

    return FinalReviewResult(issues=issues)
