from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from ..config.constants import REVIEWER_ERROR_MAX_ATTEMPTS
from ..core.text import compact_one_line, to_jsonable
from .base import (
    FinalCheckAdvisoryReviewer,
    FinalCheckReviewer,
    FinalCheckReviewInput,
    FinalReviewResult,
    FinalReviewWarning,
)


async def run_reviewers(
    review_input: FinalCheckReviewInput,
    reviewers: Iterable[FinalCheckReviewer],
    *,
    review_log_dir: Path | None = None,
    live_logger: Any | None = None,
    timeout_seconds: float | None = None,
    after_passed_reviewer: Callable[[str], None] | None = None,
) -> FinalReviewResult:
    passed_reviewer_summaries: list[str] = []
    for reviewer in reviewers:
        effective_review_input = _with_passed_reviewer_context(review_input, passed_reviewer_summaries)
        for attempt in range(1, REVIEWER_ERROR_MAX_ATTEMPTS + 1):
            started_at = datetime.now(UTC)
            started = perf_counter()
            _emit_live_review(
                live_logger,
                kind="blocking",
                reviewer=reviewer.name,
                status="start",
                review_input=effective_review_input,
                detail=_attempt_detail(attempt),
            )
            try:
                result = await _run_with_optional_timeout(
                    reviewer.review(effective_review_input),
                    timeout_seconds=timeout_seconds,
                )
            except Exception as error:
                elapsed_seconds = round(perf_counter() - started, 3)
                will_retry = attempt < REVIEWER_ERROR_MAX_ATTEMPTS
                _append_review_log(
                    review_log_dir,
                    review_input=effective_review_input,
                    payload={
                        "kind": "blocking",
                        "reviewer": reviewer.name,
                        "status": "error",
                        "passed": False,
                        "started_at": started_at.isoformat(),
                        "elapsed_seconds": elapsed_seconds,
                        "attempt": attempt,
                        "max_attempts": REVIEWER_ERROR_MAX_ATTEMPTS,
                        "will_retry": will_retry,
                        "error": {
                            "type": type(error).__name__,
                            "message": str(error),
                        },
                    },
                )
                _emit_live_review(
                    live_logger,
                    kind="blocking",
                    reviewer=reviewer.name,
                    status="error",
                    review_input=effective_review_input,
                    elapsed_seconds=elapsed_seconds,
                    detail=f"{type(error).__name__}: {error} {_attempt_detail(attempt, will_retry=will_retry)}",
                )
                if will_retry:
                    continue
                if reviewer.fail_open_on_error:
                    break
                raise
            elapsed_seconds = round(perf_counter() - started, 3)
            _append_review_log(
                review_log_dir,
                review_input=effective_review_input,
                payload={
                    "kind": "blocking",
                    "reviewer": reviewer.name,
                    "status": "passed" if result.passed else "failed",
                    "passed": result.passed,
                    "started_at": started_at.isoformat(),
                    "elapsed_seconds": elapsed_seconds,
                    "attempt": attempt,
                    "max_attempts": REVIEWER_ERROR_MAX_ATTEMPTS,
                    "issues": [
                        {
                            "code": issue.code,
                            "message": issue.message,
                        }
                        for issue in result.issues
                    ],
                    "retry_message": None if result.passed else result.retry_message(),
                    "metadata": result.metadata,
                },
            )
            _emit_live_review(
                live_logger,
                kind="blocking",
                reviewer=reviewer.name,
                status="passed" if result.passed else "failed",
                review_input=effective_review_input,
                elapsed_seconds=elapsed_seconds,
                detail=None if result.passed else result.retry_message(),
            )
            if not result.passed:
                return result
            if after_passed_reviewer is not None:
                after_passed_reviewer(reviewer.name)
            passed_reviewer_summaries.append(_passed_reviewer_summary(reviewer.name, effective_review_input))
            break
    return FinalReviewResult(issues=[])


def _with_passed_reviewer_context(
    review_input: FinalCheckReviewInput, passed_reviewer_summaries: list[str]
) -> FinalCheckReviewInput:
    if not passed_reviewer_summaries:
        return review_input
    previous = (review_input.prior_review_history or "").strip()
    current = "\n".join(f"- {summary}" for summary in passed_reviewer_summaries)
    combined = "\n\n".join(part for part in [previous, "[current_run_passed_reviewers]\n" + current] if part)
    return replace(review_input, prior_review_history=combined)


def _passed_reviewer_summary(reviewer_name: str, review_input: FinalCheckReviewInput) -> str:
    columns = ", ".join(str(column) for column in review_input.columns) or "(no columns)"
    if reviewer_name == "output_field_llm":
        return (
            f"{reviewer_name} passed the current final column set and output-field representation "
            f"rows={len(review_input.rows)} columns=[{columns}]. Later reviewers should not require additional "
            "context/date/helper columns or overturn list/count grain, deduplication, duplicate preservation, or "
            "field-vector row-population choices merely from older diagnostic execution counts unless this review "
            "input contains concrete evidence that the accepted representation contradicts the requested answer."
        )
    return f"{reviewer_name} passed the current final table shape rows={len(review_input.rows)} columns=[{columns}]."


async def _run_with_optional_timeout(awaitable: Any, *, timeout_seconds: float | None) -> Any:
    if timeout_seconds is None:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_seconds)


def _attempt_detail(attempt: int, *, will_retry: bool = False) -> str:
    detail = f"attempt={attempt}/{REVIEWER_ERROR_MAX_ATTEMPTS}"
    if will_retry:
        detail += " retrying"
    return detail


async def run_advisory_reviewers(
    review_input: FinalCheckReviewInput,
    reviewers: Iterable[FinalCheckAdvisoryReviewer],
    *,
    review_log_dir: Path | None = None,
    live_logger: Any | None = None,
) -> list[FinalReviewWarning]:
    warnings: list[FinalReviewWarning] = []
    for reviewer in reviewers:
        started_at = datetime.now(UTC)
        started = perf_counter()
        _emit_live_review(
            live_logger,
            kind="advisory",
            reviewer=reviewer.name,
            status="start",
            review_input=review_input,
        )
        try:
            reviewer_warnings = await reviewer.review(review_input)
        except Exception as error:
            elapsed_seconds = round(perf_counter() - started, 3)
            _append_review_log(
                review_log_dir,
                review_input=review_input,
                payload={
                    "kind": "advisory",
                    "reviewer": reviewer.name,
                    "status": "error",
                    "passed": False,
                    "started_at": started_at.isoformat(),
                    "elapsed_seconds": elapsed_seconds,
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                },
            )
            _emit_live_review(
                live_logger,
                kind="advisory",
                reviewer=reviewer.name,
                status="error",
                review_input=review_input,
                elapsed_seconds=elapsed_seconds,
                detail=f"{type(error).__name__}: {error}",
            )
            raise
        warnings.extend(reviewer_warnings)
        elapsed_seconds = round(perf_counter() - started, 3)
        _append_review_log(
            review_log_dir,
            review_input=review_input,
            payload={
                "kind": "advisory",
                "reviewer": reviewer.name,
                "status": "warned" if reviewer_warnings else "passed",
                "passed": True,
                "started_at": started_at.isoformat(),
                "elapsed_seconds": elapsed_seconds,
                "warnings": [
                    {
                        "code": warning.code,
                        "message": warning.message,
                    }
                    for warning in reviewer_warnings
                ],
            },
        )
        _emit_live_review(
            live_logger,
            kind="advisory",
            reviewer=reviewer.name,
            status="warned" if reviewer_warnings else "passed",
            review_input=review_input,
            elapsed_seconds=elapsed_seconds,
            detail="; ".join(warning.message for warning in reviewer_warnings) if reviewer_warnings else None,
        )
    return warnings


def _append_review_log(
    review_log_dir: Path | None,
    *,
    review_input: FinalCheckReviewInput,
    payload: dict[str, Any],
) -> None:
    if review_log_dir is None:
        return
    review_log_dir.mkdir(parents=True, exist_ok=True)
    log_path = review_log_dir / f"{_safe_log_stem(review_input.final_execution_id)}.jsonl"
    record = {
        "final_execution_id": review_input.final_execution_id,
        "question": review_input.question,
        "final_title": review_input.final_title,
        "final_intent": review_input.final_intent,
        "columns": review_input.columns,
        "row_count": len(review_input.rows),
        "sample_rows": review_input.rows[:10],
        **payload,
    }
    log_path.open("a", encoding="utf-8").write(
        json.dumps(to_jsonable(record), ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def _safe_log_stem(value: str) -> str:
    text = value.strip() or "unknown-final-execution"
    return "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in text)


def _emit_live_review(
    live_logger: Any | None,
    *,
    kind: str,
    reviewer: str,
    status: str,
    review_input: FinalCheckReviewInput,
    elapsed_seconds: float | None = None,
    detail: str | None = None,
) -> None:
    if live_logger is None:
        return
    parts = [
        f"{kind} {status}",
        f"final={review_input.final_execution_id or 'unknown'}",
        f"rows={len(review_input.rows)}",
        f"cols={len(review_input.columns)}",
    ]
    if elapsed_seconds is not None:
        parts.append(f"elapsed={elapsed_seconds}s")
    if detail:
        parts.append(compact_one_line(detail, limit=180))
    live_logger.emit("REVIEW", reviewer, " ".join(parts))
