from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FinalCheckReviewInput:
    question: str
    knowledge: str | None
    schema_profile: str | None
    columns: list[str]
    rows: list[list[str]]
    source_files: list[str]
    calculation_summary: str
    column_justifications: list[str]
    alternative_decisions: list[str] = field(default_factory=list)
    final_title: str = ""
    final_intent: str = ""
    reasoning_summary: str = ""
    warning_resolution: str | None = None
    final_execution_id: str = ""
    final_execution_evidence: str | None = None
    current_date: str | None = None
    prior_review_history: str | None = None
    evidence_profile: str | None = None
    evidence_use_summary: str | None = None
    expected_output_goal: str | None = None


@dataclass(frozen=True)
class FinalReviewIssue:
    code: str
    message: str


@dataclass(frozen=True)
class FinalReviewWarning:
    code: str
    message: str


@dataclass(frozen=True)
class FinalReviewResult:
    issues: list[FinalReviewIssue]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.issues

    def retry_message(self) -> str:
        details = " ".join(issue.message for issue in self.issues)
        return f"Final output review failed. {details} Fix the finalization inputs and call complete_task again."


class FinalCheckReviewer(ABC):
    name: str
    fail_open_on_error: bool = False

    @abstractmethod
    async def review(self, review_input: FinalCheckReviewInput) -> FinalReviewResult:
        raise NotImplementedError


class FinalCheckAdvisoryReviewer(ABC):
    name: str

    @abstractmethod
    async def review(self, review_input: FinalCheckReviewInput) -> list[FinalReviewWarning]:
        raise NotImplementedError
