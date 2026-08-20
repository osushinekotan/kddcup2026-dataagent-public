from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FinalSelectionAnalysis(BaseModel):
    """最終採用 judge の比較結果。"""

    consensus_points: list[str] = Field(default_factory=list)
    decisive_evidence: list[str] = Field(default_factory=list)
    rejected_options: list[str] = Field(default_factory=list)
    blind_spots: list[str] = Field(default_factory=list)


class FinalSelectionVerdict(BaseModel):
    analysis: FinalSelectionAnalysis
    selected_pass_index: int
    confidence: Literal["high", "medium", "low"]
    rationale: str
