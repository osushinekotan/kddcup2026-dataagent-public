from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class VerificationVerdict(BaseModel):
    """検証 agent の判定。suspicious=True の task が二週目 run の対象になる。"""

    suspicious: bool
    confidence: Literal["high", "medium", "low"]
    # suspicious=True のとき必須: 見つけた具体的な欠陥
    issues: list[str] = Field(default_factory=list)
    # 二週目 run に渡すレビュー: 何を維持し、何を再導出すべきか
    review_markdown: str = ""
