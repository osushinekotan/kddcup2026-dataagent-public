from __future__ import annotations

from pydantic import BaseModel, Field


class CompleteTaskOutput(BaseModel):
    reasoning_summary: str = Field(
        description=(
            "Brief summary of the analysis path. Do not include code, serialized payloads, or final answer rows."
        )
    )
