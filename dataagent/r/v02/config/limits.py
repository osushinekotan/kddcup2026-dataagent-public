from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.usage import UsageLimits

from .constants import (
    DEFAULT_MAX_REQUESTS,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_TOOL_CALLS_PER_RESPONSE,
    DEFAULT_MODEL_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_TASK_ATTEMPT_TIMEOUT_SECONDS,
    DEFAULT_TASK_RETRIES,
)


class RunLimits(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_requests: int | None = DEFAULT_MAX_REQUESTS
    max_tool_calls: int | None = DEFAULT_MAX_TOOL_CALLS
    max_tool_calls_per_response: int = Field(default=DEFAULT_MAX_TOOL_CALLS_PER_RESPONSE, ge=1)
    task_timeout_seconds: int | None = DEFAULT_TASK_ATTEMPT_TIMEOUT_SECONDS
    task_total_timeout_seconds: float | None = None
    model_request_timeout_seconds: int | None = DEFAULT_MODEL_REQUEST_TIMEOUT_SECONDS
    task_retries: int = Field(default=DEFAULT_TASK_RETRIES, ge=0, le=2)

    def to_usage_limits(self) -> UsageLimits:
        return UsageLimits(request_limit=self.max_requests, tool_calls_limit=self.max_tool_calls)

    def max_attempts(self) -> int:
        return self.task_retries + 1
