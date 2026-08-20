from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..config import ModelConfig
from ..config.constants import DEFAULT_RUN_PYTHON_TIMEOUT_SECONDS


class AgentDeps(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    question: str
    difficulty: str
    task_dir: Path
    context_dir: Path
    output_dir: Path
    llm_config: ModelConfig
    work_dir: Path | None = None
    semantic_memory_dir: Path | None = None
    knowledge: str | None = None
    output_goal: str | None = None
    attempt_handoff: str | None = None
    # NOTE: 二週目 run 専用の追加コンテキスト。一週目では None にして p.v03 とプロンプトを同一に保つ
    second_pass_briefing: str | None = None
    live_logger: Any | None = None
    python_timeout_seconds: int = DEFAULT_RUN_PYTHON_TIMEOUT_SECONDS

    def resolved_work_dir(self) -> Path:
        return self.work_dir or self.output_dir / "work"

    def resolved_semantic_memory_dir(self) -> Path:
        return self.semantic_memory_dir or self.resolved_work_dir() / "semantic_memory"
