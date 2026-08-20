from __future__ import annotations

from typing import Literal, cast

from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput

from ..agent.deps import AgentDeps
from ..agent.tools.run_python import render_run_python_markdown
from ..agent.tools.run_python import run_python as execute_python
from ..config import ModelConfig
from ..config.constants import FINAL_SELECTION_VERIFICATION_CALL_LIMIT, FINAL_SELECTION_WARNING_LIMIT
from ..prompts.final_selection_agent import FINAL_SELECTION_SYSTEM_PROMPT
from .source_pack import FinalSelectionCandidateInput
from .verdict import FinalSelectionAnalysis, FinalSelectionVerdict


class FinalSelectionBudgetExhausted(RuntimeError):
    """警告を無視して tool call を続ける judge run を中断し、rescue 判定へ切り替える。"""


class FinalSelectionCallBudget:
    def __init__(
        self,
        *,
        call_limit: int = FINAL_SELECTION_VERIFICATION_CALL_LIMIT,
        warning_limit: int = FINAL_SELECTION_WARNING_LIMIT,
    ) -> None:
        self.call_limit = call_limit
        self.warning_limit = warning_limit
        self.executed_codes: list[str] = []
        self.warning_count = 0

    def gate(self, code: str) -> str | None:
        normalized_code = code.strip()
        if normalized_code in self.executed_codes:
            self._count_warning()
            return (
                "## Python Result\n\n- status: warning\n\nThis exact code already ran; it was not executed again. "
                "Use the earlier result as evidence. Your next call must be `complete_final_selection`."
            )
        if len(self.executed_codes) >= self.call_limit:
            self._count_warning()
            return (
                "## Python Result\n\n- status: warning\n\nThe verification budget is exhausted; no more code will "
                "be executed. Decide now from the evidence gathered so far and call `complete_final_selection`. "
                'If the evidence is inconclusive, choose the earliest pass with confidence "low".'
            )
        self.executed_codes.append(normalized_code)
        return None

    def _count_warning(self) -> None:
        self.warning_count += 1
        if self.warning_count > self.warning_limit:
            raise FinalSelectionBudgetExhausted(
                f"final-selection budget warnings exceeded {self.warning_limit}; the judge kept calling tools "
                "instead of complete_final_selection"
            )


def build_final_selection_agent(
    model_config: ModelConfig,
    candidates: list[FinalSelectionCandidateInput],
) -> Agent[AgentDeps, FinalSelectionVerdict]:
    allowed_passes = {candidate.pass_index for candidate in candidates}
    earliest_pass = min(allowed_passes)

    async def complete_final_selection(
        _ctx: RunContext[AgentDeps],
        analysis: FinalSelectionAnalysis,
        selected_pass_index: int,
        confidence: Literal["high", "medium", "low"],
        rationale: str,
    ) -> FinalSelectionVerdict:
        """Submit the final pass-selection verdict. Call this exactly once, after your comparison is done."""
        if selected_pass_index not in allowed_passes:
            raise ModelRetry(f"selected_pass_index must be one of {sorted(allowed_passes)}, got {selected_pass_index}.")
        if not rationale.strip():
            raise ModelRetry("rationale must not be empty; state the evidence behind the selected pass.")
        if selected_pass_index != earliest_pass and not analysis.decisive_evidence:
            raise ModelRetry(
                "Selecting a later pass over the stable baseline requires decisive_evidence. "
                f"If evidence is inconclusive, choose pass {earliest_pass}."
            )
        return FinalSelectionVerdict(
            analysis=analysis,
            selected_pass_index=selected_pass_index,
            confidence=confidence,
            rationale=rationale,
        )

    agent = cast(
        Agent[AgentDeps, FinalSelectionVerdict],
        Agent(
            model_config.final_select.build_model(),
            output_type=[ToolOutput(complete_final_selection, name="complete_final_selection")],
            deps_type=AgentDeps,
            system_prompt=FINAL_SELECTION_SYSTEM_PROMPT,
            retries=2,
        ),
    )

    budget = FinalSelectionCallBudget()

    @agent.tool
    def run_python(ctx: RunContext[AgentDeps], title: str, intent: str, code: str) -> str:
        """Run a short deterministic Python check against task data and candidate CSVs before selecting.

        Use this only for score-changing disagreements between candidate passes: base row populations, one disputed
        value traced to its raw source cell, unit/scale checks, duplicate rows, or whether a one-side-only column is
        required. Candidate tables are available as `pass_N.csv` under OUTPUT_DIR. Task sources are under
        CONTEXT_DIR; use `from dataagent_helper import load_paths, read_sqlite` with `?` params and
        `quote_identifier` for punctuated identifiers. Keep each script small and print compact evidence only.
        """
        warning = budget.gate(code)
        if warning is not None:
            return warning
        result = execute_python(ctx.deps, title=title, intent=intent, code=code, phase="verify")
        return render_run_python_markdown(result)

    return agent


RESCUE_NOTE = """
Rescue mode: verification tools are NOT available in this pass. Decide only from the provided source pack —
candidate tables, diffs, finalization metadata/code, semantic commits, and verifier reviews. Select an existing
pass. When the material is genuinely inconclusive, choose the earliest pass with confidence "low".
""".strip()


def build_rescue_selector(model_config: ModelConfig) -> Agent[None, FinalSelectionVerdict]:
    return cast(
        Agent[None, FinalSelectionVerdict],
        Agent(
            model_config.final_select.build_model(),
            output_type=FinalSelectionVerdict,
            system_prompt=f"{FINAL_SELECTION_SYSTEM_PROMPT}\n\n{RESCUE_NOTE}",
            retries=1,
        ),
    )
