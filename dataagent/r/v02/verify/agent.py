from __future__ import annotations

from typing import Literal, cast

from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput

from ..agent.deps import AgentDeps
from ..agent.tools.run_python import render_run_python_markdown
from ..agent.tools.run_python import run_python as execute_python
from ..config import ModelConfig
from ..config.constants import VERIFY_VERIFICATION_CALL_LIMIT, VERIFY_WARNING_LIMIT
from ..prompts.verify_agent import VERIFY_SYSTEM_PROMPT
from .verdict import VerificationVerdict


class VerifyBudgetExhausted(RuntimeError):
    """警告を無視して tool call を続ける judge run を中断し、rescue 判定へ切り替える。"""


class VerificationCallBudget:
    def __init__(
        self,
        *,
        call_limit: int = VERIFY_VERIFICATION_CALL_LIMIT,
        warning_limit: int = VERIFY_WARNING_LIMIT,
    ) -> None:
        self.call_limit = call_limit
        self.warning_limit = warning_limit
        self.executed_codes: list[str] = []
        self.warning_count = 0

    def gate(self, code: str) -> str | None:
        """実行してよければ None、代わりに返す警告文があればそれを返す。

        警告が warning_limit を超えたら VerifyBudgetExhausted を送出する (judge が警告を
        無視して同一 tool call を連打し usage limit まで空転した失敗モードへの対策)。
        """
        normalized_code = code.strip()
        if normalized_code in self.executed_codes:
            self._count_warning()
            return (
                "## Python Result\n\n- status: warning\n\nThis exact code already ran; it was not executed again. "
                "Use the earlier result as evidence. Your next call must be `complete_verification`."
            )
        if len(self.executed_codes) >= self.call_limit:
            self._count_warning()
            return (
                "## Python Result\n\n- status: warning\n\nThe verification budget is exhausted; no more code will "
                "be executed. Decide now from the evidence gathered so far and call `complete_verification`. If "
                'the evidence is inconclusive, submit suspicious=false with confidence "low".'
            )
        self.executed_codes.append(normalized_code)
        return None

    def _count_warning(self) -> None:
        self.warning_count += 1
        if self.warning_count > self.warning_limit:
            raise VerifyBudgetExhausted(
                f"verification budget warnings exceeded {self.warning_limit}; the judge kept calling tools "
                "instead of complete_verification"
            )


def validate_verdict(verdict: VerificationVerdict) -> VerificationVerdict:
    if verdict.suspicious and not verdict.issues:
        raise ModelRetry("suspicious=true requires issues: list each concrete defect you found with its evidence.")
    if verdict.suspicious and not verdict.review_markdown.strip():
        raise ModelRetry(
            "suspicious=true requires review_markdown: tell the second pass what to preserve and what to re-derive."
        )
    return verdict


def build_verify_agent(model_config: ModelConfig) -> Agent[AgentDeps, VerificationVerdict]:
    async def complete_verification(
        _ctx: RunContext[AgentDeps],
        suspicious: bool,
        confidence: Literal["high", "medium", "low"],
        issues: list[str] | None = None,
        review_markdown: str = "",
    ) -> VerificationVerdict:
        """Submit the final verification verdict. Call this exactly once, after your checks are done.

        `suspicious` is true when you found either a concrete, evidence-backed defect in the prediction or an
        unresolved score-changing fork with concrete competing task-local evidence that an independent re-run should
        arbitrate. When true, `issues` must list each concrete defect or unresolved fork and `review_markdown` must
        tell the second pass what to preserve and what to re-derive. When there is no concrete competing evidence,
        submit suspicious=false with confidence "low".
        """
        return validate_verdict(
            VerificationVerdict(
                suspicious=suspicious,
                confidence=confidence,
                issues=list(issues or []),
                review_markdown=review_markdown,
            )
        )

    agent = cast(
        Agent[AgentDeps, VerificationVerdict],
        Agent(
            model_config.verify.build_model(),
            output_type=[ToolOutput(complete_verification, name="complete_verification")],
            deps_type=AgentDeps,
            system_prompt=VERIFY_SYSTEM_PROMPT,
            retries=2,
        ),
    )

    budget = VerificationCallBudget()

    @agent.tool
    def run_python(ctx: RunContext[AgentDeps], title: str, intent: str, code: str) -> str:
        """Run a short deterministic Python check against the task data before deciding.

        Use this only to verify a concrete doubt the metadata could not settle: the base row population, one
        suspicious value traced to its raw source cell (unit/scale/percent-vs-fraction), duplicates, or whether a
        column is required by the question. The prediction table is available as `prediction.csv` under OUTPUT_DIR.
        Task sources are under CONTEXT_DIR; use `from dataagent_helper import load_paths, read_sqlite` with `?`
        params, and `quote_identifier` for punctuated identifiers. Keep each script small and print only compact
        evidence.

        Hard limits: identical code is never executed twice, and at most a few verification runs are allowed in
        total. When a limit message appears, stop verifying and call `complete_verification` with the evidence you
        already have.
        """
        # NOTE: phase="verify" で解析フェーズ専用のゲート (doc-profiler/oversize) を迂回する代わりに、
        # 同一コード反復と検証回数はここで打ち切る (q.v01 で judge が予算を食い潰した失敗モードへの対策)
        warning = budget.gate(code)
        if warning is not None:
            return warning
        result = execute_python(ctx.deps, title=title, intent=intent, code=code, phase="verify")
        return render_run_python_markdown(result)

    return agent


RESCUE_NOTE = """
Rescue mode: verification tools are NOT available in this pass. Decide only from the provided source pack — the
prediction metadata, column profiles, finalization code, and semantic commits. Mark suspicious=true when the
material itself shows a concrete defect (for example the column set contradicts the expected output goal, or the
finalization code visibly does not implement the claimed calculation), or when it records a score-changing fork with
concrete competing evidence that a second pass should independently arbitrate. When there is no concrete competing
evidence, submit suspicious=false with confidence "low".
""".strip()


def build_rescue_verifier(model_config: ModelConfig) -> Agent[None, VerificationVerdict]:
    # NOTE: 本 judge が予算/時間切れで落ちたとき用の単発判定。ツールなし・構造化出力のみ
    return cast(
        Agent[None, VerificationVerdict],
        Agent(
            model_config.verify.build_model(),
            output_type=VerificationVerdict,
            system_prompt=f"{VERIFY_SYSTEM_PROMPT}\n\n{RESCUE_NOTE}",
            retries=1,
        ),
    )
