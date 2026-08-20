from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_ai import capture_run_messages
from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage

from ..agent.deps import AgentDeps
from ..agent.output_goal import estimate_output_goal, render_output_goal
from ..agent.schema import CompleteTaskOutput
from ..config import ModelConfig, RunLimits
from ..context import PreparedTaskContext, prepare_task_context
from ..recovery import render_attempt_handoff
from ..reporting.run_log import (
    LiveLogWriter,
    TaskRunTimer,
    collect_live_agent_result,
    task_live_logger,
    write_attempt_aborted_marker,
    write_error_log,
)
from ..reporting.vllm_metrics import MetricsSnapshot, VLLMMetricsRecorder
from .final_check import FINAL_CHECK_FILENAME, FinalCheckMismatchError, load_final_check_table, read_work_csv_table
from .paths import EXP_NAME
from .tables import TableOutput
from .tasks import TaskSpec, load_task_knowledge

PRIVATE_ARTIFACT_ROOT = Path("/tmp/dataagent")


@dataclass(frozen=True)
class TaskAgentRun:
    result: Any
    messages: list[ModelMessage]
    usage: RunUsage | None
    output: CompleteTaskOutput
    run_id: str | None
    timer: TaskRunTimer
    attempt: int
    max_attempts: int
    log_dir: Path
    work_dir: Path
    final_table: TableOutput
    salvaged_error: str | None = None
    vllm_metrics: dict[str, Any] | None = None


@dataclass(frozen=True)
class SharedTaskInputs:
    prepared_context: PreparedTaskContext
    knowledge: str | None
    output_goal_text: str


async def prepare_shared_task_inputs(
    task: TaskSpec,
    *,
    run_artifact_dir: Path,
    model_config: ModelConfig,
) -> SharedTaskInputs:
    prepared_context = await asyncio.to_thread(prepare_task_context, task, run_artifact_dir / "task")
    knowledge = load_task_knowledge(prepared_context.context_dir)
    output_goal = await estimate_output_goal(
        model_config.hint_agent,
        question=task.question,
        knowledge=knowledge,
        artifact_path=run_artifact_dir / "output_goal.json",
    )
    output_goal_text = render_output_goal(output_goal)
    print(
        f"[{EXP_NAME}] output_goal task_id={task.task_id} expected_columns={output_goal.expected_column_count} "
        f"confidence={output_goal.confidence}",
        flush=True,
    )
    return SharedTaskInputs(
        prepared_context=prepared_context,
        knowledge=knowledge,
        output_goal_text=output_goal_text,
    )


async def run_task_agent(
    agent: Any,
    task: TaskSpec,
    *,
    output_dir: Path,
    run_artifact_dir: Path,
    shared_inputs: SharedTaskInputs,
    model_config: ModelConfig,
    dev: bool,
    limits: RunLimits,
    second_pass_briefing: str | None = None,
    metrics_recorder: VLLMMetricsRecorder | None = None,
    metrics_attribution: str = "shared_or_parallel",
) -> TaskAgentRun:
    run = _run_task_agent(
        agent,
        task,
        output_dir=output_dir,
        run_artifact_dir=run_artifact_dir,
        shared_inputs=shared_inputs,
        model_config=model_config,
        dev=dev,
        limits=limits,
        second_pass_briefing=second_pass_briefing,
        metrics_recorder=metrics_recorder,
        metrics_attribution=metrics_attribution,
    )
    if limits.task_total_timeout_seconds is None:
        return await run
    try:
        return await asyncio.wait_for(run, timeout=limits.task_total_timeout_seconds)
    except TimeoutError as error:
        raise TimeoutError(
            f"Task {task.task_id} exceeded total timeout {limits.task_total_timeout_seconds}s"
        ) from error


async def _run_task_agent(
    agent: Any,
    task: TaskSpec,
    *,
    output_dir: Path,
    run_artifact_dir: Path,
    shared_inputs: SharedTaskInputs,
    model_config: ModelConfig,
    dev: bool,
    limits: RunLimits,
    second_pass_briefing: str | None,
    metrics_recorder: VLLMMetricsRecorder | None,
    metrics_attribution: str,
) -> TaskAgentRun:
    max_attempts = limits.max_attempts()
    shared_work_dir = run_artifact_dir / "work"
    prepared_context = shared_inputs.prepared_context
    knowledge = shared_inputs.knowledge
    output_goal_text = shared_inputs.output_goal_text
    for attempt in range(1, max_attempts + 1):
        attempt_handoff = await render_attempt_handoff(
            run_artifact_dir,
            next_attempt=attempt,
            model_config=model_config,
        )
        deps = AgentDeps(
            task_id=task.task_id,
            question=task.question,
            difficulty=task.difficulty,
            task_dir=prepared_context.task_dir,
            context_dir=prepared_context.context_dir,
            output_dir=output_dir,
            llm_config=model_config,
            work_dir=shared_work_dir,
            semantic_memory_dir=shared_work_dir / "attempt_state" / f"attempt_{attempt}" / "semantic_memory",
            knowledge=knowledge,
            output_goal=output_goal_text,
            attempt_handoff=attempt_handoff,
            second_pass_briefing=second_pass_briefing,
        )
        timer = TaskRunTimer.start(task.task_id)
        print(
            f"[{EXP_NAME}] start task_id={task.task_id} attempt={attempt}/{max_attempts} "
            f"output_dir={output_dir} artifact_dir={run_artifact_dir} work_dir={shared_work_dir}",
            flush=True,
        )
        attempt_log_dir = run_artifact_dir / "logs" / f"attempt_{attempt}"
        metrics_before = await _capture_attempt_metrics_before(metrics_recorder, attempt_log_dir)
        with (
            task_live_logger(attempt_log_dir, task_id=task.task_id, enabled=dev) as live_logger,
            capture_run_messages() as messages,
        ):
            deps = deps.model_copy(update={"live_logger": live_logger})
            try:
                result = await _run_agent_attempt(
                    agent, task.question, deps=deps, live_logger=live_logger, limits=limits
                )
                final_table = load_final_check_table(deps, require_exists=True)
                vllm_metrics = await _capture_attempt_metrics_delta(
                    metrics_recorder,
                    attempt_log_dir,
                    before=metrics_before,
                    attribution=metrics_attribution,
                )
                return TaskAgentRun(
                    result=result,
                    messages=result.all_messages(),
                    usage=result.usage(),
                    output=result.output,
                    run_id=result.run_id,
                    timer=timer,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    log_dir=attempt_log_dir,
                    work_dir=deps.resolved_work_dir(),
                    final_table=final_table,
                    vllm_metrics=vllm_metrics,
                )
            except asyncio.CancelledError as error:
                write_attempt_aborted_marker(
                    attempt_log_dir,
                    timer=timer,
                    question=task.question,
                    difficulty=task.difficulty,
                    error=error,
                    limits=limits,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    work_dir=deps.resolved_work_dir(),
                )
                error_summary = f"{type(error).__name__}: {error}"
                final_table = _load_salvageable_final_table(deps, error_summary=error_summary)
                if final_table is not None:
                    print(
                        f"[{EXP_NAME}] salvage task_id={task.task_id} attempt={attempt}/{max_attempts} "
                        f"work_dir={deps.resolved_work_dir()} error={error_summary}",
                        flush=True,
                    )
                    return _salvaged_task_run(
                        messages=list(messages),
                        timer=timer,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        log_dir=attempt_log_dir,
                        work_dir=deps.resolved_work_dir(),
                        final_table=final_table,
                        error_summary=error_summary,
                    )
                write_error_log(
                    attempt_log_dir,
                    timer=timer,
                    question=task.question,
                    difficulty=task.difficulty,
                    model_config=model_config,
                    messages=messages,
                    error=error,
                    limits=limits,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    work_dir=deps.resolved_work_dir(),
                )
                raise
            except Exception as error:
                vllm_metrics = await _capture_attempt_metrics_delta(
                    metrics_recorder,
                    attempt_log_dir,
                    before=metrics_before,
                    attribution=metrics_attribution,
                )
                log_path = write_error_log(
                    attempt_log_dir,
                    timer=timer,
                    question=task.question,
                    difficulty=task.difficulty,
                    model_config=model_config,
                    messages=messages,
                    error=error,
                    limits=limits,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    work_dir=deps.resolved_work_dir(),
                    vllm_metrics=vllm_metrics,
                )
                if attempt >= max_attempts:
                    error_summary = f"{type(error).__name__}: {error}"
                    final_table = _load_salvageable_final_table(deps, error_summary=error_summary)
                    if final_table is not None:
                        print(
                            f"[{EXP_NAME}] salvage task_id={task.task_id} attempt={attempt}/{max_attempts} "
                            f"work_dir={deps.resolved_work_dir()} error={error_summary}",
                            flush=True,
                        )
                        return _salvaged_task_run(
                            messages=list(messages),
                            timer=timer,
                            attempt=attempt,
                            max_attempts=max_attempts,
                            log_dir=attempt_log_dir,
                            work_dir=deps.resolved_work_dir(),
                            final_table=final_table,
                            error_summary=error_summary,
                            vllm_metrics=vllm_metrics,
                        )
                    print(f"[{EXP_NAME}] error task_id={task.task_id} log={log_path}", flush=True)
                    raise
                print(
                    f"[{EXP_NAME}] retry task_id={task.task_id} attempt={attempt}/{max_attempts} log={log_path}",
                    flush=True,
                )

    raise RuntimeError(f"Task ended without a result: {task.task_id}")


def private_task_artifact_dir(task: TaskSpec) -> Path:
    return PRIVATE_ARTIFACT_ROOT / EXP_NAME / task.task_id


def _load_salvageable_final_table(deps: AgentDeps, *, error_summary: str = "") -> TableOutput | None:
    final_check_path = deps.resolved_work_dir() / FINAL_CHECK_FILENAME
    if not final_check_path.exists():
        if not _is_salvageable_finalization_error(error_summary):
            return None
        for relative_path in _salvage_final_csv_candidates(deps.resolved_work_dir()):
            try:
                table, _ = read_work_csv_table(deps, relative_path)
                return table
            except FinalCheckMismatchError:
                continue
        return None
    try:
        return load_final_check_table(deps, require_exists=True)
    except FinalCheckMismatchError:
        return None


def _salvage_final_csv_candidates(work_dir: Path) -> list[str]:
    candidates = ["final.csv"]
    if not work_dir.exists():
        return candidates
    for path in sorted(work_dir.glob("*final*.csv")):
        if path.name != "final.csv":
            candidates.append(path.name)
    return candidates


def _salvaged_task_run(
    *,
    messages: list[ModelMessage],
    timer: TaskRunTimer,
    attempt: int,
    max_attempts: int,
    log_dir: Path,
    work_dir: Path,
    final_table: TableOutput,
    error_summary: str,
    vllm_metrics: dict[str, Any] | None = None,
) -> TaskAgentRun:
    return TaskAgentRun(
        result=None,
        messages=messages,
        usage=None,
        output=CompleteTaskOutput(
            reasoning_summary=(
                f"Salvaged the available final CSV/final_check after the attempt failed with {error_summary}."
            )
        ),
        run_id=None,
        timer=timer,
        attempt=attempt,
        max_attempts=max_attempts,
        log_dir=log_dir,
        work_dir=work_dir,
        final_table=final_table,
        salvaged_error=error_summary,
        vllm_metrics=vllm_metrics,
    )


def _is_salvageable_finalization_error(error_summary: str) -> bool:
    text = str(error_summary or "").casefold()
    return any(
        marker in text
        for marker in [
            "timeouterror",
            "cancellederror",
            "unexpectedmodelbehavior",
            "exceeded maximum retries",
            "invalid commit",
            "blocked",
            "repeated",
            "output validation",
        ]
    )


async def _run_agent_attempt(
    agent: Any,
    prompt: str,
    *,
    deps: AgentDeps,
    live_logger: LiveLogWriter | None,
    limits: RunLimits,
) -> Any:
    usage_limits = limits.to_usage_limits()
    if live_logger is None:
        run = agent.run(prompt, deps=deps, usage_limits=usage_limits)
    else:
        events = agent.run_stream_events(prompt, deps=deps, usage_limits=usage_limits)
        run = collect_live_agent_result(events, task_id=deps.task_id, prompt=prompt, live_logger=live_logger)

    if limits.task_timeout_seconds is None:
        return await run
    return await asyncio.wait_for(run, timeout=limits.task_timeout_seconds)


async def _capture_attempt_metrics_before(
    metrics_recorder: VLLMMetricsRecorder | None,
    attempt_log_dir: Path,
) -> MetricsSnapshot | None:
    if metrics_recorder is None:
        return None
    return await metrics_recorder.capture_before(attempt_log_dir / "vllm_metrics")


async def _capture_attempt_metrics_delta(
    metrics_recorder: VLLMMetricsRecorder | None,
    attempt_log_dir: Path,
    *,
    before: MetricsSnapshot | None,
    attribution: str,
) -> dict[str, Any] | None:
    if metrics_recorder is None:
        return None
    return await metrics_recorder.capture_delta(
        attempt_log_dir / "vllm_metrics",
        before=before,
        attribution=attribution,
    )
