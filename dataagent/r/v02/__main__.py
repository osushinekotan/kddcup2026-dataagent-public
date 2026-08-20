from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from pathlib import Path

import tyro
from pydantic import BaseModel, ConfigDict, Field

from .agent.factory import build_agent
from .config import LLMRoleConfig, ModelConfig, RunLimits, load_model_config
from .config.constants import (
    DEFAULT_MAX_PASSES,
    DEFAULT_MAX_REQUESTS,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_TOOL_CALLS_PER_RESPONSE,
    DEFAULT_MODEL_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RUN_TIMEOUT_SECONDS,
    DEFAULT_TASK_ATTEMPT_TIMEOUT_SECONDS,
    DEFAULT_TASK_PARALLELISM,
    DEFAULT_TASK_RETRIES,
    DEFAULT_TASK_TOTAL_TIMEOUT_SECONDS,
    FINAL_SELECTION_MAX_REQUESTS,
    FINAL_SELECTION_MAX_TOOL_CALLS,
    FINAL_SELECTION_STAGE_TIMEOUT_SECONDS,
    FINAL_SELECTION_VERIFICATION_CALL_LIMIT,
    SECOND_PASS_TASK_RETRIES,
    SECOND_PASS_TOTAL_TIMEOUT_SECONDS,
    VERIFY_MAX_REQUESTS,
    VERIFY_MAX_TOOL_CALLS,
    VERIFY_STAGE_TIMEOUT_SECONDS,
    VERIFY_VERIFICATION_CALL_LIMIT,
)
from .core.passes import PassRunner
from .core.paths import (
    EXP_NAME,
    EXP_PATH,
    resolve_paths,
    update_latest_pointer,
    write_run_config,
)
from .core.scheduler import ScheduleConfig, SchedulerMode, build_execution_policy, run_scheduled_jobs
from .core.tasks import discover_tasks, select_tasks
from .prompts.analysis_hints import warm_analysis_hint_router
from .reporting.evaluation import evaluate_run
from .reporting.vllm_metrics import VLLMMetricsRecorder


class CliArgs(BaseModel):
    """Run the dataagent experiment."""

    model_config = ConfigDict(frozen=True)

    dev: bool = Field(
        default=False,
        description="Use development artifact layout under /logs/<experiment>/<timestamp>.",
    )
    input: Path | None = Field(
        default=None,
        description="Input task root. Defaults to /input.",
    )
    output: Path | None = Field(
        default=None, description="Prediction output root. Defaults to /output, or <logs-dir>/predictions in dev mode."
    )
    logs_dir: Path | None = Field(
        default=None, description=f"Runtime artifact directory. Dev default is /logs/{EXP_PATH.as_posix()}/<timestamp>."
    )
    gold: Path | None = Field(
        default=None, description="Gold output root for local evaluation. Defaults to /gold in dev mode."
    )
    task_ids: tuple[str, ...] = Field(default=(), description="Run only these task ids, for example task_64 task_65.")
    max_requests: int | None = Field(
        default=DEFAULT_MAX_REQUESTS, description="Maximum model requests per task attempt."
    )
    max_tool_calls: int | None = Field(
        default=DEFAULT_MAX_TOOL_CALLS, description="Maximum tool calls per task attempt."
    )
    max_tool_calls_per_response: int = Field(
        default=DEFAULT_MAX_TOOL_CALLS_PER_RESPONSE,
        ge=1,
        description="Maximum tool calls allowed in one model response.",
    )
    task_timeout_seconds: int | None = Field(
        default=DEFAULT_TASK_ATTEMPT_TIMEOUT_SECONDS,
        description="Wall-clock timeout per task attempt.",
    )
    task_total_timeout_seconds: int = Field(
        default=DEFAULT_TASK_TOTAL_TIMEOUT_SECONDS,
        ge=1,
        description="Fallback wall-clock timeout for one whole task, including all attempts and handoffs.",
    )
    run_timeout_seconds: int | None = Field(
        default=None,
        description="Wall-clock timeout for the selected task set. Defaults to the Phase 2 B-board limit.",
    )
    model_request_timeout_seconds: int | None = Field(
        default=DEFAULT_MODEL_REQUEST_TIMEOUT_SECONDS,
        description="HTTP timeout for one model request.",
    )
    output_field_reviewer_model_request_timeout_seconds: int | None = Field(
        default=None,
        description="Override the HTTP timeout for one output-field reviewer model request.",
    )
    output_field_reviewer_timeout_seconds: int | None = Field(
        default=None,
        description="Override the wall-clock timeout for the output-field reviewer.",
    )
    attempt_handoff_model_request_timeout_seconds: int | None = Field(
        default=None,
        description="Override the HTTP timeout for one attempt handoff model request.",
    )
    attempt_handoff_timeout_seconds: int | None = Field(
        default=None,
        description="Override the wall-clock timeout for attempt handoff generation.",
    )
    task_retries: int = Field(
        default=DEFAULT_TASK_RETRIES,
        ge=0,
        le=2,
        description="Number of full task retries after a failed attempt. Two retries means three total attempts.",
    )
    scheduler: SchedulerMode = Field(
        default="bounded",
        description="Task scheduling mode. Defaults to bounded task-level concurrency.",
    )
    task_parallelism: int = Field(
        default=DEFAULT_TASK_PARALLELISM,
        ge=1,
        description="Maximum concurrent tasks for bounded scheduling.",
    )
    max_passes: int = Field(
        default=DEFAULT_MAX_PASSES,
        ge=1,
        le=4,
        description="Maximum full passes per task including the first pass. 1 disables verification and retries.",
    )
    second_pass: bool = Field(
        default=True,
        description="Verify finished predictions and retry missing ones on idle workers.",
    )
    second_pass_suspicious: bool = Field(
        default=True,
        description="Also retry predictions marked suspicious by verification. Defaults on; missing retries stay on.",
    )
    verify_timeout_seconds: int = Field(
        default=VERIFY_STAGE_TIMEOUT_SECONDS,
        ge=1,
        description="Wall-clock timeout for one verification stage.",
    )
    final_selection_timeout_seconds: int = Field(
        default=FINAL_SELECTION_STAGE_TIMEOUT_SECONDS,
        ge=1,
        description="Wall-clock timeout for the final pass-selection stage.",
    )


async def async_main() -> None:
    args = tyro.cli(CliArgs)
    paths = resolve_paths(
        dev=args.dev,
        input_dir=args.input,
        output_dir=args.output,
        logs_dir=args.logs_dir,
        gold_dir=args.gold,
    )
    model_config = _model_config_with_overrides(load_model_config(), args)
    limits = RunLimits(
        max_requests=args.max_requests,
        max_tool_calls=args.max_tool_calls,
        max_tool_calls_per_response=args.max_tool_calls_per_response,
        task_timeout_seconds=args.task_timeout_seconds,
        model_request_timeout_seconds=args.model_request_timeout_seconds,
        task_retries=args.task_retries,
    )
    tasks = select_tasks(discover_tasks(paths.input_dir), args.task_ids)
    if not tasks:
        raise RuntimeError(f"No tasks found under {paths.input_dir}")
    execution_policy = build_execution_policy(
        run_timeout_seconds=args.run_timeout_seconds,
        default_run_timeout_seconds=DEFAULT_RUN_TIMEOUT_SECONDS,
        task_total_timeout_seconds=args.task_total_timeout_seconds,
        task_parallelism=args.task_parallelism,
    )
    max_passes = args.max_passes if args.second_pass else 1
    write_run_config(
        paths,
        model_config,
        limits,
        schedule={
            "mode": args.scheduler,
            "task_parallelism": execution_policy.task_parallelism,
            "selected_task_count": len(tasks),
            "run_timeout_seconds": execution_policy.run_timeout_seconds,
            "task_total_timeout_seconds": execution_policy.task_total_timeout_seconds,
            "max_passes": max_passes,
            "second_pass": args.second_pass,
            "second_pass_suspicious": args.second_pass_suspicious if args.second_pass else False,
            "verify": {
                "stage_timeout_seconds": args.verify_timeout_seconds,
                "max_requests": VERIFY_MAX_REQUESTS,
                "max_tool_calls": VERIFY_MAX_TOOL_CALLS,
                "verification_call_limit": VERIFY_VERIFICATION_CALL_LIMIT,
            },
            "second_pass_limits": {
                "task_retries": SECOND_PASS_TASK_RETRIES,
                "task_total_timeout_seconds": SECOND_PASS_TOTAL_TIMEOUT_SECONDS,
            },
            "final_selection": {
                "stage_timeout_seconds": args.final_selection_timeout_seconds,
                "max_requests": FINAL_SELECTION_MAX_REQUESTS,
                "max_tool_calls": FINAL_SELECTION_MAX_TOOL_CALLS,
                "verification_call_limit": FINAL_SELECTION_VERIFICATION_CALL_LIMIT,
            },
        },
    )
    if paths.dev:
        update_latest_pointer(paths.logs_dir)

    if warm_analysis_hint_router():
        print(f"[{EXP_NAME}] analysis_hint_router=ready", flush=True)
    else:
        print(f"[{EXP_NAME}] analysis_hint_router=disabled", flush=True)

    agent = build_agent(model_config, limits)
    schedule_config = ScheduleConfig(
        mode=args.scheduler,
        task_parallelism=execution_policy.task_parallelism,
    )
    metrics_attribution = "exclusive" if execution_policy.task_parallelism == 1 else "shared_or_parallel"
    metrics_recorder = VLLMMetricsRecorder.from_env(model_config, enabled=paths.dev)
    run_metrics_before = None
    if metrics_recorder is not None:
        run_metrics_before = await metrics_recorder.capture_before(
            paths.logs_dir / "vllm_metrics",
            filename="run_before.prom",
        )
    try:
        pass_runner = PassRunner(
            agent=agent,
            model_config=model_config,
            limits=limits,
            execution_policy=execution_policy,
            paths=paths,
            max_passes=max_passes,
            second_pass_suspicious=args.second_pass_suspicious if args.second_pass else False,
            verify_timeout_seconds=args.verify_timeout_seconds,
            final_selection_timeout_seconds=args.final_selection_timeout_seconds,
            metrics_recorder=metrics_recorder,
            metrics_attribution=metrics_attribution,
        )
        initial_jobs = pass_runner.register_tasks(tasks)
        await _run_with_timeout(
            run_scheduled_jobs(initial_jobs, executor=pass_runner.execute, config=schedule_config),
            timeout_seconds=execution_policy.run_timeout_seconds,
            task_count=len(tasks),
        )
    finally:
        if metrics_recorder is not None:
            await metrics_recorder.capture_delta(
                paths.logs_dir / "vllm_metrics",
                before=run_metrics_before,
                attribution=metrics_attribution,
                after_filename="run_after.prom",
                delta_filename="run_delta.json",
            )
        evaluate_run(paths, tasks)


def _model_config_with_overrides(model_config: ModelConfig, args: CliArgs) -> ModelConfig:
    updates: dict[str, LLMRoleConfig] = {}
    output_field_reviewer = _role_with_overrides(
        model_config.output_field_reviewer,
        model_request_timeout_seconds=args.output_field_reviewer_model_request_timeout_seconds,
        timeout_seconds=args.output_field_reviewer_timeout_seconds,
    )
    if output_field_reviewer is not model_config.output_field_reviewer:
        updates["output_field_reviewer"] = output_field_reviewer
    attempt_handoff = _role_with_overrides(
        model_config.attempt_handoff,
        model_request_timeout_seconds=args.attempt_handoff_model_request_timeout_seconds,
        timeout_seconds=args.attempt_handoff_timeout_seconds,
    )
    if attempt_handoff is not model_config.attempt_handoff:
        updates["attempt_handoff"] = attempt_handoff
    return model_config.model_copy(update=updates) if updates else model_config


def _role_with_overrides(
    role: LLMRoleConfig,
    *,
    model_request_timeout_seconds: int | None,
    timeout_seconds: int | None,
) -> LLMRoleConfig:
    updates: dict[str, int] = {}
    if model_request_timeout_seconds is not None:
        updates["model_request_timeout_seconds"] = model_request_timeout_seconds
    if timeout_seconds is not None:
        updates["timeout_seconds"] = timeout_seconds
    return role.model_copy(update=updates) if updates else role


async def _run_with_timeout(awaitable: Awaitable[None], *, timeout_seconds: float, task_count: int) -> None:
    try:
        await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    except TimeoutError:
        print(
            f"[{EXP_NAME}] run_timeout_reached tasks={task_count} timeout_seconds={timeout_seconds}; "
            "exiting gracefully with completed predictions",
            flush=True,
        )


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
