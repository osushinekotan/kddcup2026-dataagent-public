from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from .paths import EXP_NAME

SchedulerMode = Literal["sequential", "bounded"]
JobKind = Literal["first_pass", "verify", "second_pass", "final_select"]

# NOTE: 指定 task の一週目を最優先で消化し、空いた worker が検証・二週目 job を拾う
JOB_PRIORITY: dict[JobKind, int] = {"first_pass": 0, "verify": 1, "second_pass": 2, "final_select": 3}
_SENTINEL_PRIORITY = 1_000_000


@dataclass(frozen=True)
class Job:
    kind: JobKind
    task_id: str
    # first_pass は 1。verify N は pass N の成果物を検証し、second_pass N は pass N を生成する
    pass_index: int


JobExecutor = Callable[[Job], Awaitable[list[Job]]]


@dataclass(frozen=True)
class ScheduleConfig:
    mode: SchedulerMode = "bounded"
    task_parallelism: int = 1


@dataclass(frozen=True)
class ExecutionPolicy:
    run_timeout_seconds: int
    task_total_timeout_seconds: int
    task_parallelism: int


def build_execution_policy(
    *,
    run_timeout_seconds: int | None,
    default_run_timeout_seconds: int,
    task_total_timeout_seconds: int,
    task_parallelism: int,
) -> ExecutionPolicy:
    _validate_positive("default_run_timeout_seconds", default_run_timeout_seconds)
    _validate_positive("task_total_timeout_seconds", task_total_timeout_seconds)
    _validate_positive("task_parallelism", task_parallelism)

    resolved_run_timeout_seconds = default_run_timeout_seconds if run_timeout_seconds is None else run_timeout_seconds
    _validate_positive("run_timeout_seconds", resolved_run_timeout_seconds)

    return ExecutionPolicy(
        run_timeout_seconds=resolved_run_timeout_seconds,
        task_total_timeout_seconds=task_total_timeout_seconds,
        task_parallelism=task_parallelism,
    )


def _validate_positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


async def run_scheduled_jobs(
    initial_jobs: list[Job],
    *,
    executor: JobExecutor,
    config: ScheduleConfig,
) -> None:
    if config.task_parallelism < 1:
        raise ValueError("task_parallelism must be at least 1")
    if config.mode not in ("sequential", "bounded"):
        raise ValueError(f"Unsupported scheduler mode: {config.mode}")
    if not initial_jobs:
        return

    worker_count = 1 if config.mode == "sequential" else min(config.task_parallelism, len(initial_jobs))
    print(
        f"[{EXP_NAME}] scheduler mode={config.mode} task_parallelism={config.task_parallelism} "
        f"workers={worker_count} initial_jobs={len(initial_jobs)}",
        flush=True,
    )

    # NOTE: (priority, seq) キーで優先度クラス内は FIFO。seq が一意なので Job 同士は比較されない
    queue: asyncio.PriorityQueue[tuple[int, int, Job | None]] = asyncio.PriorityQueue()
    sequence = itertools.count()
    outstanding = len(initial_jobs)
    for job in initial_jobs:
        queue.put_nowait((JOB_PRIORITY[job.kind], next(sequence), job))

    async def worker() -> None:
        nonlocal outstanding
        while True:
            _, _, job = await queue.get()
            if job is None:
                return
            try:
                follow_ups = await executor(job)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                # NOTE: handler は例外を握る設計だが、想定外の失敗でも run 全体は止めない
                print(
                    f"[{EXP_NAME}] job_failed kind={job.kind} task_id={job.task_id} "
                    f"pass={job.pass_index} error={type(error).__name__}: {error}",
                    flush=True,
                )
                follow_ups = []
            # NOTE: follow-up を先に加算してから完了分を減算し、カウンタが途中で 0 に落ちないようにする
            outstanding += len(follow_ups)
            for follow_up in follow_ups:
                queue.put_nowait((JOB_PRIORITY[follow_up.kind], next(sequence), follow_up))
            outstanding -= 1
            if outstanding == 0:
                for _ in range(worker_count):
                    queue.put_nowait((_SENTINEL_PRIORITY, next(sequence), None))

    await asyncio.gather(
        *(asyncio.create_task(worker(), name=f"scheduler-worker-{index}") for index in range(worker_count))
    )
