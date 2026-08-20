from __future__ import annotations

import asyncio
import csv
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import capture_run_messages
from pydantic_ai.usage import UsageLimits

from ..agent.deps import AgentDeps
from ..config import ModelConfig
from ..config.constants import (
    FINAL_SELECTION_MAX_REQUESTS,
    FINAL_SELECTION_MAX_TOOL_CALLS,
    FINAL_SELECTION_RESCUE_TIMEOUT_SECONDS,
)
from ..core.paths import EXP_NAME
from ..core.tables import TableOutput
from ..reporting.run_log import serialize_model_messages
from .agent import build_final_selection_agent, build_rescue_selector
from .source_pack import (
    FinalSelectionCandidateInput,
    all_tables_equivalent,
    build_final_selection_source_pack,
)
from .verdict import FinalSelectionVerdict

if TYPE_CHECKING:
    from ..core.runner import SharedTaskInputs
    from ..core.tasks import TaskSpec


@dataclass(frozen=True)
class FinalSelectionStageResult:
    final_table: TableOutput
    record: dict[str, Any]
    winner: FinalSelectionCandidateInput


async def run_final_selection_stage(
    *,
    task: TaskSpec,
    candidates: list[FinalSelectionCandidateInput],
    shared_inputs: SharedTaskInputs,
    model_config: ModelConfig,
    selection_dir: Path,
    timeout_seconds: int,
) -> FinalSelectionStageResult:
    started = time.monotonic()
    ordered = sorted(candidates, key=lambda candidate: candidate.pass_index)
    record: dict[str, Any] = {
        "task_id": task.task_id,
        "candidates": [_candidate_summary(candidate) for candidate in ordered],
    }
    if not ordered:
        raise RuntimeError(f"No final-selection candidates for {task.task_id}")
    if len(ordered) == 1:
        return _resolved(
            record, mode="single_candidate", winner=ordered[0], selection_dir=selection_dir, started=started
        )

    record["identical"] = all_tables_equivalent(ordered)
    if record["identical"]:
        return _resolved(record, mode="identical_skip", winner=ordered[0], selection_dir=selection_dir, started=started)

    pack = build_final_selection_source_pack(
        question=task.question,
        output_goal=shared_inputs.output_goal_text,
        knowledge=shared_inputs.knowledge,
        context_dir=shared_inputs.prepared_context.context_dir,
        candidates=ordered,
    )
    _write_json(selection_dir / "source_pack.json", pack.model_dump())
    prompt = f"[final_selection_source_pack]\n{pack.render_for_agent()}"
    selection_dir.mkdir(parents=True, exist_ok=True)
    (selection_dir / "final_selection_input.md").write_text(prompt, encoding="utf-8")

    mode = "judge"
    verdict: FinalSelectionVerdict | None = None
    try:
        verdict, record["judge"] = await _run_selection_judge(
            task=task,
            shared_inputs=shared_inputs,
            model_config=model_config,
            candidates=ordered,
            selection_dir=selection_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        record["judge_error"] = f"{type(error).__name__}: {error}"
        try:
            verdict, record["judge"] = await _run_rescue_selector(model_config=model_config, prompt=prompt)
            mode = "rescue"
        except asyncio.CancelledError:
            raise
        except Exception as rescue_error:
            record["error"] = f"{type(rescue_error).__name__}: {rescue_error}"
            return _resolved(
                record, mode="fallback_baseline", winner=ordered[0], selection_dir=selection_dir, started=started
            )

    assert verdict is not None
    record["mode"] = mode
    record["verdict"] = verdict.model_dump()
    winner = _winner_for_verdict(verdict, ordered)
    record["selected_pass_index"] = winner.pass_index
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    _write_decision(selection_dir, record)
    _print_decision(task.task_id, record)
    return FinalSelectionStageResult(final_table=winner.table, record=record, winner=winner)


def _winner_for_verdict(
    verdict: FinalSelectionVerdict,
    candidates: list[FinalSelectionCandidateInput],
) -> FinalSelectionCandidateInput:
    for candidate in candidates:
        if candidate.pass_index == verdict.selected_pass_index:
            return candidate
    raise RuntimeError(f"Final-selection verdict chose unavailable pass {verdict.selected_pass_index}.")


def _resolved(
    record: dict[str, Any],
    *,
    mode: str,
    winner: FinalSelectionCandidateInput,
    selection_dir: Path,
    started: float,
) -> FinalSelectionStageResult:
    record["mode"] = mode
    record["selected_pass_index"] = winner.pass_index
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    _write_decision(selection_dir, record)
    _print_decision(record["task_id"], record)
    return FinalSelectionStageResult(final_table=winner.table, record=record, winner=winner)


async def _run_selection_judge(
    *,
    task: TaskSpec,
    shared_inputs: SharedTaskInputs,
    model_config: ModelConfig,
    candidates: list[FinalSelectionCandidateInput],
    selection_dir: Path,
    prompt: str,
    timeout_seconds: int,
) -> tuple[FinalSelectionVerdict, dict[str, Any]]:
    work_dir = selection_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    for candidate in candidates:
        _write_candidate_csv(work_dir / f"{candidate.label()}.csv", candidate.table)

    deps = AgentDeps(
        task_id=task.task_id,
        question=task.question,
        difficulty=task.difficulty,
        task_dir=shared_inputs.prepared_context.task_dir,
        context_dir=shared_inputs.prepared_context.context_dir,
        output_dir=selection_dir,
        llm_config=model_config,
        work_dir=work_dir,
        knowledge=shared_inputs.knowledge,
        output_goal=shared_inputs.output_goal_text,
    )
    agent = build_final_selection_agent(model_config, candidates)
    usage_limits = UsageLimits(
        request_limit=FINAL_SELECTION_MAX_REQUESTS,
        tool_calls_limit=FINAL_SELECTION_MAX_TOOL_CALLS,
    )
    with capture_run_messages() as messages:
        try:
            async with asyncio.timeout(timeout_seconds):
                result = await agent.run(prompt, deps=deps, usage_limits=usage_limits)
        except BaseException:
            _write_json(selection_dir / "messages.json", serialize_model_messages(list(messages)))
            raise
    _write_json(selection_dir / "messages.json", serialize_model_messages(result.all_messages()))
    meta = {
        "usage": dataclasses.asdict(result.usage()),
        "run_id": result.run_id,
    }
    return result.output, meta


async def _run_rescue_selector(
    *,
    model_config: ModelConfig,
    prompt: str,
) -> tuple[FinalSelectionVerdict, dict[str, Any]]:
    agent = build_rescue_selector(model_config)
    usage_limits = UsageLimits(request_limit=3)
    async with asyncio.timeout(FINAL_SELECTION_RESCUE_TIMEOUT_SECONDS):
        result = await agent.run(prompt, usage_limits=usage_limits)
    meta = {
        "usage": dataclasses.asdict(result.usage()),
        "run_id": result.run_id,
        "rescue": True,
    }
    return result.output, meta


def _candidate_summary(candidate: FinalSelectionCandidateInput) -> dict[str, Any]:
    return {
        "pass_index": candidate.pass_index,
        "status": candidate.status,
        "rows": len(candidate.table.rows),
        "columns": len(candidate.table.columns),
        "salvaged_error": candidate.salvaged_error,
        "error": candidate.error,
        "prediction_path": candidate.prediction_path,
    }


def _write_candidate_csv(path: Path, table: TableOutput) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(table.columns)
        writer.writerows(table.rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _write_decision(selection_dir: Path, record: dict[str, Any]) -> None:
    _write_json(selection_dir / "decision.json", record)


def _print_decision(task_id: str, record: dict[str, Any]) -> None:
    print(
        f"[{EXP_NAME}] final_select task_id={task_id} mode={record.get('mode')} "
        f"selected_pass={record.get('selected_pass_index')} error={record.get('error')}",
        flush=True,
    )
