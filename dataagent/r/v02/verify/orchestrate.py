from __future__ import annotations

import asyncio
import csv
import dataclasses
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import capture_run_messages
from pydantic_ai.usage import UsageLimits

from ..agent.deps import AgentDeps
from ..config import ModelConfig
from ..config.constants import (
    VERIFY_MAX_REQUESTS,
    VERIFY_MAX_TOOL_CALLS,
    VERIFY_RESCUE_TIMEOUT_SECONDS,
)
from ..core.paths import EXP_NAME
from ..core.tables import TableOutput
from ..reporting.run_log import serialize_model_messages
from .agent import build_rescue_verifier, build_verify_agent
from .source_pack import build_verify_source_pack
from .verdict import VerificationVerdict

if TYPE_CHECKING:
    from ..core.runner import SharedTaskInputs
    from ..core.tasks import TaskSpec


async def run_verification_stage(
    *,
    task: TaskSpec,
    shared_inputs: SharedTaskInputs,
    pass_index: int,
    pass_run_dir: Path,
    prediction_path: Path,
    verify_dir: Path,
    model_config: ModelConfig,
    timeout_seconds: int,
    salvaged_error: str | None = None,
) -> dict[str, Any]:
    """一週目 (または pass N) の prediction を検証し、判定 record を返す。

    run 全体を止めないため、cancel 以外では例外を送出しない。判定不能時は
    suspicious=False (二週目に回さない) に倒す。
    """
    started = time.monotonic()
    record: dict[str, Any] = {
        "task_id": task.task_id,
        "pass_index": pass_index,
        "verifier_error": None,
    }

    table = _read_prediction_table(prediction_path)
    if table is None:
        record["mode"] = "missing_prediction"
        record["verdict"] = _not_suspicious_verdict("prediction.csv is missing or unreadable")
        return _finalize(record, verify_dir=verify_dir, started=started)

    pack = build_verify_source_pack(
        question=task.question,
        output_goal=shared_inputs.output_goal_text,
        knowledge=shared_inputs.knowledge,
        context_dir=shared_inputs.prepared_context.context_dir,
        pass_index=pass_index,
        table=table,
        work_dir=pass_run_dir / "work",
        salvaged_error=salvaged_error,
    )
    _write_json(verify_dir / "source_pack.json", pack.model_dump())
    prompt = f"[verify_source_pack]\n{pack.render_for_agent()}"
    verify_dir.mkdir(parents=True, exist_ok=True)
    (verify_dir / "verify_input.md").write_text(prompt, encoding="utf-8")

    mode = "judge"
    verdict: VerificationVerdict | None = None
    try:
        verdict, record["judge"] = await _run_verify_judge(
            task=task,
            shared_inputs=shared_inputs,
            model_config=model_config,
            table=table,
            verify_dir=verify_dir,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        record["judge_error"] = f"{type(error).__name__}: {error}"
        # NOTE: 予算/時間切れで judge が結論を出せなくても、材料だけで判定する単発レスキューを挟み、
        # 「検証不能 → 二週目なし」は最後の手段にする
        try:
            verdict, record["judge"] = await _run_rescue_verifier(model_config=model_config, prompt=prompt)
            mode = "rescue"
        except asyncio.CancelledError:
            raise
        except Exception as rescue_error:
            record["mode"] = "verifier_failed"
            record["verifier_error"] = f"{type(rescue_error).__name__}: {rescue_error}"
            record["verdict"] = _not_suspicious_verdict("verifier failed; keeping the current prediction")
            return _finalize(record, verify_dir=verify_dir, started=started)

    assert verdict is not None
    record["mode"] = mode
    record["verdict"] = verdict.model_dump()
    return _finalize(record, verify_dir=verify_dir, started=started)


def _finalize(record: dict[str, Any], *, verify_dir: Path, started: float) -> dict[str, Any]:
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    _write_json(verify_dir / "verdict.json", record)
    verdict = record.get("verdict") or {}
    print(
        f"[{EXP_NAME}] verify task_id={record.get('task_id')} pass={record.get('pass_index')} "
        f"suspicious={verdict.get('suspicious')} confidence={verdict.get('confidence')} "
        f"mode={record.get('mode')} error={record.get('verifier_error')}",
        flush=True,
    )
    return record


async def _run_verify_judge(
    *,
    task: TaskSpec,
    shared_inputs: SharedTaskInputs,
    model_config: ModelConfig,
    table: TableOutput,
    verify_dir: Path,
    prompt: str,
    timeout_seconds: int,
) -> tuple[VerificationVerdict, dict[str, Any]]:
    verify_work_dir = verify_dir / "work"
    verify_work_dir.mkdir(parents=True, exist_ok=True)
    # NOTE: judge の run_python は OUTPUT_DIR=verify work dir を見るので、検証対象の table を
    # そこへコピーしておく (公式 prediction を直接触らせない)
    _write_table_csv(verify_work_dir / "prediction.csv", table)

    deps = AgentDeps(
        task_id=task.task_id,
        question=task.question,
        difficulty=task.difficulty,
        task_dir=shared_inputs.prepared_context.task_dir,
        context_dir=shared_inputs.prepared_context.context_dir,
        output_dir=verify_dir,
        llm_config=model_config,
        work_dir=verify_work_dir,
        knowledge=shared_inputs.knowledge,
        output_goal=shared_inputs.output_goal_text,
    )
    agent = build_verify_agent(model_config)
    usage_limits = UsageLimits(request_limit=VERIFY_MAX_REQUESTS, tool_calls_limit=VERIFY_MAX_TOOL_CALLS)
    with capture_run_messages() as messages:
        try:
            async with asyncio.timeout(timeout_seconds):
                result = await agent.run(prompt, deps=deps, usage_limits=usage_limits)
        except BaseException:
            # NOTE: 予算超過やタイムアウトでも judge の検証過程を残してデバッグ可能にする
            _write_json(verify_dir / "messages.json", serialize_model_messages(list(messages)))
            raise
    _write_json(verify_dir / "messages.json", serialize_model_messages(result.all_messages()))
    meta = {
        "usage": dataclasses.asdict(result.usage()),
        "run_id": result.run_id,
    }
    return result.output, meta


async def _run_rescue_verifier(*, model_config: ModelConfig, prompt: str) -> tuple[VerificationVerdict, dict[str, Any]]:
    agent = build_rescue_verifier(model_config)
    usage_limits = UsageLimits(request_limit=3)
    async with asyncio.timeout(VERIFY_RESCUE_TIMEOUT_SECONDS):
        result = await agent.run(prompt, usage_limits=usage_limits)
    meta = {
        "usage": dataclasses.asdict(result.usage()),
        "run_id": result.run_id,
        "rescue": True,
    }
    return result.output, meta


def _not_suspicious_verdict(reason: str) -> dict[str, Any]:
    return VerificationVerdict(
        suspicious=False,
        confidence="low",
        issues=[],
        review_markdown=reason,
    ).model_dump()


def _read_prediction_table(prediction_path: Path) -> TableOutput | None:
    if not prediction_path.is_file():
        return None
    try:
        with prediction_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
    except (OSError, csv.Error):
        return None
    if not rows:
        return None
    return TableOutput(
        columns=[str(column) for column in rows[0]],
        rows=[[str(cell) for cell in row] for row in rows[1:]],
    )


def _write_table_csv(path: Path, table: TableOutput) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(table.columns)
        writer.writerows(table.rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
