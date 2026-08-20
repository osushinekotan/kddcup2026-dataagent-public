from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..config import ModelConfig, RunLimits
from ..config.constants import (
    FINAL_SELECTION_STAGE_TIMEOUT_SECONDS,
    SECOND_PASS_BRIEFING_CHAR_LIMIT,
    SECOND_PASS_PREDICTION_PREVIEW_ROWS,
    SECOND_PASS_TASK_RETRIES,
    SECOND_PASS_TOTAL_TIMEOUT_SECONDS,
)
from ..final_select import (
    FinalSelectionCandidateInput,
    build_candidate_from_pass,
    read_prediction_table,
    run_final_selection_stage,
)
from ..recovery import render_attempt_handoff
from ..reporting.run_log import write_success_log
from ..reporting.vllm_metrics import VLLMMetricsRecorder
from ..verify.orchestrate import run_verification_stage
from .paths import EXP_NAME, RunPaths, task_logs_dir, task_output_dir
from .runner import (
    SharedTaskInputs,
    TaskAgentRun,
    prepare_shared_task_inputs,
    private_task_artifact_dir,
    run_task_agent,
)
from .scheduler import ExecutionPolicy, Job
from .tables import write_prediction
from .tasks import TaskSpec
from .text import truncate_middle

PassStatus = Literal["ok", "salvaged", "failed", "skipped"]


@dataclass
class PassOutcome:
    pass_index: int
    status: PassStatus
    prediction_written: bool = False
    attempt: int | None = None
    error: str | None = None
    salvaged_error: str | None = None
    run_dir: Path | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "pass_index": self.pass_index,
            "status": self.status,
            "prediction_written": self.prediction_written,
            "attempt": self.attempt,
            "error": self.error,
            "salvaged_error": self.salvaged_error,
            "run_dir": str(self.run_dir) if self.run_dir else None,
        }


@dataclass
class TaskState:
    """1 task の pass 間で共有する軽量状態。messages 等の重いオブジェクトは保持しない。"""

    task: TaskSpec
    output_dir: Path
    artifact_dir: Path
    base_dir: Path
    shared_inputs: SharedTaskInputs | None = None
    passes: list[PassOutcome] = field(default_factory=list)
    latest_verify_record: dict[str, Any] | None = None
    verify_records: list[dict[str, Any]] = field(default_factory=list)
    final_selection_record: dict[str, Any] | None = None
    selected_pass_index: int | None = None
    reasoning_summary: str = ""
    prediction_path: Path | None = None
    log_path: Path | None = None

    @property
    def passes_dir(self) -> Path:
        return self.base_dir / "passes"

    def outcome_for(self, pass_index: int) -> PassOutcome | None:
        for outcome in reversed(self.passes):
            if outcome.pass_index == pass_index:
                return outcome
        return None

    def adopted_pass(self) -> int | None:
        if self.selected_pass_index is not None:
            return self.selected_pass_index
        # NOTE: 公式 prediction.csv は prediction を書いた最新 pass の内容になっている
        adopted = max((outcome.pass_index for outcome in self.passes if outcome.prediction_written), default=0)
        return adopted or None


class PassRunner:
    """job scheduler から呼ばれる first_pass / verify / second_pass の handler 集。"""

    def __init__(
        self,
        *,
        agent: Any,
        model_config: ModelConfig,
        limits: RunLimits,
        execution_policy: ExecutionPolicy,
        paths: RunPaths,
        max_passes: int,
        second_pass_suspicious: bool,
        verify_timeout_seconds: int,
        final_selection_timeout_seconds: int = FINAL_SELECTION_STAGE_TIMEOUT_SECONDS,
        metrics_recorder: VLLMMetricsRecorder | None = None,
        metrics_attribution: str = "shared_or_parallel",
    ) -> None:
        self.agent = agent
        self.model_config = model_config
        self.limits = limits
        self.execution_policy = execution_policy
        self.paths = paths
        self.max_passes = max_passes
        self.second_pass_suspicious = second_pass_suspicious
        self.verify_timeout_seconds = verify_timeout_seconds
        self.final_selection_timeout_seconds = final_selection_timeout_seconds
        self.metrics_recorder = metrics_recorder
        self.metrics_attribution = metrics_attribution
        self.states: dict[str, TaskState] = {}

    def register_tasks(self, tasks: list[TaskSpec]) -> list[Job]:
        jobs: list[Job] = []
        for task in tasks:
            artifact_dir = task_logs_dir(self.paths, task)
            self.states[task.task_id] = TaskState(
                task=task,
                output_dir=task_output_dir(self.paths, task),
                artifact_dir=artifact_dir,
                base_dir=artifact_dir if self.paths.dev else private_task_artifact_dir(task),
            )
            jobs.append(Job(kind="first_pass", task_id=task.task_id, pass_index=1))
        return jobs

    async def execute(self, job: Job) -> list[Job]:
        state = self.states[job.task_id]
        if job.kind == "first_pass":
            return await self._run_first_pass(state)
        if job.kind == "verify":
            return await self._run_verify(state, job)
        if job.kind == "second_pass":
            return await self._run_second_pass(state, job)
        return await self._run_final_select(state)

    async def _run_first_pass(self, state: TaskState) -> list[Job]:
        task = state.task
        task_limits = self.limits.model_copy(
            update={"task_total_timeout_seconds": self.execution_policy.task_total_timeout_seconds}
        )
        try:
            if state.shared_inputs is None:
                state.shared_inputs = await prepare_shared_task_inputs(
                    task,
                    run_artifact_dir=state.base_dir,
                    model_config=self.model_config,
                )
            task_run = await run_task_agent(
                self.agent,
                task,
                output_dir=state.output_dir,
                run_artifact_dir=state.base_dir,
                shared_inputs=state.shared_inputs,
                model_config=self.model_config,
                dev=self.paths.dev,
                limits=task_limits,
                metrics_recorder=self.metrics_recorder,
                metrics_attribution=self.metrics_attribution,
            )
        except Exception as error:
            # NOTE: 1タスクの致命的失敗で全体を止めず、残りのタスクと評価を続行する
            print(
                f"[{EXP_NAME}] task_failed task_id={task.task_id} error={type(error).__name__}: {error}",
                flush=True,
            )
            state.passes.append(
                PassOutcome(
                    pass_index=1,
                    status="failed",
                    error=f"{type(error).__name__}: {error}",
                    run_dir=state.base_dir,
                )
            )
            return self._follow_ups_after_pass(state, pass_index=1)
        self._record_pass_success(state, task_run, pass_index=1, run_dir=state.base_dir, limits=task_limits)
        return self._follow_ups_after_pass(state, pass_index=1)

    async def _run_verify(self, state: TaskState, job: Job) -> list[Job]:
        task = state.task
        if state.shared_inputs is None:
            # NOTE: context 準備前に一週目が落ちたのに prediction がある異常系。検証材料がないので判定しない
            state.latest_verify_record = {
                "task_id": task.task_id,
                "pass_index": job.pass_index,
                "mode": "skipped",
                "verifier_error": "shared task inputs unavailable",
                "verdict": {"suspicious": False, "confidence": "low", "issues": [], "review_markdown": ""},
            }
            self._write_task_result(state)
            return []
        outcome = state.outcome_for(job.pass_index)
        verify_dir = state.passes_dir / f"verify_{job.pass_index}"
        record = await run_verification_stage(
            task=task,
            shared_inputs=state.shared_inputs,
            pass_index=job.pass_index,
            pass_run_dir=self._pass_run_dir(state, job.pass_index),
            prediction_path=state.output_dir / "prediction.csv",
            verify_dir=verify_dir,
            model_config=self.model_config,
            timeout_seconds=self.verify_timeout_seconds,
            salvaged_error=outcome.salvaged_error if outcome else None,
        )
        state.latest_verify_record = record
        state.verify_records.append(record)
        self._copy_prod_artifact(state, verify_dir / "verdict.json", f"verify_{job.pass_index}_verdict.json")
        self._write_task_result(state)
        verdict = record.get("verdict") or {}
        if self.second_pass_suspicious and bool(verdict.get("suspicious")) and job.pass_index + 1 <= self.max_passes:
            return [Job(kind="second_pass", task_id=task.task_id, pass_index=job.pass_index + 1)]
        return self._final_selection_follow_ups(state)

    async def _run_second_pass(self, state: TaskState, job: Job) -> list[Job]:
        task = state.task
        pass_dir = state.passes_dir / f"pass_{job.pass_index}"
        if state.shared_inputs is None:
            # NOTE: 一週目で context 準備に失敗した task はここで1回だけ再試行する
            try:
                state.shared_inputs = await prepare_shared_task_inputs(
                    task,
                    run_artifact_dir=state.base_dir,
                    model_config=self.model_config,
                )
            except Exception as error:
                error_summary = f"{type(error).__name__}: {error}"
                print(
                    f"[{EXP_NAME}] second_pass_skipped task_id={task.task_id} pass={job.pass_index} "
                    f"error={error_summary}",
                    flush=True,
                )
                state.passes.append(
                    PassOutcome(pass_index=job.pass_index, status="skipped", error=error_summary, run_dir=pass_dir)
                )
                self._write_pass_result(pass_dir, {"status": "skipped", "error": error_summary})
                self._write_adoption(state, reason=f"second pass skipped: {error_summary}")
                self._write_task_result(state)
                return self._final_selection_follow_ups(state)

        briefing = await self._build_second_pass_briefing(state, pass_index=job.pass_index, pass_dir=pass_dir)
        pass_dir.mkdir(parents=True, exist_ok=True)
        (pass_dir / "second_pass_briefing.md").write_text(briefing, encoding="utf-8")
        second_limits = self.limits.model_copy(
            update={
                "task_retries": SECOND_PASS_TASK_RETRIES,
                "task_total_timeout_seconds": SECOND_PASS_TOTAL_TIMEOUT_SECONDS,
            }
        )
        print(
            f"[{EXP_NAME}] second_pass_start task_id={task.task_id} pass={job.pass_index} dir={pass_dir}",
            flush=True,
        )
        previous_prediction_path = state.output_dir / "prediction.csv"
        previous_prediction_bytes = (
            previous_prediction_path.read_bytes() if previous_prediction_path.is_file() else None
        )
        try:
            task_run = await run_task_agent(
                self.agent,
                task,
                output_dir=pass_dir,
                run_artifact_dir=pass_dir,
                shared_inputs=state.shared_inputs,
                model_config=self.model_config,
                dev=self.paths.dev,
                limits=second_limits,
                second_pass_briefing=briefing,
                metrics_recorder=self.metrics_recorder,
                metrics_attribution=self.metrics_attribution,
            )
        except Exception as error:
            error_summary = f"{type(error).__name__}: {error}"
            print(
                f"[{EXP_NAME}] second_pass_failed task_id={task.task_id} pass={job.pass_index} "
                f"error={error_summary}; keeping the previous prediction",
                flush=True,
            )
            state.passes.append(
                PassOutcome(pass_index=job.pass_index, status="failed", error=error_summary, run_dir=pass_dir)
            )
            self._write_pass_result(pass_dir, {"status": "failed", "error": error_summary})
            self._write_adoption(state, reason=f"second pass failed: {error_summary}")
            self._write_task_result(state)
            return self._final_selection_follow_ups(state)
        self._record_pass_success(state, task_run, pass_index=job.pass_index, run_dir=pass_dir, limits=second_limits)
        adopted = True
        adoption_reason = "second pass completed"
        if task_run.salvaged_error and previous_prediction_bytes is not None:
            # NOTE: suspicious 陽性で走った二週目が validation salvage になった場合は、
            # 採用判断も不安定なことが多い。既存 prediction を壊さず、pass2 成果物だけ残す。
            _write_bytes_atomic(state.output_dir / "prediction.csv", previous_prediction_bytes)
            if state.passes:
                state.passes[-1].prediction_written = False
            adopted = False
            adoption_reason = "salvaged second pass kept previous prediction"
            self._write_task_result(state)
        self._write_pass_result(
            pass_dir,
            {
                "status": "salvaged" if task_run.salvaged_error else "ok",
                "attempt": task_run.attempt,
                "salvaged_error": task_run.salvaged_error,
                "adopted": adopted,
            },
        )
        self._write_adoption(state, reason=adoption_reason)
        return self._follow_ups_after_pass(state, pass_index=job.pass_index)

    async def _run_final_select(self, state: TaskState) -> list[Job]:
        task = state.task
        if state.shared_inputs is None:
            self._write_adoption(state, reason="final selection skipped: shared task inputs unavailable")
            self._write_task_result(state)
            return []

        candidates = self._final_selection_candidates(state)
        if len(candidates) < 2:
            self._write_adoption(state, reason="final selection skipped: fewer than two candidate predictions")
            self._write_task_result(state)
            return []

        selection_dir = state.passes_dir / "final_select"
        print(
            f"[{EXP_NAME}] final_select_start task_id={task.task_id} candidates="
            f"{[candidate.pass_index for candidate in candidates]} dir={selection_dir}",
            flush=True,
        )
        try:
            result = await run_final_selection_stage(
                task=task,
                candidates=candidates,
                shared_inputs=state.shared_inputs,
                model_config=self.model_config,
                selection_dir=selection_dir,
                timeout_seconds=self.final_selection_timeout_seconds,
            )
        except Exception as error:
            error_summary = f"{type(error).__name__}: {error}"
            print(
                f"[{EXP_NAME}] final_select_failed task_id={task.task_id} error={error_summary}; "
                "keeping current prediction",
                flush=True,
            )
            state.final_selection_record = {"mode": "failed", "error": error_summary}
            self._write_adoption(state, reason=f"final selection failed: {error_summary}")
            self._write_task_result(state)
            return []

        write_prediction(state.output_dir, result.final_table)
        state.prediction_path = state.output_dir / "prediction.csv"
        state.selected_pass_index = result.winner.pass_index
        state.final_selection_record = result.record
        self._copy_prod_artifact(state, selection_dir / "decision.json", "final_selection.json")
        self._write_adoption(state, reason=f"final selection chose pass {result.winner.pass_index}")
        self._write_task_result(state)
        return []

    def _record_pass_success(
        self,
        state: TaskState,
        task_run: TaskAgentRun,
        *,
        pass_index: int,
        run_dir: Path,
        limits: RunLimits,
    ) -> None:
        task = state.task
        prediction_path = write_prediction(state.output_dir, task_run.final_table)
        if self.max_passes > 1:
            # NOTE: pass ごとのスナップショットを残し、二週目 briefing と dev レポートの材料にする。
            # 一週目の run dir は passes/ の外なので pass_1 ディレクトリへ書き分ける。
            # 機能無効時 (max_passes=1) は passes/ を作らず p.v03 と同じレイアウトを保つ
            snapshot_dir = state.passes_dir / f"pass_{pass_index}" if pass_index == 1 else run_dir
            write_prediction(snapshot_dir, task_run.final_table)
        log_path = write_success_log(
            task_run.log_dir,
            timer=task_run.timer,
            question=task.question,
            difficulty=task.difficulty,
            model_config=self.model_config,
            messages=task_run.messages,
            usage=task_run.usage,
            output=task_run.output,
            prediction_path=prediction_path,
            run_id=task_run.run_id,
            limits=limits,
            attempt=task_run.attempt,
            max_attempts=task_run.max_attempts,
            work_dir=task_run.work_dir,
            vllm_metrics=task_run.vllm_metrics,
        )
        state.reasoning_summary = task_run.output.reasoning_summary
        state.prediction_path = prediction_path
        state.log_path = log_path
        state.passes.append(
            PassOutcome(
                pass_index=pass_index,
                status="salvaged" if task_run.salvaged_error else "ok",
                prediction_written=True,
                attempt=task_run.attempt,
                salvaged_error=task_run.salvaged_error,
                run_dir=run_dir,
            )
        )
        self._write_task_result(state)
        print(
            f"[{EXP_NAME}] done task_id={task.task_id} pass={pass_index} prediction={prediction_path} log={log_path}",
            flush=True,
        )

    def _follow_ups_after_pass(self, state: TaskState, *, pass_index: int) -> list[Job]:
        if pass_index >= self.max_passes:
            return self._final_selection_follow_ups(state)
        if (state.output_dir / "prediction.csv").exists():
            # NOTE: 途中失敗でも complete_task の eager write が prediction を残していることが
            # あるため、成功/失敗ではなくファイルの有無で検証行きを決める
            return [Job(kind="verify", task_id=state.task.task_id, pass_index=pass_index)]
        return [Job(kind="second_pass", task_id=state.task.task_id, pass_index=pass_index + 1)]

    def _final_selection_follow_ups(self, state: TaskState) -> list[Job]:
        if len(self._final_selection_candidates(state)) < 2:
            return []
        return [Job(kind="final_select", task_id=state.task.task_id, pass_index=state.adopted_pass() or 0)]

    def _final_selection_candidates(self, state: TaskState) -> list[FinalSelectionCandidateInput]:
        candidates: list[FinalSelectionCandidateInput] = []
        seen: set[int] = set()
        for outcome in sorted(state.passes, key=lambda item: item.pass_index):
            if outcome.pass_index in seen:
                continue
            prediction_path = state.passes_dir / f"pass_{outcome.pass_index}" / "prediction.csv"
            table = read_prediction_table(prediction_path)
            if table is None:
                continue
            candidates.append(
                build_candidate_from_pass(
                    pass_index=outcome.pass_index,
                    table=table,
                    status=outcome.status,
                    prediction_path=prediction_path,
                    run_dir=outcome.run_dir,
                    salvaged_error=outcome.salvaged_error,
                    error=outcome.error,
                    verification_record=self._verification_record_for(state, outcome.pass_index),
                )
            )
            seen.add(outcome.pass_index)
        return candidates

    def _verification_record_for(self, state: TaskState, pass_index: int) -> dict[str, Any] | None:
        for record in reversed(state.verify_records):
            if record.get("pass_index") == pass_index:
                return record
        verdict_path = state.passes_dir / f"verify_{pass_index}" / "verdict.json"
        if not verdict_path.is_file():
            return None
        try:
            payload = json.loads(verdict_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def _pass_run_dir(self, state: TaskState, pass_index: int) -> Path:
        return state.base_dir if pass_index == 1 else state.passes_dir / f"pass_{pass_index}"

    async def _build_second_pass_briefing(self, state: TaskState, *, pass_index: int, pass_dir: Path) -> str:
        prior_index = pass_index - 1
        handoff = "(no prior attempt logs)"
        try:
            # NOTE: attempt handoff の要約機構を pass 間の引き継ぎに流用する。next_attempt を
            # 最大 attempt 数 + 1 にして前 pass の全 attempt を対象にする
            handoff = await render_attempt_handoff(
                self._pass_run_dir(state, prior_index),
                next_attempt=self.limits.max_attempts() + 1,
                model_config=self.model_config,
                handoff_dir=pass_dir / "briefing",
            )
        except Exception as error:
            handoff = f"(failed to summarize the previous pass: {type(error).__name__}: {error})"
        if handoff == "(none)":
            handoff = "(no prior attempt logs)"
        preview_path = state.passes_dir / f"pass_{prior_index}" / "prediction.csv"
        if not preview_path.is_file():
            preview_path = state.output_dir / "prediction.csv"
        sections = [
            f"[previous_pass_summary]\n{handoff}",
            f"[verification_review]\n{self._render_verification_review(state)}",
            f"[previous_prediction_preview]\n{_render_prediction_preview(preview_path)}",
        ]
        return truncate_middle("\n\n".join(sections), limit=SECOND_PASS_BRIEFING_CHAR_LIMIT)

    def _render_verification_review(self, state: TaskState) -> str:
        record = state.latest_verify_record
        if record is None:
            return "(no verification ran: the previous pass produced no prediction)"
        if record.get("verifier_error"):
            return f"(verifier unavailable: {record['verifier_error']})"
        verdict = record.get("verdict") or {}
        lines = [f"- suspicious: {verdict.get('suspicious')} (confidence: {verdict.get('confidence')})"]
        issues = verdict.get("issues") or []
        if issues:
            lines.append("- issues:")
            lines.extend(f"  - {issue}" for issue in issues)
        review = str(verdict.get("review_markdown") or "").strip()
        if review:
            lines.extend(["", review])
        return "\n".join(lines)

    def _write_adoption(self, state: TaskState, *, reason: str) -> None:
        payload: dict[str, Any] = {
            "task_id": state.task.task_id,
            "adopted_pass": state.adopted_pass(),
            "reason": reason,
        }
        if state.final_selection_record is not None:
            payload["final_selection"] = {
                "mode": state.final_selection_record.get("mode"),
                "selected_pass_index": state.final_selection_record.get("selected_pass_index"),
                "error": state.final_selection_record.get("error"),
            }
        _write_json(state.passes_dir / "adoption.json", payload)
        self._copy_prod_artifact(state, state.passes_dir / "adoption.json", "adoption.json")

    def _write_pass_result(self, pass_dir: Path, payload: dict[str, Any]) -> None:
        _write_json(pass_dir / "second_pass_result.json", payload)

    def _write_task_result(self, state: TaskState) -> None:
        payload: dict[str, Any] = {
            "task_id": state.task.task_id,
            "reasoning_summary": state.reasoning_summary if self.paths.dev else "",
            "prediction_path": str(state.prediction_path) if state.prediction_path else None,
            "log_path": str(state.log_path) if state.log_path else None,
            "passes": [outcome.summary() for outcome in state.passes],
            "adopted_pass": state.adopted_pass(),
        }
        record = state.latest_verify_record
        if record is not None:
            verdict = record.get("verdict") or {}
            payload["verify"] = {
                "pass_index": record.get("pass_index"),
                "mode": record.get("mode"),
                "suspicious": verdict.get("suspicious"),
                "confidence": verdict.get("confidence"),
                "error": record.get("verifier_error"),
            }
        if state.final_selection_record is not None:
            payload["final_selection"] = {
                "mode": state.final_selection_record.get("mode"),
                "selected_pass_index": state.final_selection_record.get("selected_pass_index"),
                "error": state.final_selection_record.get("error"),
            }
        state.artifact_dir.mkdir(parents=True, exist_ok=True)
        (state.artifact_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )

    def _copy_prod_artifact(self, state: TaskState, source: Path, filename: str) -> None:
        # NOTE: prod では pass 成果物が /tmp 配下に置かれるため、小さな判定 JSON だけ /logs へ複製する
        if self.paths.dev or not source.is_file():
            return
        state.artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, state.artifact_dir / filename)


def _render_prediction_preview(path: Path) -> str:
    if not path.is_file():
        return "(no previous prediction)"
    try:
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
    except (OSError, csv.Error):
        return "(previous prediction is unreadable)"
    if not rows:
        return "(previous prediction is empty)"
    header, body = rows[0], rows[1:]
    lines = [f"columns: {header}", f"row_count: {len(body)}"]
    if body:
        lines.append("preview_rows:")
        for row in body[:SECOND_PASS_PREDICTION_PREVIEW_ROWS]:
            lines.append("  " + ",".join(row))
        if len(body) > SECOND_PASS_PREDICTION_PREVIEW_ROWS:
            lines.append(f"  ... ({len(body) - SECOND_PASS_PREDICTION_PREVIEW_ROWS} more rows)")
    return "\n".join(lines)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(path)
