from __future__ import annotations

import dataclasses
import json
import traceback
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TextIO

from pydantic import BaseModel
from pydantic_ai import AgentRunResultEvent
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.usage import RunUsage

from ..agent.schema import CompleteTaskOutput
from ..config import ModelConfig, RunLimits
from ..core.text import compact_one_line, to_jsonable


class TaskRunTimer(BaseModel):
    task_id: str
    started_at: datetime
    perf_started_at: float

    @classmethod
    def start(cls, task_id: str) -> TaskRunTimer:
        return cls(task_id=task_id, started_at=datetime.now(UTC), perf_started_at=perf_counter())

    def elapsed_seconds(self) -> float:
        return round(perf_counter() - self.perf_started_at, 3)


class LiveLogWriter:
    def __init__(self, *, task_id: str, file: TextIO) -> None:
        self.task_id = task_id
        self.file = file

    def emit(self, kind: str, name: str, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        line = f"{timestamp} | INFO    | {self.task_id:<10} | {kind:<6} | {name:<10} | {message}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


@contextmanager
def task_live_logger(output_dir: Path, *, task_id: str, enabled: bool) -> Iterator[LiveLogWriter | None]:
    if not enabled:
        yield None
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    live_log_path = output_dir / "live.log"
    with live_log_path.open("w", encoding="utf-8") as file:
        yield LiveLogWriter(task_id=task_id, file=file)


async def collect_live_agent_result(
    events: AsyncIterator[Any],
    *,
    task_id: str,
    prompt: str,
    live_logger: LiveLogWriter,
) -> Any:
    result = None
    live_logger.emit("TASK", task_id, f"question={compact_one_line(prompt, limit=180)}")
    async for event in events:
        _log_stream_event(event, live_logger)
        if isinstance(event, AgentRunResultEvent):
            result = event.result

    if result is None:
        raise RuntimeError("Agent stream ended without a final result")
    return result


def write_success_log(
    output_dir: Path,
    *,
    timer: TaskRunTimer,
    question: str,
    difficulty: str,
    model_config: ModelConfig,
    messages: list[ModelMessage],
    usage: RunUsage | None,
    output: CompleteTaskOutput,
    prediction_path: Path | None,
    run_id: str | None,
    limits: RunLimits,
    attempt: int = 1,
    max_attempts: int = 1,
    work_dir: Path | None = None,
    vllm_metrics: dict[str, Any] | None = None,
) -> Path:
    return _write_execution_log(
        output_dir,
        timer=timer,
        question=question,
        difficulty=difficulty,
        model_config=model_config,
        messages=messages,
        status="success",
        usage=usage,
        output=output.model_dump(mode="json"),
        prediction_path=prediction_path,
        run_id=run_id,
        limits=limits,
        attempt=attempt,
        max_attempts=max_attempts,
        work_dir=work_dir,
        vllm_metrics=vllm_metrics,
        error=None,
    )


def write_error_log(
    output_dir: Path,
    *,
    timer: TaskRunTimer,
    question: str,
    difficulty: str,
    model_config: ModelConfig,
    messages: list[ModelMessage],
    error: BaseException,
    limits: RunLimits,
    attempt: int = 1,
    max_attempts: int = 1,
    work_dir: Path | None = None,
    vllm_metrics: dict[str, Any] | None = None,
) -> Path:
    return _write_execution_log(
        output_dir,
        timer=timer,
        question=question,
        difficulty=difficulty,
        model_config=model_config,
        messages=messages,
        status="error",
        usage=None,
        output=None,
        prediction_path=None,
        run_id=None,
        limits=limits,
        attempt=attempt,
        max_attempts=max_attempts,
        work_dir=work_dir,
        vllm_metrics=vllm_metrics,
        error=error,
    )


def write_attempt_aborted_marker(
    output_dir: Path,
    *,
    timer: TaskRunTimer,
    question: str,
    difficulty: str,
    error: BaseException,
    limits: RunLimits,
    attempt: int,
    max_attempts: int,
    work_dir: Path | None = None,
    vllm_metrics: dict[str, Any] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    elapsed_seconds = timer.elapsed_seconds()
    payload = {
        "log_schema_version": 2,
        "task_id": timer.task_id,
        "status": "aborted",
        "started_at": timer.started_at.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "question": question,
        "difficulty": difficulty,
        "attempt": attempt,
        "max_attempts": max_attempts,
        "attempt_outcome": _attempt_outcome("error", error=error, attempt=attempt, max_attempts=max_attempts),
        "limits": limits.model_dump(),
        "app_tps": _app_tps(None, elapsed_seconds),
        "vllm_metrics": vllm_metrics,
        "work_dir": str(work_dir) if work_dir else None,
        "review_log_paths": _list_review_logs(work_dir),
        "error": _serialize_error(error),
    }
    path = output_dir / "attempt_aborted.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_execution_log(
    output_dir: Path,
    *,
    timer: TaskRunTimer,
    question: str,
    difficulty: str,
    model_config: ModelConfig,
    messages: list[ModelMessage],
    status: str,
    usage: RunUsage | None,
    output: dict[str, Any] | None,
    prediction_path: Path | None,
    run_id: str | None,
    limits: RunLimits,
    attempt: int,
    max_attempts: int,
    work_dir: Path | None,
    vllm_metrics: dict[str, Any] | None,
    error: BaseException | None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    completed_at = datetime.now(UTC)
    elapsed_seconds = timer.elapsed_seconds()
    usage_payload = _usage_to_dict(usage)
    serialized_messages = serialize_model_messages(messages)
    payload: dict[str, Any] = {
        "log_schema_version": 2,
        "task_id": timer.task_id,
        "status": status,
        "started_at": timer.started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "question": question,
        "difficulty": difficulty,
        "attempt": attempt,
        "max_attempts": max_attempts,
        "attempt_outcome": _attempt_outcome(status, error=error, attempt=attempt, max_attempts=max_attempts),
        "limits": limits.model_dump(),
        "model": _model_config_summary(model_config),
        "run_id": run_id,
        "usage": usage_payload,
        "app_tps": _app_tps(usage_payload, elapsed_seconds),
        "vllm_metrics": vllm_metrics,
        "prediction_path": str(prediction_path) if prediction_path else None,
        "output": output,
        "work_dir": str(work_dir) if work_dir else None,
        "review_log_paths": _list_review_logs(work_dir),
        "final_check_path": str(work_dir / "final_check.json")
        if work_dir and (work_dir / "final_check.json").exists()
        else None,
        "message_count": len(messages),
        "messages": serialized_messages,
        "model_responses": summarize_model_responses(messages),
        "actions": extract_actions(messages),
        "error": _serialize_error(error) if error else None,
    }

    log_path = output_dir / "execution_log.json"
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return log_path


def extract_actions(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        for part_index, part in enumerate(message.parts):
            part_kind = getattr(part, "part_kind", None)
            if part_kind in {"tool-call", "builtin-tool-call"}:
                actions.append(
                    {
                        "message_index": message_index,
                        "part_index": part_index,
                        "type": part_kind,
                        "tool_name": getattr(part, "tool_name", None),
                        "tool_call_id": getattr(part, "tool_call_id", None),
                        "args": _tool_call_args(part),
                    }
                )
            elif part_kind in {"tool-return", "builtin-tool-return"}:
                actions.append(
                    {
                        "message_index": message_index,
                        "part_index": part_index,
                        "type": part_kind,
                        "tool_name": getattr(part, "tool_name", None),
                        "tool_call_id": getattr(part, "tool_call_id", None),
                        "content": to_jsonable(getattr(part, "content", None)),
                    }
                )
    return actions


def serialize_model_messages(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    return json.loads(ModelMessagesTypeAdapter.dump_json(messages, indent=2).decode("utf-8"))


def summarize_model_responses(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    responses: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if getattr(message, "kind", None) != "response":
            continue
        usage = _usage_to_dict(getattr(message, "usage", None))
        responses.append(
            {
                "message_index": message_index,
                "model_name": getattr(message, "model_name", None),
                "provider_name": getattr(message, "provider_name", None),
                "provider_url": getattr(message, "provider_url", None),
                "provider_response_id": getattr(message, "provider_response_id", None),
                "finish_reason": to_jsonable(getattr(message, "finish_reason", None)),
                "timestamp": _datetime_iso(getattr(message, "timestamp", None)),
                "usage": usage,
                "details": usage.get("details", {}) if isinstance(usage, dict) else {},
                "provider_details": to_jsonable(getattr(message, "provider_details", None)),
                "parts": _response_part_summary(getattr(message, "parts", [])),
            }
        )
    return responses


def _model_config_summary(model_config: ModelConfig) -> dict[str, Any]:
    return {
        "main": _role_config_summary(model_config.main),
        "output_field_reviewer": _role_config_summary(model_config.output_field_reviewer),
        "attempt_handoff": _role_config_summary(model_config.attempt_handoff),
    }


def _role_config_summary(role: Any) -> dict[str, Any]:
    model = role.model
    return {
        "provider": model.provider,
        "base_url": model.base_url,
        "model_name": model.model_name,
        "max_tokens": model.max_tokens,
        "thinking_enabled": model.thinking_enabled,
        "model_request_timeout_seconds": role.model_request_timeout_seconds,
        "timeout_seconds": role.timeout_seconds,
        "extra_body": to_jsonable(model.extra_body()),
    }


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if dataclasses.is_dataclass(usage):
        return to_jsonable(dataclasses.asdict(usage))
    return to_jsonable(usage)


def _app_tps(usage: dict[str, Any] | None, elapsed_seconds: float) -> dict[str, float | None]:
    if not usage or elapsed_seconds <= 0:
        return {
            "output_tokens_per_second": None,
            "total_tokens_per_second": None,
        }
    input_tokens = _numeric(usage.get("input_tokens"))
    output_tokens = _numeric(usage.get("output_tokens"))
    total_tokens = input_tokens + output_tokens
    return {
        "output_tokens_per_second": round(output_tokens / elapsed_seconds, 6),
        "total_tokens_per_second": round(total_tokens / elapsed_seconds, 6),
    }


def _response_part_summary(parts: Any) -> dict[str, Any]:
    summary = {
        "text": 0,
        "thinking": 0,
        "tool_calls": 0,
        "builtin_tool_calls": 0,
        "text_chars": 0,
        "thinking_chars": 0,
        "tool_names": [],
    }
    tool_names: list[str] = []
    for part in parts or []:
        part_kind = getattr(part, "part_kind", "")
        if part_kind == "text":
            summary["text"] += 1
            summary["text_chars"] += len(str(getattr(part, "content", "")))
        elif part_kind == "thinking":
            summary["thinking"] += 1
            summary["thinking_chars"] += len(str(getattr(part, "content", "")))
        elif part_kind == "tool-call":
            summary["tool_calls"] += 1
            tool_name = getattr(part, "tool_name", None)
            if tool_name:
                tool_names.append(str(tool_name))
        elif part_kind == "builtin-tool-call":
            summary["builtin_tool_calls"] += 1
    summary["tool_names"] = tool_names
    return summary


def _datetime_iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return None


def _numeric(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def _attempt_outcome(
    status: str,
    *,
    error: BaseException | None,
    attempt: int,
    max_attempts: int,
) -> dict[str, Any]:
    if error is None:
        return {
            "status": status,
            "reason": "final_output_completed",
            "retry_scheduled": False,
        }

    return {
        "status": "error",
        "reason": _classify_attempt_error(error),
        "retry_scheduled": attempt < max_attempts,
        "error_type": type(error).__name__,
        "error_message": compact_one_line(str(error), limit=1_000),
    }


def _classify_attempt_error(error: BaseException) -> str:
    error_type = type(error).__name__
    if error_type in {"TimeoutError"}:
        return "attempt_timeout"
    if error_type == "FinalCheckMismatchError":
        return "missing_or_invalid_final_check"
    if error_type == "UsageLimitExceeded":
        return "usage_limit_exceeded"
    if error_type == "RepeatedRunPythonAbort":
        return "repeated_identical_run_python"
    if error_type == "UnexpectedModelBehavior":
        return "model_behavior_or_retry_limit"
    if "Model" in error_type or "API" in error_type or "HTTP" in error_type:
        return "model_provider_error"
    return "exception"


def _list_review_logs(work_dir: Path | None) -> list[str]:
    if work_dir is None:
        return []
    review_dir = work_dir / "reviews"
    if not review_dir.is_dir():
        return []
    return [str(path) for path in sorted(review_dir.glob("*.jsonl"))]


def _log_stream_event(event: Any, live_logger: LiveLogWriter) -> None:
    event_kind = getattr(event, "event_kind", None)
    if event_kind == "function_tool_call":
        part = event.part
        live_logger.emit("TOOL", part.tool_name, _summarize_tool_args(part.tool_name, _tool_call_args(part)))
        return

    if event_kind == "function_tool_result":
        result = event.result
        content = to_jsonable(getattr(result, "content", None))
        live_logger.emit("RESULT", result.tool_name, _summarize_tool_result(content))
        return

    if event_kind == "part_end":
        part = event.part
        part_kind = getattr(part, "part_kind", None)
        if part_kind in {"text", "thinking"}:
            live_logger.emit("MODEL", part_kind, compact_one_line(part.content, limit=180))
        return

    if event_kind == "final_result":
        tool_name = getattr(event, "tool_name", None)
        suffix = f" via {tool_name}" if tool_name else ""
        live_logger.emit("FINAL", "result", suffix.lstrip() or "structured output selected")
        return

    if event_kind == "agent_run_result":
        live_logger.emit("DONE", "agent", "result ready")


def _summarize_tool_args(tool_name: str, args: Any) -> str:
    if isinstance(args, dict) and tool_name == "run_python":
        code = str(args.get("code", ""))
        lines = [line.strip() for line in code.splitlines() if line.strip()]
        preview = lines[0] if lines else "<empty>"
        return f"lines={len(code.splitlines())} preview={compact_one_line(preview, limit=120)}"

    return _compact_json(args, limit=220)


def _summarize_tool_result(content: Any) -> str:
    if isinstance(content, dict) and content.get("kind") == "error":
        return (
            f"error={content.get('error_type', 'unknown')} "
            f"message={compact_one_line(str(content.get('message', '')), limit=160)}"
        )

    return _compact_json(content, limit=220)


def _compact_json(value: Any, *, limit: int = 220) -> str:
    text = json.dumps(to_jsonable(value), ensure_ascii=False, separators=(",", ":"))
    return compact_one_line(text, limit=limit)


def _tool_call_args(part: Any) -> Any:
    args_as_dict = getattr(part, "args_as_dict", None)
    if callable(args_as_dict):
        return to_jsonable(args_as_dict())
    return to_jsonable(getattr(part, "args", None))


def _serialize_error(error: BaseException) -> dict[str, str]:
    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
