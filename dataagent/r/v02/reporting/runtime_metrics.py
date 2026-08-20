from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from ..core.tasks import task_id_sort_key

USAGE_TOKEN_KEYS = (
    "input_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
    "output_tokens",
    "input_audio_tokens",
    "cache_audio_read_tokens",
    "output_audio_tokens",
)


def write_runtime_reports(logs_dir: Path) -> None:
    task_records = [_summarize_task_runtime(task_dir) for task_dir in _iter_task_dirs(logs_dir)]
    task_records = [record for record in task_records if record is not None]
    summary = _summarize_run_runtime(task_records, logs_dir=logs_dir)

    (logs_dir / "runtime_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_per_task_runtime(logs_dir / "per_task_runtime.csv", task_records)


def _iter_task_dirs(logs_dir: Path) -> list[Path]:
    predictions_dir = logs_dir / "predictions"
    root = predictions_dir if predictions_dir.is_dir() else logs_dir
    return sorted(
        (path for path in root.iterdir() if path.is_dir() and path.name.startswith("task_")),
        key=lambda path: task_id_sort_key(path.name),
    )


def _summarize_task_runtime(task_dir: Path) -> dict[str, Any] | None:
    attempt_logs = _load_attempt_logs(task_dir)
    if not attempt_logs:
        return None

    review_records = _load_review_records(task_dir)
    task_id = str(attempt_logs[-1].get("task_id") or task_dir.name)
    status = (
        "success"
        if any(log.get("status") == "success" for log in attempt_logs)
        else str(attempt_logs[-1].get("status", "unknown"))
    )
    started_values = [_parse_datetime(log.get("started_at")) for log in attempt_logs]
    completed_values = [_parse_datetime(log.get("completed_at")) for log in attempt_logs]
    started_values = [value for value in started_values if value is not None]
    completed_values = [value for value in completed_values if value is not None]
    first_started_at = min(started_values) if started_values else None
    completed_at = max(completed_values) if completed_values else None
    wall_seconds = _elapsed_between(first_started_at, completed_at)
    attempt_elapsed_seconds = sum(_number(log.get("elapsed_seconds")) for log in attempt_logs)
    review_elapsed_seconds = sum(_number(record.get("elapsed_seconds")) for record in review_records)
    main_usage = _sum_usages(log.get("usage") for log in attempt_logs)
    reviewer_usage = _sum_usages(_review_usage(record) for record in review_records)
    total_usage = _merge_usages(main_usage, reviewer_usage)
    vllm_tps = _merge_vllm_deltas(_load_task_vllm_deltas(task_dir))

    return {
        "task_id": task_id,
        "difficulty": str(attempt_logs[-1].get("difficulty") or ""),
        "status": status,
        "attempts": len(attempt_logs),
        "first_started_at": first_started_at.isoformat() if first_started_at else None,
        "completed_at": completed_at.isoformat() if completed_at else None,
        "wall_seconds": wall_seconds,
        "wall_minutes": _duration_minutes(wall_seconds),
        "wall_hours": _duration_hours(wall_seconds),
        "attempt_elapsed_seconds": round(attempt_elapsed_seconds, 3),
        "review_elapsed_seconds": round(review_elapsed_seconds, 3),
        "review_calls": len(review_records),
        "message_count": sum(int(_number(log.get("message_count"))) for log in attempt_logs),
        "action_count": sum(len(log.get("actions") or []) for log in attempt_logs),
        "main_usage": main_usage,
        "reviewer_usage": reviewer_usage,
        "total_usage": total_usage,
        "app_tps": _app_tps(total_usage, wall_seconds, main_usage=main_usage, reviewer_usage=reviewer_usage),
        "vllm_tps": vllm_tps,
        "throughput": _throughput(
            total_usage,
            wall_seconds,
            main_usage=main_usage,
            reviewer_usage=reviewer_usage,
        ),
    }


def _load_attempt_logs(task_dir: Path) -> list[dict[str, Any]]:
    logs: list[dict[str, Any]] = []
    for path in sorted((task_dir / "logs").glob("attempt_*/execution_log.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            logs.append(payload)
    return logs


def _load_review_records(task_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((task_dir / "work" / "reviews").glob("*.jsonl")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records


def _summarize_run_runtime(task_records: list[dict[str, Any]], *, logs_dir: Path) -> dict[str, Any]:
    started_values = [_parse_datetime(record.get("first_started_at")) for record in task_records]
    completed_values = [_parse_datetime(record.get("completed_at")) for record in task_records]
    started_values = [value for value in started_values if value is not None]
    completed_values = [value for value in completed_values if value is not None]
    started_at = min(started_values) if started_values else None
    completed_at = max(completed_values) if completed_values else None
    wall_seconds = _elapsed_between(started_at, completed_at)
    total_usage = _sum_usages(record.get("total_usage") for record in task_records)
    main_usage = _sum_usages(record.get("main_usage") for record in task_records)
    reviewer_usage = _sum_usages(record.get("reviewer_usage") for record in task_records)
    run_vllm_delta = _load_json_object(logs_dir / "vllm_metrics" / "run_delta.json")
    run_vllm_tps = run_vllm_delta.get("tps") if isinstance(run_vllm_delta.get("tps"), dict) else None

    return {
        "tasks": len(task_records),
        "successful_tasks": sum(1 for record in task_records if record.get("status") == "success"),
        "attempts": sum(int(record.get("attempts") or 0) for record in task_records),
        "started_at": started_at.isoformat() if started_at else None,
        "completed_at": completed_at.isoformat() if completed_at else None,
        "wall_seconds": wall_seconds,
        "wall_minutes": _duration_minutes(wall_seconds),
        "wall_hours": _duration_hours(wall_seconds),
        "task_wall_seconds": _stats(_numbers(record.get("wall_seconds") for record in task_records)),
        "task_wall_minutes": _stats(_numbers(record.get("wall_minutes") for record in task_records)),
        "task_wall_hours": _stats(_numbers(record.get("wall_hours") for record in task_records)),
        "attempt_elapsed_seconds": _stats(_numbers(record.get("attempt_elapsed_seconds") for record in task_records)),
        "review_elapsed_seconds": _stats(_numbers(record.get("review_elapsed_seconds") for record in task_records)),
        "main_usage": main_usage,
        "reviewer_usage": reviewer_usage,
        "total_usage": total_usage,
        "app_tps": _app_tps(total_usage, wall_seconds, main_usage=main_usage, reviewer_usage=reviewer_usage),
        "vllm_tps": run_vllm_tps,
        "vllm_metrics": run_vllm_delta or None,
        "throughput": _throughput(
            total_usage,
            wall_seconds,
            main_usage=main_usage,
            reviewer_usage=reviewer_usage,
        ),
    }


def _write_per_task_runtime(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "task_id",
                "difficulty",
                "status",
                "attempts",
                "wall_seconds",
                "wall_minutes",
                "wall_hours",
                "attempt_elapsed_seconds",
                "review_elapsed_seconds",
                "app_total_tps",
                "app_output_tps",
                "app_main_output_tps",
                "app_reviewer_output_tps",
                "vllm_generation_tps",
                "vllm_total_tps",
                "vllm_generation_tokens_per_decode_second",
                "main_input_tokens",
                "main_cache_read_tokens",
                "main_output_tokens",
                "reviewer_input_tokens",
                "reviewer_output_tokens",
                "total_input_tokens",
                "total_output_tokens",
                "total_tokens",
                "reasoning_tokens",
                "requests",
                "tool_calls",
                "total_tokens_per_wall_second",
                "output_tokens_per_wall_second",
                "output_tokens_per_request",
                "main_output_tokens_per_request",
                "reviewer_output_tokens_per_request",
                "wall_seconds_per_request",
                "message_count",
                "action_count",
                "review_calls",
            ]
        )
        for record in records:
            main_usage = record["main_usage"]
            reviewer_usage = record["reviewer_usage"]
            total_usage = record["total_usage"]
            throughput = record["throughput"]
            app_tps = record["app_tps"]
            vllm_tps = record["vllm_tps"] or {}
            writer.writerow(
                [
                    record["task_id"],
                    record["difficulty"],
                    record["status"],
                    record["attempts"],
                    _format_float(record.get("wall_seconds")),
                    _format_float(record.get("wall_minutes")),
                    _format_float(record.get("wall_hours")),
                    _format_float(record.get("attempt_elapsed_seconds")),
                    _format_float(record.get("review_elapsed_seconds")),
                    _format_float(app_tps.get("total_tokens_per_second")),
                    _format_float(app_tps.get("output_tokens_per_second")),
                    _format_float(app_tps.get("main_output_tokens_per_second")),
                    _format_float(app_tps.get("reviewer_output_tokens_per_second")),
                    _format_float(vllm_tps.get("generation_tokens_per_second")),
                    _format_float(vllm_tps.get("total_tokens_per_second")),
                    _format_float(vllm_tps.get("generation_tokens_per_decode_second")),
                    main_usage["input_tokens"],
                    main_usage["cache_read_tokens"],
                    main_usage["output_tokens"],
                    reviewer_usage["input_tokens"],
                    reviewer_usage["output_tokens"],
                    total_usage["input_tokens"],
                    total_usage["output_tokens"],
                    total_usage["total_tokens"],
                    total_usage["reasoning_tokens"],
                    total_usage["requests"],
                    total_usage["tool_calls"],
                    _format_float(throughput.get("total_tokens_per_wall_second")),
                    _format_float(throughput.get("output_tokens_per_wall_second")),
                    _format_float(throughput.get("output_tokens_per_request")),
                    _format_float(throughput.get("main_output_tokens_per_request")),
                    _format_float(throughput.get("reviewer_output_tokens_per_request")),
                    _format_float(throughput.get("wall_seconds_per_request")),
                    record["message_count"],
                    record["action_count"],
                    record["review_calls"],
                ]
            )


def _sum_usages(usages: Any) -> dict[str, int]:
    total = _empty_usage()
    for usage in usages or []:
        if not isinstance(usage, dict):
            continue
        for key in USAGE_TOKEN_KEYS:
            total[key] += int(_number(usage.get(key)))
        total["reasoning_tokens"] += int(_number(usage.get("reasoning_tokens")))
        details = usage.get("details")
        if isinstance(details, dict):
            total["reasoning_tokens"] += int(_number(details.get("reasoning_tokens")))
        total["requests"] += int(_number(usage.get("requests")))
        total["tool_calls"] += int(_number(usage.get("tool_calls")))
    total["non_cached_input_tokens"] = max(total["input_tokens"] - total["cache_read_tokens"], 0)
    total["total_tokens"] = total["input_tokens"] + total["output_tokens"]
    return total


def _empty_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
        "input_audio_tokens": 0,
        "cache_audio_read_tokens": 0,
        "output_audio_tokens": 0,
        "reasoning_tokens": 0,
        "requests": 0,
        "tool_calls": 0,
        "non_cached_input_tokens": 0,
        "total_tokens": 0,
    }


def _merge_usages(*usages: dict[str, int]) -> dict[str, int]:
    merged = _empty_usage()
    for usage in usages:
        for key in merged:
            merged[key] += int(usage.get(key, 0))
    merged["non_cached_input_tokens"] = max(merged["input_tokens"] - merged["cache_read_tokens"], 0)
    merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
    return merged


def _review_usage(record: dict[str, Any]) -> dict[str, Any] | None:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return None
    usage = metadata.get("usage")
    return usage if isinstance(usage, dict) else None


def _load_task_vllm_deltas(task_dir: Path) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = []
    for path in sorted((task_dir / "logs").glob("attempt_*/vllm_metrics/delta.json")):
        payload = _load_json_object(path)
        if payload:
            deltas.append(payload)
    return deltas


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _merge_vllm_deltas(deltas: list[dict[str, Any]]) -> dict[str, float | None] | None:
    available = [delta for delta in deltas if delta.get("status") == "available"]
    if not available:
        return None

    interval_seconds = sum(_number(delta.get("interval_seconds")) for delta in available)
    prompt_tokens = sum(_number(_nested(delta, "tokens", "prompt")) for delta in available)
    generation_tokens = sum(_number(_nested(delta, "tokens", "generation")) for delta in available)
    decode_seconds = sum(_number(_nested(delta, "latency_seconds", "decode", "sum")) for delta in available)
    total_tokens = prompt_tokens + generation_tokens
    return {
        "prompt_tokens_per_second": _rate(prompt_tokens, interval_seconds),
        "generation_tokens_per_second": _rate(generation_tokens, interval_seconds),
        "total_tokens_per_second": _rate(total_tokens, interval_seconds),
        "generation_tokens_per_decode_second": _rate(generation_tokens, decode_seconds),
    }


def _app_tps(
    usage: dict[str, int],
    wall_seconds: float | None,
    *,
    main_usage: dict[str, int] | None = None,
    reviewer_usage: dict[str, int] | None = None,
) -> dict[str, float | None]:
    return {
        "total_tokens_per_second": _rate(usage["total_tokens"], wall_seconds),
        "output_tokens_per_second": _rate(usage["output_tokens"], wall_seconds),
        "main_output_tokens_per_second": _rate((main_usage or {}).get("output_tokens", 0), wall_seconds),
        "reviewer_output_tokens_per_second": _rate((reviewer_usage or {}).get("output_tokens", 0), wall_seconds),
    }


def _rate(value: float, seconds: float | None) -> float | None:
    if not seconds:
        return None
    return round(value / seconds, 3)


def _nested(value: dict[str, Any], *keys: str) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"sum": 0.0, "average": None, "median": None, "min": None, "max": None}
    return {
        "sum": round(sum(values), 3),
        "average": round(sum(values) / len(values), 3),
        "median": round(float(median(values)), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _throughput(
    usage: dict[str, int],
    wall_seconds: float | None,
    *,
    main_usage: dict[str, int] | None = None,
    reviewer_usage: dict[str, int] | None = None,
) -> dict[str, float | None]:
    if not wall_seconds:
        return {
            "total_tokens_per_wall_second": None,
            "output_tokens_per_wall_second": None,
            "requests_per_wall_second": None,
            "output_tokens_per_request": _tokens_per_request(usage),
            "main_output_tokens_per_request": _tokens_per_request(main_usage),
            "reviewer_output_tokens_per_request": _tokens_per_request(reviewer_usage),
            "wall_seconds_per_request": None,
        }
    return {
        "total_tokens_per_wall_second": round(usage["total_tokens"] / wall_seconds, 3),
        "output_tokens_per_wall_second": round(usage["output_tokens"] / wall_seconds, 3),
        "requests_per_wall_second": round(usage["requests"] / wall_seconds, 3),
        "output_tokens_per_request": _tokens_per_request(usage),
        "main_output_tokens_per_request": _tokens_per_request(main_usage),
        "reviewer_output_tokens_per_request": _tokens_per_request(reviewer_usage),
        "wall_seconds_per_request": _seconds_per_request(wall_seconds, usage),
    }


def _tokens_per_request(usage: dict[str, int] | None) -> float | None:
    if not usage or not usage.get("requests"):
        return None
    return round(usage["output_tokens"] / usage["requests"], 3)


def _seconds_per_request(wall_seconds: float, usage: dict[str, int]) -> float | None:
    if not usage.get("requests"):
        return None
    return round(wall_seconds / usage["requests"], 3)


def _numbers(values: Any) -> list[float]:
    return [number for number in (_optional_number(value) for value in values) if number is not None]


def _number(value: Any) -> float:
    number = _optional_number(value)
    return number if number is not None else 0.0


def _optional_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _elapsed_between(started_at: datetime | None, completed_at: datetime | None) -> float | None:
    if started_at is None or completed_at is None:
        return None
    return round((completed_at - started_at).total_seconds(), 3)


def _duration_minutes(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds / 60, 3)


def _duration_hours(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds / 3600, 3)


def _format_float(value: Any) -> str:
    number = _optional_number(value)
    return "" if number is None else f"{number:.3f}"
