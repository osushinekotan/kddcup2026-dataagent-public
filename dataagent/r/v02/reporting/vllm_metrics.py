from __future__ import annotations

import asyncio
import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import ModelConfig

PROMETHEUS_SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?Inf|NaN)"
)
PROMETHEUS_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(frozen=True)
class MetricSample:
    name: str
    labels: dict[str, str]
    value: float


@dataclass(frozen=True)
class MetricsSnapshot:
    status: str
    metrics_url: str
    captured_at: datetime
    perf_started_at: float
    samples: list[MetricSample]
    raw_text: str
    error: str | None = None


class VLLMMetricsRecorder:
    def __init__(self, *, metrics_url: str, api_key: str, timeout_seconds: float = 5.0) -> None:
        self.metrics_url = metrics_url
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_env(
        cls,
        model_config: ModelConfig,
        *,
        enabled: bool,
        env: dict[str, str] | None = None,
    ) -> VLLMMetricsRecorder | None:
        if not enabled or model_config.main.model.provider != "vllm":
            return None

        values = os.environ if env is None else env
        metrics_url = values.get("MODEL_METRICS_URL", "").strip()
        if not metrics_url:
            model_api_url = values.get("MODEL_API_URL", "").strip() or model_config.main.model.base_url
            metrics_url = derive_metrics_url(model_api_url)
        if not metrics_url:
            return None
        return cls(metrics_url=metrics_url, api_key=values.get("MODEL_API_KEY", model_config.main.model.api_key))

    async def capture_before(self, output_dir: Path, *, filename: str = "before.prom") -> MetricsSnapshot:
        snapshot = await self.capture()
        write_snapshot(output_dir / filename, snapshot)
        return snapshot

    async def capture_delta(
        self,
        output_dir: Path,
        *,
        before: MetricsSnapshot | None,
        attribution: str,
        after_filename: str = "after.prom",
        delta_filename: str = "delta.json",
    ) -> dict[str, object]:
        after = await self.capture()
        after_path = output_dir / after_filename
        write_snapshot(after_path, after)

        payload = summarize_snapshot_delta(before, after, attribution=attribution)
        payload["raw_paths"] = {
            "after": str(after_path),
        }
        before_path = output_dir / ("run_before.prom" if after_filename.startswith("run_") else "before.prom")
        if before_path.exists():
            payload["raw_paths"]["before"] = str(before_path)  # type: ignore[index]

        delta_path = output_dir / delta_filename
        delta_path.parent.mkdir(parents=True, exist_ok=True)
        delta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    async def capture(self) -> MetricsSnapshot:
        captured_at = datetime.now(UTC)
        started_at = perf_counter()
        try:
            raw_text = await asyncio.to_thread(
                _fetch_metrics_text,
                self.metrics_url,
                self.api_key,
                self.timeout_seconds,
            )
        except Exception as error:
            return MetricsSnapshot(
                status="unavailable",
                metrics_url=self.metrics_url,
                captured_at=captured_at,
                perf_started_at=started_at,
                samples=[],
                raw_text="",
                error=f"{type(error).__name__}: {error}",
            )

        return MetricsSnapshot(
            status="available",
            metrics_url=self.metrics_url,
            captured_at=captured_at,
            perf_started_at=started_at,
            samples=parse_prometheus_text(raw_text),
            raw_text=raw_text,
        )


def derive_metrics_url(model_api_url: str) -> str:
    base = model_api_url.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return f"{base}/metrics" if base else ""


def write_snapshot(path: Path, snapshot: MetricsSnapshot) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if snapshot.status == "available":
        path.write_text(snapshot.raw_text, encoding="utf-8")
        return
    path.write_text(f"# unavailable: {snapshot.error or 'unknown error'}\n", encoding="utf-8")


def parse_prometheus_text(text: str) -> list[MetricSample]:
    samples: list[MetricSample] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = PROMETHEUS_SAMPLE_RE.match(line)
        if match is None:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = _parse_float(raw_value)
        except ValueError:
            continue
        samples.append(MetricSample(name=name, labels=_parse_labels(raw_labels or ""), value=value))
    return samples


def summarize_snapshot_delta(
    before: MetricsSnapshot | None,
    after: MetricsSnapshot,
    *,
    attribution: str,
) -> dict[str, object]:
    if before is None:
        return _unavailable_delta(after, attribution=attribution, error="before snapshot is missing")
    if before.status != "available":
        return _unavailable_delta(after, attribution=attribution, error=before.error or "before snapshot unavailable")
    if after.status != "available":
        return _unavailable_delta(after, attribution=attribution, error=after.error or "after snapshot unavailable")

    interval_seconds = max(after.perf_started_at - before.perf_started_at, 0.0)
    return summarize_vllm_delta(
        before.samples,
        after.samples,
        interval_seconds=interval_seconds,
        attribution=attribution,
        metrics_url=after.metrics_url,
        captured_at={
            "before": before.captured_at.isoformat(),
            "after": after.captured_at.isoformat(),
        },
    )


def summarize_vllm_delta(
    before_samples: list[MetricSample],
    after_samples: list[MetricSample],
    *,
    interval_seconds: float,
    attribution: str,
    metrics_url: str = "",
    captured_at: dict[str, str] | None = None,
) -> dict[str, object]:
    prompt_tokens = _counter_delta(before_samples, after_samples, "vllm:prompt_tokens_total")
    generation_tokens = _counter_delta(before_samples, after_samples, "vllm:generation_tokens_total")
    cached_prompt_tokens = _counter_delta(before_samples, after_samples, "vllm:prompt_tokens_cached_total")
    requests_by_reason = _counter_delta_by_label(
        before_samples,
        after_samples,
        "vllm:request_success_total",
        "finished_reason",
    )
    request_count = sum(requests_by_reason.values())
    decode_latency = _histogram_delta(before_samples, after_samples, "vllm:request_decode_time_seconds")

    tokens = {
        "prompt": _round_metric(prompt_tokens),
        "generation": _round_metric(generation_tokens),
        "total": _round_metric(prompt_tokens + generation_tokens),
        "cached_prompt": _round_metric(cached_prompt_tokens),
    }
    tps = _tps_summary(
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
        interval_seconds=interval_seconds,
        decode_seconds=decode_latency["sum"],
    )

    return {
        "status": "available",
        "metrics_url": metrics_url,
        "captured_at": captured_at or {},
        "interval_seconds": _round_metric(interval_seconds),
        "attribution": attribution,
        "tokens": tokens,
        "requests": {
            "success": _round_metric(request_count),
            "by_finish_reason": {key: _round_metric(value) for key, value in sorted(requests_by_reason.items())},
        },
        "latency_seconds": {
            "time_to_first_token": _histogram_delta(
                before_samples,
                after_samples,
                "vllm:time_to_first_token_seconds",
            ),
            "e2e": _histogram_delta(before_samples, after_samples, "vllm:e2e_request_latency_seconds"),
            "queue": _histogram_delta(before_samples, after_samples, "vllm:request_queue_time_seconds"),
            "inference": _histogram_delta(before_samples, after_samples, "vllm:request_inference_time_seconds"),
            "prefill": _histogram_delta(before_samples, after_samples, "vllm:request_prefill_time_seconds"),
            "decode": decode_latency,
        },
        "tps": tps,
        "gauges_after": {
            "num_requests_running": _round_metric(_sum_metric(after_samples, "vllm:num_requests_running")),
            "num_requests_waiting": _round_metric(_sum_metric(after_samples, "vllm:num_requests_waiting")),
            "kv_cache_usage_perc": _round_metric(_sum_metric(after_samples, "vllm:kv_cache_usage_perc")),
        },
        "cache": {
            "prefix_cache_queries": _round_metric(
                _counter_delta(before_samples, after_samples, "vllm:prefix_cache_queries_total")
            ),
            "prefix_cache_hits": _round_metric(
                _counter_delta(before_samples, after_samples, "vllm:prefix_cache_hits_total")
            ),
        },
    }


def _fetch_metrics_text(metrics_url: str, api_key: str, timeout_seconds: float) -> str:
    headers = {
        "Accept": "text/plain",
        "User-Agent": "curl/8.7.1",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(metrics_url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {error.code}: {body}") from error


def _parse_float(value: str) -> float:
    if value == "+Inf" or value == "Inf":
        return math.inf
    if value == "-Inf":
        return -math.inf
    return float(value)


def _parse_labels(raw_labels: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    for match in PROMETHEUS_LABEL_RE.finditer(raw_labels):
        labels[match.group(1)] = bytes(match.group(2), "utf-8").decode("unicode_escape")
    return labels


def _counter_delta(before_samples: list[MetricSample], after_samples: list[MetricSample], name: str) -> float:
    before_value = _sum_metric(before_samples, name)
    after_value = _sum_metric(after_samples, name)
    return max(after_value - before_value, 0.0)


def _counter_delta_by_label(
    before_samples: list[MetricSample],
    after_samples: list[MetricSample],
    name: str,
    label: str,
) -> dict[str, float]:
    before = _sum_metric_by_label(before_samples, name, label)
    after = _sum_metric_by_label(after_samples, name, label)
    keys = set(before) | set(after)
    return {key: max(after.get(key, 0.0) - before.get(key, 0.0), 0.0) for key in keys}


def _histogram_delta(
    before_samples: list[MetricSample], after_samples: list[MetricSample], stem: str
) -> dict[str, float | None]:
    count = _counter_delta(before_samples, after_samples, f"{stem}_count")
    total = _counter_delta(before_samples, after_samples, f"{stem}_sum")
    return {
        "count": _round_metric(count),
        "sum": _round_metric(total),
        "average": _round_metric(total / count) if count else None,
    }


def _sum_metric(samples: list[MetricSample], name: str) -> float:
    return sum(sample.value for sample in samples if sample.name == name and math.isfinite(sample.value))


def _sum_metric_by_label(samples: list[MetricSample], name: str, label: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for sample in samples:
        if sample.name != name or not math.isfinite(sample.value):
            continue
        label_value = sample.labels.get(label, "")
        totals[label_value] = totals.get(label_value, 0.0) + sample.value
    return totals


def _tps_summary(
    *,
    prompt_tokens: float,
    generation_tokens: float,
    interval_seconds: float,
    decode_seconds: float | None,
) -> dict[str, float | None]:
    total_tokens = prompt_tokens + generation_tokens
    return {
        "prompt_tokens_per_second": _rate(prompt_tokens, interval_seconds),
        "generation_tokens_per_second": _rate(generation_tokens, interval_seconds),
        "total_tokens_per_second": _rate(total_tokens, interval_seconds),
        "generation_tokens_per_decode_second": _rate(generation_tokens, decode_seconds),
    }


def _rate(value: float, seconds: float | None) -> float | None:
    if not seconds:
        return None
    return _round_metric(value / seconds)


def _round_metric(value: float) -> float:
    return round(value, 6)


def _unavailable_delta(after: MetricsSnapshot, *, attribution: str, error: str) -> dict[str, object]:
    return {
        "status": "unavailable",
        "metrics_url": after.metrics_url,
        "captured_at": {"after": after.captured_at.isoformat()},
        "attribution": attribution,
        "error": error,
        "tps": {
            "prompt_tokens_per_second": None,
            "generation_tokens_per_second": None,
            "total_tokens_per_second": None,
            "generation_tokens_per_decode_second": None,
        },
    }
