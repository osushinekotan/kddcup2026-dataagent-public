from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from ..config import LLMRoleConfig, ModelConfig, RunLimits
    from .tasks import TaskSpec

PACKAGE_DIR = Path(__file__).resolve().parents[1]
EXP_PATH = Path(PACKAGE_DIR.parent.name) / PACKAGE_DIR.name
EXP_NAME = ".".join(EXP_PATH.parts)
JST = timezone(timedelta(hours=9), name="JST")


class RunPaths(BaseModel):
    model_config = ConfigDict(frozen=True)

    dev: bool
    input_dir: Path
    output_dir: Path
    logs_dir: Path
    gold_dir: Path | None


def resolve_paths(
    *,
    dev: bool,
    input_dir: Path | None,
    output_dir: Path | None,
    logs_dir: Path | None,
    gold_dir: Path | None,
) -> RunPaths:
    if not dev:
        return RunPaths(
            dev=False,
            input_dir=input_dir or Path("/input"),
            output_dir=output_dir or Path("/output"),
            logs_dir=logs_dir or Path("/logs"),
            gold_dir=gold_dir,
        )

    # NOTE: dev 実行では /logs に mount した host の data/runs 配下へ従来と同じ構造で保存する。
    resolved_logs_dir = logs_dir or Path("/logs") / EXP_PATH / _run_timestamp()
    return RunPaths(
        dev=True,
        input_dir=input_dir or Path("/input"),
        output_dir=output_dir or resolved_logs_dir / "predictions",
        logs_dir=resolved_logs_dir,
        gold_dir=gold_dir or Path("/gold"),
    )


def _run_timestamp() -> str:
    return datetime.now(JST).strftime("%Y%m%d-%H%M%S")


def update_latest_pointer(logs_dir: Path) -> None:
    """Update `<logs_dir>/../latest` to point to the given logs directory.

    Prefer a symlink; fall back to writing a pointer file if symlinks are unsupported.
    """
    parent = logs_dir.parent
    if not parent.exists():
        return
    link = parent / "latest"
    target = logs_dir.name
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
    except OSError:
        # NOTE: symlink に失敗する環境向けのフォールバック（Windows や一部 FS など）。
        pointer = parent / "latest.txt"
        pointer.write_text(target + "\n", encoding="utf-8")


def task_output_dir(paths: RunPaths, task: TaskSpec) -> Path:
    return paths.output_dir / task.task_id


def task_logs_dir(paths: RunPaths, task: TaskSpec) -> Path:
    if paths.dev:
        return task_output_dir(paths, task)
    return paths.logs_dir / task.task_id


def write_run_config(
    paths: RunPaths,
    model_config: ModelConfig,
    limits: RunLimits,
    schedule: dict[str, Any] | None = None,
) -> None:
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": EXP_NAME,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dev": paths.dev,
        "input_dir": str(paths.input_dir),
        "output_dir": str(paths.output_dir),
        "logs_dir": str(paths.logs_dir),
        "gold_dir": str(paths.gold_dir) if paths.gold_dir else None,
        "model": {
            "main": _masked_role_config(model_config.main),
            "output_field_reviewer": _masked_role_config(model_config.output_field_reviewer),
            "attempt_handoff": _masked_role_config(model_config.attempt_handoff),
            "verify": _masked_role_config(model_config.verify),
            "final_select": _masked_role_config(model_config.final_select),
        },
        "limits": limits.model_dump(),
        "schedule": schedule,
    }
    (paths.logs_dir / "run_config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _masked_role_config(config: LLMRoleConfig) -> dict[str, Any]:
    payload = config.model_dump()
    payload["model"]["api_key"] = "***"
    return payload
