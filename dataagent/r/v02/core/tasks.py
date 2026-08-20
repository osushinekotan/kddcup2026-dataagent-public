from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class TaskSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    difficulty: str
    question: str
    task_dir: Path
    context_dir: Path


def discover_tasks(input_dir: Path) -> list[TaskSpec]:
    task_dirs = sorted(
        (path for path in input_dir.iterdir() if path.is_dir() and (path / "task.json").exists()),
        key=lambda path: task_id_sort_key(path.name),
    )
    if (input_dir / "task.json").exists():
        task_dirs = [input_dir]

    tasks: list[TaskSpec] = []
    for task_dir in task_dirs:
        task_json = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        task_id = str(task_json.get("task_id") or task_dir.name)
        tasks.append(
            TaskSpec(
                task_id=task_id,
                difficulty=str(task_json.get("difficulty", "")),
                question=str(task_json.get("question", "")),
                task_dir=task_dir,
                context_dir=task_dir / "context",
            )
        )
    return tasks


def select_tasks(tasks: list[TaskSpec], task_ids: tuple[str, ...]) -> list[TaskSpec]:
    selected = tasks

    if task_ids:
        requested = set(task_ids)
        selected = [task for task in selected if task.task_id in requested]
        found = {task.task_id for task in selected}
        missing = sorted(requested - found)
        if missing:
            raise RuntimeError(f"Task ids not found: {', '.join(missing)}")

    return sorted(selected, key=lambda task: task_id_sort_key(task.task_id))


def load_task_knowledge(context_dir: Path) -> str | None:
    path = context_dir / "knowledge.md"
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def task_id_sort_key(task_id: str) -> tuple[str, int, str]:
    prefix, separator, suffix = task_id.rpartition("_")
    if separator and suffix.isdigit():
        return (prefix, int(suffix), task_id)
    if task_id.isdigit():
        return ("", int(task_id), task_id)
    return (task_id, -1, task_id)
