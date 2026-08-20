from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..agent.deps import AgentDeps

SEMANTIC_MEMORY_DIRNAME = "semantic_memory"
SEMANTIC_LEDGER_FILENAME = "ledger.jsonl"
SEMANTIC_INDEX_FILENAME = "index.json"
SEMANTIC_QUEUE_FILENAME = "queue.json"
INITIAL_TASK_ID = "task-1"
INITIAL_TASK_DESCRIPTION = (
    "Read the question, task knowledge, and context overview. Identify the requested output columns, ambiguous terms, "
    "relevant task-local definitions, source files or tables, and the first concrete analysis tasks. If a video-defined "
    "visual rule, selected state, sample/result distinction, threshold, count grain, or sequence constraint affects the "
    "query, call run_task for one focused movie-agent visual question before committing database predicates. Ask for "
    "visual roles, excluded values, and candidate predicates, not final qualifying rows or the final CSV scope. For "
    "count grain, ask for exact visible wording and evidence type such as active output metric, selected aggregation "
    "control, help text, sample row, or preview row; do not ask the movie agent to decide the final distinct-versus-"
    "record aggregation. If the movie rule remains ambiguous, compare the candidate predicates against source data "
    "before committing one."
)
MAX_SEMANTIC_TASKS_PER_ATTEMPT = 28


class PendingSemanticTask(BaseModel):
    id: str
    description: str
    status: Literal["pending"] = "pending"
    source_commit_id: str | None = None


class CompletedSemanticTask(BaseModel):
    id: str
    description: str
    status: Literal["completed"] = "completed"
    message: str
    ambiguous: str
    completed_by_commit_id: str


class SemanticTaskSummary(BaseModel):
    id: str
    description: str


class CompletedSemanticTaskSummary(SemanticTaskSummary):
    message: str
    ambiguous: str


class SemanticCommitResult(BaseModel):
    completed: CompletedSemanticTaskSummary
    tasks: list[SemanticTaskSummary]
    completed_tasks: list[CompletedSemanticTaskSummary]


class SemanticCommitRecord(BaseModel):
    id: str
    task_id: str = Field(description="The completed system-generated analysis task id.")
    message: str = Field(description="What was understood or organized, including the supporting evidence.")
    ambiguous: str = Field(description="Unclear points, concerns, or alternative interpretations.")
    completed: CompletedSemanticTask
    new_tasks: list[PendingSemanticTask] = Field(description="New analysis tasks created by this commit.")
    tasks: list[PendingSemanticTask] = Field(description="Pending executable analysis tasks after this commit.")
    completed_tasks: list[CompletedSemanticTask] = Field(description="Completed analysis tasks after this commit.")
    amended_task_id: str | None = Field(default=None, description="Completed task id amended by this commit.")


def semantic_memory_dir(deps: AgentDeps) -> Path:
    return deps.resolved_semantic_memory_dir()


def semantic_ledger_path(deps: AgentDeps) -> Path:
    return semantic_memory_dir(deps) / SEMANTIC_LEDGER_FILENAME


def semantic_index_path(deps: AgentDeps) -> Path:
    return semantic_memory_dir(deps) / SEMANTIC_INDEX_FILENAME


def semantic_queue_path(deps: AgentDeps) -> Path:
    return semantic_memory_dir(deps) / SEMANTIC_QUEUE_FILENAME


def record_semantic_commit(
    deps: AgentDeps,
    *,
    task_id: str,
    message: str,
    ambiguous: str,
    new_tasks: list[str],
) -> dict[str, Any]:
    cleaned_new_tasks = _clean_new_tasks(new_tasks)
    id_like_tasks = [description for description in cleaned_new_tasks if _looks_like_task_id(description)]
    if id_like_tasks:
        return {
            "kind": "error",
            "message": "new_tasks must be task descriptions only. Do not provide task ids such as task-2.",
            "invalid_new_tasks": id_like_tasks,
        }

    normalized_task_id = task_id.strip()
    if not normalized_task_id:
        return {
            "kind": "error",
            "message": "task_id is required. Use the exact id of one executable task from the returned tasks list.",
        }

    memory_dir = semantic_memory_dir(deps)
    memory_dir.mkdir(parents=True, exist_ok=True)

    queue = read_semantic_queue(deps)
    pending_task = _find_pending_task(queue, task_id=normalized_task_id)
    if pending_task is None:
        completed_task = _find_completed_task(queue, task_id=normalized_task_id)
        if completed_task is None:
            return {
                "kind": "error",
                "message": _invalid_task_id_message(queue, invalid_task_id=normalized_task_id),
                "invalid_task_id": normalized_task_id,
                "tasks": [task.model_dump() for task in _pending_task_summaries(queue["pending"])],
                "completed_tasks": [task.model_dump() for task in _completed_task_summaries(queue["completed"][-5:])],
            }
        return _record_semantic_amendment(
            deps,
            queue=queue,
            task_id=normalized_task_id,
            message=message.strip(),
            ambiguous=ambiguous.strip(),
            new_tasks=cleaned_new_tasks,
        )

    index = read_semantic_index(deps)
    sequence = len(index) + 1
    commit_id = f"semantic-{sequence:03d}-{_slugify(message)}"
    completed = _complete_pending_task(
        queue,
        task_id=normalized_task_id,
        message=message.strip(),
        ambiguous=ambiguous.strip(),
        commit_id=commit_id,
    )
    created_tasks = _append_new_tasks(queue, descriptions=cleaned_new_tasks, source_commit_id=commit_id)
    record = SemanticCommitRecord(
        id=commit_id,
        task_id=normalized_task_id,
        message=message.strip(),
        ambiguous=ambiguous.strip(),
        completed=CompletedSemanticTask.model_validate(completed),
        new_tasks=[PendingSemanticTask.model_validate(task) for task in created_tasks],
        tasks=[PendingSemanticTask.model_validate(task) for task in queue["pending"]],
        completed_tasks=[CompletedSemanticTask.model_validate(task) for task in queue["completed"]],
    )

    ledger_path = semantic_ledger_path(deps)
    with ledger_path.open("a", encoding="utf-8") as file:
        file.write(record.model_dump_json() + "\n")

    index_entry = record.model_dump()
    index.append(index_entry)
    semantic_index_path(deps).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    write_semantic_queue(deps, queue)
    return SemanticCommitResult(
        completed=_completed_task_summary(completed),
        tasks=_pending_task_summaries(queue["pending"]),
        completed_tasks=_completed_task_summaries(queue["completed"]),
    ).model_dump()


def _record_semantic_amendment(
    deps: AgentDeps,
    *,
    queue: dict[str, list[dict[str, Any]]],
    task_id: str,
    message: str,
    ambiguous: str,
    new_tasks: list[str],
) -> dict[str, Any]:
    index = read_semantic_index(deps)
    consecutive_prior_amendments = _count_consecutive_amendments(index, task_id=task_id)
    if consecutive_prior_amendments >= 2:
        return {
            "kind": "error",
            "message": _repeated_amendment_message(queue, task_id=task_id),
            "blocked_task_id": task_id,
            "tasks": [task.model_dump() for task in _pending_task_summaries(queue["pending"])],
            "completed_tasks": [task.model_dump() for task in _completed_task_summaries(queue["completed"][-5:])],
        }

    sequence = len(index) + 1
    commit_id = f"semantic-{sequence:03d}-{_slugify(message)}"
    amended = _amend_completed_task(
        queue,
        task_id=task_id,
        message=message,
        ambiguous=ambiguous,
        commit_id=commit_id,
    )
    created_tasks = _append_new_tasks(queue, descriptions=new_tasks, source_commit_id=commit_id)
    record = SemanticCommitRecord(
        id=commit_id,
        task_id=task_id,
        message=message,
        ambiguous=ambiguous,
        completed=CompletedSemanticTask.model_validate(amended),
        new_tasks=[PendingSemanticTask.model_validate(task) for task in created_tasks],
        tasks=[PendingSemanticTask.model_validate(task) for task in queue["pending"]],
        completed_tasks=[CompletedSemanticTask.model_validate(task) for task in queue["completed"]],
        amended_task_id=task_id,
    )

    ledger_path = semantic_ledger_path(deps)
    with ledger_path.open("a", encoding="utf-8") as file:
        file.write(record.model_dump_json() + "\n")

    index_entry = record.model_dump()
    index.append(index_entry)
    semantic_index_path(deps).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    write_semantic_queue(deps, queue)
    result = SemanticCommitResult(
        completed=_completed_task_summary(amended),
        tasks=_pending_task_summaries(queue["pending"]),
        completed_tasks=_completed_task_summaries(queue["completed"]),
    ).model_dump()
    result["amended_task_id"] = task_id
    if consecutive_prior_amendments >= 1:
        result["amendment_warning"] = _amendment_warning_message(task_id)
    return result


def read_semantic_index(deps: AgentDeps) -> list[dict[str, Any]]:
    path = semantic_index_path(deps)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return []
    return [entry for entry in payload if isinstance(entry, dict)]


def read_semantic_ledger(deps: AgentDeps) -> list[dict[str, Any]]:
    path = semantic_ledger_path(deps)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            records.append(payload)
    return records


def read_semantic_queue(deps: AgentDeps) -> dict[str, list[dict[str, Any]]]:
    path = semantic_queue_path(deps)
    if not path.exists():
        return {"pending": [_initial_task()], "completed": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {"pending": [_initial_task()], "completed": []}
    pending = payload.get("pending")
    completed = payload.get("completed")
    queue = {
        "pending": [entry for entry in pending if isinstance(entry, dict)] if isinstance(pending, list) else [],
        "completed": [entry for entry in completed if isinstance(entry, dict)] if isinstance(completed, list) else [],
    }
    _ensure_initial_task(queue)
    return queue


def write_semantic_queue(deps: AgentDeps, queue: dict[str, list[dict[str, Any]]]) -> None:
    semantic_queue_path(deps).write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")


def _initial_task() -> dict[str, Any]:
    return {
        "id": INITIAL_TASK_ID,
        "description": INITIAL_TASK_DESCRIPTION,
        "status": "pending",
        "source_commit_id": None,
    }


def _ensure_initial_task(queue: dict[str, list[dict[str, Any]]]) -> None:
    has_initial = any(item.get("id") == INITIAL_TASK_ID for bucket in queue.values() for item in bucket)
    if not has_initial and not queue["pending"] and not queue["completed"]:
        queue["pending"].append(_initial_task())


def _clean_new_tasks(new_tasks: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in new_tasks:
        description = " ".join(str(item).split())
        if not description:
            continue
        key = description.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(description)
    return cleaned


def _looks_like_task_id(description: str) -> bool:
    return bool(
        re.fullmatch(r"(?i)(task|work|semantic)-\d+(?:-[a-z0-9-]+)?", description.strip())
        or re.match(r"(?i)^(task|work|semantic)-\d+\b", description.strip())
    )


def _find_pending_task(queue: dict[str, list[dict[str, Any]]], *, task_id: str) -> dict[str, Any] | None:
    return next((item for item in queue["pending"] if item.get("id") == task_id), None)


def _find_completed_task(queue: dict[str, list[dict[str, Any]]], *, task_id: str) -> dict[str, Any] | None:
    return next((item for item in queue["completed"] if item.get("id") == task_id), None)


def _invalid_task_id_message(queue: dict[str, list[dict[str, Any]]], *, invalid_task_id: str) -> str:
    pending = _pending_task_summaries(queue["pending"])
    completed = _completed_task_summaries(queue["completed"][-5:])

    lines = [
        f"Invalid commit task_id `{invalid_task_id}`. Use only the exact id of a currently pending semantic task.",
        "",
        "Do not invent ids from run titles, plan step numbers, prior attempt task names, or earlier completed tasks.",
        "If you need to correct a completed task, use that exact completed task id with a concise amendment.",
        "If the evidence resolves a pending task, choose the closest valid pending id below and commit that task once.",
        "If no pending task matches, the semantic decision is already complete enough; your next action must be "
        "complete_task when the final table is known, or a compact run_python/read_task check for one unresolved "
        "source issue. Do not spend another turn on commit.",
        "",
        "Current pending semantic tasks:",
    ]
    if pending:
        lines.extend(f"- `{task.id}`: {task.description}" for task in pending)
    else:
        lines.append("- (none)")

    if completed:
        lines.extend(["", "Recently completed semantic tasks are not valid commit targets:"])
        lines.extend(f"- `{task.id}`: {task.description}" for task in completed)

    return "\n".join(lines)


def _count_consecutive_amendments(index: list[dict[str, Any]], *, task_id: str) -> int:
    count = 0
    for entry in reversed(index):
        if entry.get("amended_task_id") != task_id:
            break
        count += 1
    return count


def _amendment_warning_message(task_id: str) -> str:
    return (
        f"This is the second consecutive amendment to completed semantic task `{task_id}`. Treat the amended decision "
        "as recorded. Your next action should be a concrete evidence tool call such as run_python, read_task, or "
        "profile_document_source, or complete_task if the final table is known. Do not make another commit to the same "
        "completed task unless new evidence changes the decision after another tool action."
    )


def _repeated_amendment_message(queue: dict[str, list[dict[str, Any]]], *, task_id: str) -> str:
    pending = _pending_task_summaries(queue["pending"])
    lines = [
        f"Repeated completed-task amendment loop detected for `{task_id}`.",
        "",
        "This would be the third consecutive amendment to the same completed semantic task. The semantic decision is "
        "already recorded enough for now.",
        "Do not spend another turn on commit. Use run_python/read_task/profile_document_source for one unresolved "
        "source issue, or call complete_task if the final table is known.",
        "",
        "Current pending semantic tasks:",
    ]
    if pending:
        lines.extend(f"- `{task.id}`: {task.description}" for task in pending)
    else:
        lines.append("- (none)")
    return "\n".join(lines)


def _complete_pending_task(
    queue: dict[str, list[dict[str, Any]]],
    *,
    task_id: str,
    message: str,
    ambiguous: str,
    commit_id: str,
) -> dict[str, Any]:
    for index, item in enumerate(queue["pending"]):
        if item.get("id") != task_id:
            continue
        completed = {
            **item,
            "status": "completed",
            "message": message,
            "ambiguous": ambiguous,
            "completed_by_commit_id": commit_id,
        }
        del queue["pending"][index]
        queue["completed"].append(completed)
        return completed
    raise ValueError(f"Pending semantic task disappeared before completion: {task_id}")


def _amend_completed_task(
    queue: dict[str, list[dict[str, Any]]],
    *,
    task_id: str,
    message: str,
    ambiguous: str,
    commit_id: str,
) -> dict[str, Any]:
    for item in queue["completed"]:
        if item.get("id") != task_id:
            continue
        item["message"] = _append_amendment(str(item.get("message") or ""), commit_id=commit_id, text=message)
        if ambiguous:
            item["ambiguous"] = _append_amendment(str(item.get("ambiguous") or ""), commit_id=commit_id, text=ambiguous)
        amended_by = item.get("amended_by_commit_ids")
        if not isinstance(amended_by, list):
            amended_by = []
        amended_by.append(commit_id)
        item["amended_by_commit_ids"] = amended_by
        return item
    raise ValueError(f"Completed semantic task disappeared before amendment: {task_id}")


def _append_amendment(existing: str, *, commit_id: str, text: str) -> str:
    text = text.strip()
    if not text:
        return existing
    addition = f"Amendment {commit_id}: {text}"
    return f"{existing}\n\n{addition}" if existing else addition


def _append_new_tasks(
    queue: dict[str, list[dict[str, Any]]],
    *,
    descriptions: list[str],
    source_commit_id: str,
) -> list[dict[str, Any]]:
    existing_descriptions = {
        str(item.get("description", "")).casefold()
        for bucket in (queue["pending"], queue["completed"])
        for item in bucket
    }
    created: list[dict[str, Any]] = []
    sequence = _next_task_sequence(queue)
    for description in descriptions:
        if sequence > MAX_SEMANTIC_TASKS_PER_ATTEMPT:
            break
        if description.casefold() in existing_descriptions:
            continue
        task = {
            "id": f"task-{sequence}",
            "description": description,
            "status": "pending",
            "source_commit_id": source_commit_id,
        }
        queue["pending"].append(task)
        created.append(task)
        existing_descriptions.add(description.casefold())
        sequence += 1
    return created


def _pending_task_summary(item: dict[str, Any]) -> SemanticTaskSummary:
    return SemanticTaskSummary(id=str(item.get("id") or ""), description=str(item.get("description") or ""))


def _pending_task_summaries(items: list[dict[str, Any]]) -> list[SemanticTaskSummary]:
    return [_pending_task_summary(item) for item in items if item.get("id") and item.get("description")]


def _completed_task_summary(item: dict[str, Any]) -> CompletedSemanticTaskSummary:
    return CompletedSemanticTaskSummary(
        id=str(item.get("id") or ""),
        description=str(item.get("description") or ""),
        message=str(item.get("message") or ""),
        ambiguous=str(item.get("ambiguous") or ""),
    )


def _completed_task_summaries(items: list[dict[str, Any]]) -> list[CompletedSemanticTaskSummary]:
    return [_completed_task_summary(item) for item in items if item.get("id") and item.get("description")]


def _next_task_sequence(queue: dict[str, list[dict[str, Any]]]) -> int:
    max_sequence = 0
    for bucket in (queue["pending"], queue["completed"]):
        for item in bucket:
            item_id = str(item.get("id", ""))
            match = re.fullmatch(r"task-(\d+)", item_id)
            if match:
                max_sequence = max(max_sequence, int(match.group(1)))
    return max_sequence + 1


def _slugify(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:80].strip("-") or "commit"
