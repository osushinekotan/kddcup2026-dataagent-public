from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..config.constants import (
    MAX_HANDOFF_AGENT_INPUT_CHARS,
    MAX_HANDOFF_CANDIDATE_PREVIEW_ROWS,
    MAX_HANDOFF_CANDIDATES_PER_ATTEMPT,
    MAX_HANDOFF_EXECUTIONS_PER_ATTEMPT,
    MAX_HANDOFF_FINALIZATIONS_PER_ATTEMPT,
    MAX_HANDOFF_PROTOCOL_FAILURES_PER_ATTEMPT,
    MAX_HANDOFF_REVIEW_LOGS_PER_ATTEMPT,
    MAX_HANDOFF_SEMANTIC_COMMITS_PER_ATTEMPT,
    MAX_HANDOFF_TOOL_SEQUENCE_PER_ATTEMPT,
)
from ..core.text import truncate_middle
from ..memory.execution_history import ExecutionHistoryStore


class AttemptOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    reason: str
    retry_scheduled: bool | None = None
    error_type: str | None = None
    error_message: str | None = None


class SemanticCommitSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    task_id: str
    message: str
    ambiguous: str
    pending_tasks: list[str]


class ExecutionSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    intent: str
    message: str | None = None
    returncode: str | None = None
    warning_type: str | None = None
    error_excerpt: str | None = None


class FinalizationSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    intent: str
    final_csv_path: str
    source_files: list[str]
    columns: list[str]
    row_count: int | None = None
    calculation_summary: str
    column_justifications: list[str]
    alternative_decisions: list[str]
    warnings: list[str]


class CandidateFinalSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    columns: list[str]
    row_count: int
    preview_rows: list[list[str]]
    sha256: str


class ReviewSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    reviewer: str
    kind: str
    status: str
    passed: bool
    columns: list[str]
    row_count: int | None = None
    issues: list[str]
    warnings: list[str]
    retry_message: str | None = None
    error_message: str | None = None


class AttemptSourcePack(BaseModel):
    model_config = ConfigDict(frozen=True)

    attempt: int
    outcome: AttemptOutcome
    work_dir: str | None
    semantic_memory_dir: str | None
    workspace_scope: str
    tool_sequence: list[str]
    semantic_commits: list[SemanticCommitSource]
    executions: list[ExecutionSource]
    finalizations: list[FinalizationSource]
    candidate_finals: list[CandidateFinalSource]
    reviews: list[ReviewSource]
    protocol_failures: list[str]


class AttemptHandoffSourcePack(BaseModel):
    model_config = ConfigDict(frozen=True)

    next_attempt: int
    attempts: list[AttemptSourcePack]

    def render_for_agent(self) -> str:
        payload = self.model_dump(mode="json", exclude_none=True)
        return truncate_middle(json.dumps(payload, ensure_ascii=False, indent=2), limit=MAX_HANDOFF_AGENT_INPUT_CHARS)


def build_attempt_handoff_source_pack(output_dir: Path, *, next_attempt: int) -> AttemptHandoffSourcePack:
    if next_attempt <= 1:
        return AttemptHandoffSourcePack(next_attempt=next_attempt, attempts=[])

    attempts: list[AttemptSourcePack] = []
    prior_attempts = list(range(1, next_attempt))
    workspace_snapshot_attempt = prior_attempts[-1]
    for attempt in prior_attempts:
        source = _load_attempt_source(
            output_dir,
            attempt=attempt,
            include_workspace_snapshot=attempt == workspace_snapshot_attempt,
            next_attempt=next_attempt,
        )
        if source is not None:
            attempts.append(source)
    return AttemptHandoffSourcePack(next_attempt=next_attempt, attempts=attempts)


def _load_attempt_source(
    output_dir: Path,
    *,
    attempt: int,
    include_workspace_snapshot: bool,
    next_attempt: int,
) -> AttemptSourcePack | None:
    log_path = output_dir / "logs" / f"attempt_{attempt}" / "execution_log.json"
    if not log_path.is_file():
        return None

    payload = _read_json_object(log_path)
    outcome = _extract_outcome(payload)
    work_dir_text = _optional_string(payload.get("work_dir"))
    work_dir = _resolve_logged_work_dir(output_dir, work_dir_text)
    semantic_dir = _attempt_semantic_memory_dir(work_dir, attempt=attempt)
    actions = _action_list(payload.get("actions"))
    commits = _load_semantic_commits(semantic_dir)
    executions = (
        _load_execution_sources(work_dir, include_error_excerpt=not commits) if include_workspace_snapshot else []
    )
    finalizations = (
        _extract_prior_finalizations(output_dir, work_dir, next_attempt=next_attempt)
        if include_workspace_snapshot
        else []
    )
    candidate_finals = _load_candidate_final_sources(work_dir) if include_workspace_snapshot else []
    reviews = _load_review_sources(work_dir) if include_workspace_snapshot else []
    protocol_failures = _extract_protocol_failures(outcome, actions, semantic_dir)
    tool_sequence = _extract_tool_sequence(actions)

    return AttemptSourcePack(
        attempt=attempt,
        outcome=outcome,
        work_dir=str(work_dir),
        semantic_memory_dir=str(semantic_dir),
        workspace_scope="shared_task_workspace" if include_workspace_snapshot else "attempt_log_only",
        tool_sequence=tool_sequence,
        semantic_commits=commits,
        executions=executions,
        finalizations=finalizations,
        candidate_finals=candidate_finals,
        reviews=reviews,
        protocol_failures=protocol_failures,
    )


def _resolve_logged_work_dir(output_dir: Path, work_dir_text: str | None) -> Path:
    local_work_dir = output_dir / "work"
    if not work_dir_text:
        return local_work_dir
    logged_work_dir = Path(work_dir_text)
    if logged_work_dir.exists():
        return logged_work_dir
    if local_work_dir.exists():
        return local_work_dir
    return logged_work_dir


def _attempt_semantic_memory_dir(work_dir: Path, *, attempt: int) -> Path:
    return work_dir / "attempt_state" / f"attempt_{attempt}" / "semantic_memory"


def _extract_outcome(payload: dict[str, Any]) -> AttemptOutcome:
    outcome = payload.get("attempt_outcome")
    if not isinstance(outcome, dict):
        outcome = {}
    return AttemptOutcome(
        status=str(outcome.get("status") or payload.get("status") or "unknown"),
        reason=str(outcome.get("reason") or "unknown"),
        retry_scheduled=_optional_bool(outcome.get("retry_scheduled")),
        error_type=_optional_string(outcome.get("error_type")),
        error_message=_compact_optional(outcome.get("error_message"), limit=700),
    )


def _load_semantic_commits(semantic_dir: Path) -> list[SemanticCommitSource]:
    path = semantic_dir / "ledger.jsonl"
    if not path.is_file():
        return []

    commits: list[SemanticCommitSource] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        commits.append(
            SemanticCommitSource(
                id=_compact_text(payload.get("id"), limit=120),
                task_id=_compact_text(payload.get("task_id"), limit=80),
                message=_compact_text(payload.get("message"), limit=700),
                ambiguous=_compact_text(payload.get("ambiguous"), limit=500),
                pending_tasks=_pending_task_descriptions(payload.get("tasks")),
            )
        )
        if len(commits) >= MAX_HANDOFF_SEMANTIC_COMMITS_PER_ATTEMPT:
            break
    return commits


def _pending_task_descriptions(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    tasks: list[str] = []
    for item in value[:8]:
        if not isinstance(item, dict):
            continue
        task_id = _compact_text(item.get("id"), limit=80)
        description = _compact_text(item.get("description"), limit=260)
        if task_id and description:
            tasks.append(f"{task_id}: {description}")
        elif description:
            tasks.append(description)
    return tasks


def _load_execution_sources(work_dir: Path, *, include_error_excerpt: bool) -> list[ExecutionSource]:
    store = ExecutionHistoryStore(history_dir=work_dir / "execution_history")
    index = store.read_index()
    summaries: list[ExecutionSource] = []
    for entry in index[:MAX_HANDOFF_EXECUTIONS_PER_ATTEMPT]:
        execution_id = str(entry.get("id") or "")
        if not execution_id:
            continue
        try:
            record = store.load_record(execution_id)
        except Exception:
            continue
        summaries.append(
            ExecutionSource(
                title=_compact_text(record.get("title") or entry.get("title"), limit=240),
                intent=_compact_text(record.get("intent"), limit=500),
                message=_compact_optional(record.get("message"), limit=700),
                returncode=_optional_string(record.get("returncode")),
                warning_type=_optional_string(record.get("warning_type")),
                error_excerpt=_execution_error_excerpt(record) if include_error_excerpt else None,
            )
        )
    if len(index) > MAX_HANDOFF_EXECUTIONS_PER_ATTEMPT:
        summaries.append(
            ExecutionSource(
                title=f"{len(index) - MAX_HANDOFF_EXECUTIONS_PER_ATTEMPT} additional code executions omitted",
                intent="",
            )
        )
    return summaries


def _execution_error_excerpt(record: dict[str, Any]) -> str | None:
    returncode = _optional_string(record.get("returncode"))
    warning_type = _optional_string(record.get("warning_type"))
    if returncode in {None, "0"} and not warning_type:
        return None
    stderr = _compact_text(record.get("stderr"), limit=500)
    stdout = _compact_text(record.get("stdout"), limit=300)
    if stderr and stdout:
        return f"stderr: {stderr} | stdout: {stdout}"
    return stderr or stdout or None


def _extract_finalizations(payload: dict[str, Any], work_dir: Path) -> list[FinalizationSource]:
    actions = _action_list(payload.get("actions"))
    final_check = _read_json_object(work_dir / "final_check.json")
    finalizations: list[FinalizationSource] = []
    for action in actions:
        if action.get("type") != "tool-call" or action.get("tool_name") != "complete_task":
            continue
        args = _action_args_dict(action.get("args"))
        if not args:
            continue
        finalizations.append(
            FinalizationSource(
                title=_compact_text(args.get("title"), limit=240),
                intent=_compact_text(args.get("intent"), limit=600),
                final_csv_path=_compact_text(args.get("final_csv_path"), limit=200),
                source_files=_string_list(args.get("source_files"), limit=20),
                columns=_string_list(final_check.get("columns"), limit=20),
                row_count=_row_count(final_check.get("rows")),
                calculation_summary=_compact_text(args.get("calculation_summary"), limit=700),
                column_justifications=_string_list(args.get("column_justifications"), limit=20),
                alternative_decisions=_string_list(args.get("alternative_decisions"), limit=20),
                warnings=_string_list(final_check.get("warnings"), limit=20),
            )
        )
        if len(finalizations) >= MAX_HANDOFF_FINALIZATIONS_PER_ATTEMPT:
            break
    return finalizations


def _extract_prior_finalizations(output_dir: Path, work_dir: Path, *, next_attempt: int) -> list[FinalizationSource]:
    finalizations: list[FinalizationSource] = []
    for attempt in range(1, next_attempt):
        log_path = output_dir / "logs" / f"attempt_{attempt}" / "execution_log.json"
        payload = _read_json_object(log_path)
        if not payload:
            continue
        for finalization in _extract_finalizations(payload, work_dir):
            finalizations.append(finalization)
            if len(finalizations) >= MAX_HANDOFF_FINALIZATIONS_PER_ATTEMPT:
                return finalizations
    return finalizations


def _load_candidate_final_sources(work_dir: Path) -> list[CandidateFinalSource]:
    candidates: list[CandidateFinalSource] = []
    paths = sorted(
        work_dir.glob("candidate_final_*.csv"),
        key=lambda path: (path.stat().st_mtime if path.exists() else 0, path.name),
        reverse=True,
    )
    for path in paths[:MAX_HANDOFF_CANDIDATES_PER_ATTEMPT]:
        try:
            candidate = _read_candidate_final_source(work_dir, path)
        except Exception:
            continue
        candidates.append(candidate)
    return candidates


def _read_candidate_final_source(work_dir: Path, path: Path) -> CandidateFinalSource:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        columns = next(reader, [])
        rows = [[str(cell) for cell in row] for row in reader]
    try:
        relative_path = str(path.relative_to(work_dir))
    except ValueError:
        relative_path = path.name
    return CandidateFinalSource(
        path=relative_path,
        columns=[str(column) for column in columns],
        row_count=len(rows),
        preview_rows=rows[:MAX_HANDOFF_CANDIDATE_PREVIEW_ROWS],
        sha256=_sha256_file(path),
    )


def _load_review_sources(work_dir: Path) -> list[ReviewSource]:
    review_dir = work_dir / "reviews"
    if not review_dir.is_dir():
        return []

    reviews: list[ReviewSource] = []
    for path in sorted(review_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            review = ReviewSource(
                reviewer=_compact_text(payload.get("reviewer"), limit=120),
                kind=_compact_text(payload.get("kind"), limit=80),
                status=_compact_text(payload.get("status"), limit=120),
                passed=bool(payload.get("passed")),
                columns=_string_list(payload.get("columns"), limit=20),
                row_count=_optional_int(payload.get("row_count")),
                issues=_message_list(payload.get("issues"), limit=8),
                warnings=_message_list(payload.get("warnings"), limit=8),
                retry_message=_compact_optional(payload.get("retry_message"), limit=900),
                error_message=_compact_optional(_nested_message(payload.get("error")), limit=700),
            )
            if _review_is_useful(review):
                reviews.append(review)
            if len(reviews) >= MAX_HANDOFF_REVIEW_LOGS_PER_ATTEMPT:
                return reviews
    return reviews


def _review_is_useful(review: ReviewSource) -> bool:
    return not review.passed or bool(review.issues or review.warnings or review.error_message)


def _extract_protocol_failures(
    outcome: AttemptOutcome,
    actions: list[dict[str, Any]],
    semantic_dir: Path,
) -> list[str]:
    failures: list[str] = []
    error_text = " ".join([outcome.reason, outcome.error_type or "", outcome.error_message or ""])
    lowered = error_text.lower()
    if "tool calls" in lowered or "more than one tool call" in lowered:
        failures.append(
            "The prior attempt emitted more than one tool call in a single response; call exactly one tool and wait."
        )
    if "exceeded maximum retries" in lowered or "model_behavior_or_retry_limit" in lowered:
        failures.append(
            "The prior attempt exhausted model response validation retries; change the response pattern, not only the code."
        )
    if outcome.reason == "attempt_timeout":
        failures.append("The prior attempt timed out; continue from known decisions and avoid broad re-exploration.")
    if outcome.reason == "usage_limit_exceeded":
        failures.append("The prior attempt hit usage limits; keep the next attempt focused on unresolved decisions.")

    for message_index, tool_names in _multi_tool_calls_by_message(actions).items():
        failures.append(
            f"Message {message_index} attempted multiple tool calls in one response: {', '.join(tool_names)}."
        )
        if len(failures) >= MAX_HANDOFF_PROTOCOL_FAILURES_PER_ATTEMPT:
            break
    failures.extend(_invalid_semantic_commit_failures(actions, semantic_dir))
    return _unique_preserve_order(failures)[:MAX_HANDOFF_PROTOCOL_FAILURES_PER_ATTEMPT]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _invalid_semantic_commit_failures(actions: list[dict[str, Any]], semantic_dir: Path) -> list[str]:
    valid_ids, pending_tasks = _semantic_queue_ids_and_pending_tasks(semantic_dir)
    if not valid_ids:
        return []

    invalid_counts: dict[str, int] = {}
    for action in actions:
        if action.get("type") != "tool-call" or action.get("tool_name") != "commit":
            continue
        args = _action_args_dict(action.get("args"))
        task_id = str(args.get("task_id") or "").strip()
        if task_id and task_id not in valid_ids:
            invalid_counts[task_id] = invalid_counts.get(task_id, 0) + 1

    failures: list[str] = []
    pending_text = "; ".join(pending_tasks[:5]) if pending_tasks else "(none)"
    for task_id, count in invalid_counts.items():
        repeated = f" {count} times" if count > 1 else ""
        failures.append(
            f"Commit used unknown semantic task_id `{task_id}`{repeated}. Use only exact ids from the current pending "
            f"semantic task queue. Current pending tasks: {pending_text}. Do not invent ids from run titles, plan "
            "steps, prior attempt task names, or completed tasks."
        )
    return failures


def _semantic_queue_ids_and_pending_tasks(semantic_dir: Path) -> tuple[set[str], list[str]]:
    queue = _read_json_object(semantic_dir / "queue.json")
    pending = queue.get("pending")
    completed = queue.get("completed")
    valid_ids: set[str] = set()
    pending_tasks: list[str] = []
    if isinstance(pending, list):
        for item in pending:
            if not isinstance(item, dict):
                continue
            task_id = str(item.get("id") or "").strip()
            description = _compact_text(item.get("description"), limit=240)
            if task_id:
                valid_ids.add(task_id)
                if description:
                    pending_tasks.append(f"{task_id}: {description}")
    if isinstance(completed, list):
        for item in completed:
            if not isinstance(item, dict):
                continue
            task_id = str(item.get("id") or "").strip()
            if task_id:
                valid_ids.add(task_id)
    return valid_ids, pending_tasks


def _action_args_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            payload = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}
    return {}


def _multi_tool_calls_by_message(actions: list[dict[str, Any]]) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for action in actions:
        if action.get("type") != "tool-call":
            continue
        message_index = action.get("message_index")
        if not isinstance(message_index, int):
            continue
        grouped.setdefault(message_index, []).append(str(action.get("tool_name") or "unknown"))
    return {message_index: names for message_index, names in grouped.items() if len(names) > 1}


def _extract_tool_sequence(actions: list[dict[str, Any]]) -> list[str]:
    sequence: list[str] = []
    for action in actions:
        action_type = str(action.get("type") or "")
        tool_name = str(action.get("tool_name") or "unknown")
        if action_type == "tool-call":
            sequence.append(f"call:{tool_name}")
        elif action_type == "tool-return":
            sequence.append(f"return:{tool_name}")
        if len(sequence) >= MAX_HANDOFF_TOOL_SEQUENCE_PER_ATTEMPT:
            break
    if len(actions) > MAX_HANDOFF_TOOL_SEQUENCE_PER_ATTEMPT:
        sequence.append(f"{len(actions) - MAX_HANDOFF_TOOL_SEQUENCE_PER_ATTEMPT} additional tool actions omitted")
    return sequence


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if isinstance(payload, dict):
        return payload
    return {}


def _action_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _row_count(value: Any) -> int | None:
    return len(value) if isinstance(value, list) else None


def _message_list(value: Any, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    messages: list[str] = []
    for item in value[:limit]:
        if isinstance(item, dict):
            code = _compact_text(item.get("code"), limit=80)
            message = _compact_text(item.get("message"), limit=600)
            if code and message:
                messages.append(f"{code}: {message}")
            elif message:
                messages.append(message)
            elif code:
                messages.append(code)
        else:
            text = _compact_text(item, limit=600)
            if text:
                messages.append(text)
    return messages


def _nested_message(value: Any) -> str | None:
    if isinstance(value, dict):
        error_type = _compact_text(value.get("type"), limit=120)
        message = _compact_text(value.get("message"), limit=700)
        if error_type and message:
            return f"{error_type}: {message}"
        return message or error_type or None
    return None


def _compact_text(value: Any, *, limit: int) -> str:
    if value is None:
        return ""
    return truncate_middle(str(value), limit=limit)


def _compact_optional(value: Any, *, limit: int) -> str | None:
    text = _compact_text(value, limit=limit)
    return text or None


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _string_list(value: Any, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_compact_text(item, limit=500) for item in value[:limit]]


def _unique_preserve_order(items: list[str]) -> list[str]:
    unique: list[str] = []
    for item in items:
        if item and item not in unique:
            unique.append(item)
    return unique
