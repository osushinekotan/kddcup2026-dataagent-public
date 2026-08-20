from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config.constants import MAX_EXECUTION_RECORD_TEXT_CHARS
from ..core.text import truncate_middle

if TYPE_CHECKING:
    from ..agent.deps import AgentDeps

HISTORY_DIRNAME = "execution_history"
INDEX_FILENAME = "index.json"


@dataclass(frozen=True)
class ExecutionHistoryStore:
    history_dir: Path

    @classmethod
    def from_deps(cls, deps: AgentDeps) -> ExecutionHistoryStore:
        return cls(history_dir=deps.resolved_work_dir() / HISTORY_DIRNAME)

    @property
    def index_path(self) -> Path:
        return self.history_dir / INDEX_FILENAME

    def read_index(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            return []
        return [entry for entry in payload if isinstance(entry, dict)]

    def load_record(
        self,
        execution_id: str,
        *,
        keys: list[str] | None = None,
        max_text_chars: int | None = None,
    ) -> dict[str, Any]:
        entry = self._find_index_entry(execution_id)
        record_id = str(entry.get("id") or "")
        path = (self.history_dir / "records" / f"{record_id}.json").resolve()
        base = self.history_dir.resolve()
        if base != path and base not in path.parents:
            raise ValueError(f"Execution record path escapes history directory: {execution_id}")
        if not path.is_file():
            raise FileNotFoundError(f"Execution record not found: {execution_id}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Execution record is invalid: {execution_id}")
        record = _select_record_keys(payload, keys)
        if max_text_chars is not None:
            record = _trim_record_text(record, max_text_chars=max_text_chars)
        return record

    def _find_index_entry(self, execution_id: str) -> dict[str, Any]:
        for entry in self.read_index():
            if entry.get("id") == execution_id:
                return entry
        raise FileNotFoundError(f"Execution id not found: {execution_id}")


def record_code_execution(
    deps: AgentDeps,
    *,
    phase: str,
    title: str,
    intent: str,
    code: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    store = ExecutionHistoryStore.from_deps(deps)
    records_dir = store.history_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    index = store.read_index()
    prefix = "analysis-code" if phase == "analysis" else "final-code"
    sequence = sum(1 for entry in index if str(entry.get("id", "")).startswith(prefix)) + 1
    slug = _slugify(title) or "untitled"
    execution_id = f"{prefix}-{sequence:03d}-{slug}"

    entry = {
        "id": execution_id,
        "title": title.strip(),
        "intent": intent.strip(),
    }
    record = {
        "id": execution_id,
        "title": title.strip(),
        "intent": intent.strip(),
        "code": code,
        "returncode": result.get("returncode"),
        "kind": result.get("kind"),
        "warning_type": result.get("warning_type"),
        "repeated_code_count": result.get("repeated_code_count"),
        "error_type": result.get("error_type"),
        "message": result.get("message"),
        "stdout": truncate_middle(str(result.get("stdout") or ""), limit=MAX_EXECUTION_RECORD_TEXT_CHARS),
        "stderr": truncate_middle(str(result.get("stderr") or ""), limit=MAX_EXECUTION_RECORD_TEXT_CHARS),
        "artifacts": result.get("artifacts") or [],
        "artifacts_omitted": result.get("artifacts_omitted") or 0,
    }

    (records_dir / f"{execution_id}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    index.append(entry)
    store.index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def _select_record_keys(record: dict[str, Any], keys: list[str] | None) -> dict[str, Any]:
    if keys is None:
        return record
    invalid_keys = [key for key in keys if key not in record]
    if invalid_keys:
        raise KeyError(f"Invalid execution record keys: {', '.join(invalid_keys)}")
    return {key: record[key] for key in keys}


def _trim_record_text(record: dict[str, Any], *, max_text_chars: int) -> dict[str, Any]:
    item = dict(record)
    for key in ("code", "stdout", "stderr"):
        value = item.get(key)
        if isinstance(value, str) and len(value) > max_text_chars:
            item[key] = truncate_middle(value, limit=max_text_chars)
    return item


def _slugify(title: str) -> str:
    text = title.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    return text[:80].strip("-")
