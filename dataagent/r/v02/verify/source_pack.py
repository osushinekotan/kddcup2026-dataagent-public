from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..config.constants import (
    VERIFY_COLUMN_SAMPLE_VALUES,
    VERIFY_EVIDENCE_NOTES_CHAR_LIMIT,
    VERIFY_FINALIZATION_CODE_TEXT_CHARS,
    VERIFY_INLINE_TABLE_MAX_ROWS,
    VERIFY_MAX_SEMANTIC_COMMITS,
    VERIFY_SOURCE_PACK_CHAR_LIMIT,
)
from ..core.tables import TableOutput, normalize_cell
from ..core.text import truncate_middle
from ..memory.execution_history import ExecutionHistoryStore


class ColumnProfile(BaseModel):
    name: str
    row_count: int
    nonblank_count: int
    distinct_count: int
    samples: list[str]


class VerifySourcePack(BaseModel):
    """orchestrator が一週目の成果物から組み立てる検証 agent の入力。"""

    model_config = ConfigDict(frozen=True)

    question: str
    output_goal: str | None
    knowledge: str | None
    evidence_notes: str = ""
    pass_index: int
    salvaged: bool
    salvaged_error: str | None
    columns: list[str]
    row_count: int
    column_profiles: list[ColumnProfile]
    finalization: dict[str, Any] = Field(default_factory=dict)
    finalization_code: dict[str, Any] | None = None
    semantic_commits: list[str] = Field(default_factory=list)
    rendered_table: str

    def render_for_agent(self) -> str:
        lines: list[str] = ["[question]", self.question.strip() or "(empty question)", ""]
        if self.output_goal:
            lines.extend(["[expected_output_goal]", self.output_goal.strip(), ""])
        if self.knowledge:
            lines.extend(["[task_knowledge]", self.knowledge.strip(), ""])
        if self.evidence_notes:
            lines.extend(["[task_evidence_notes]", self.evidence_notes.strip(), ""])
        lines.extend(["[prediction]", self._render_prediction(), "", self.rendered_table, ""])
        if self.finalization_code is not None:
            lines.extend(["[finalization_code]", self._render_finalization_code(), ""])
        if self.semantic_commits:
            lines.append("[semantic_commits]")
            lines.extend(f"- {commit}" for commit in self.semantic_commits)
        return truncate_middle("\n".join(lines).strip(), limit=VERIFY_SOURCE_PACK_CHAR_LIMIT)

    def _render_prediction(self) -> str:
        lines = [
            f"- pass_index: {self.pass_index}",
            f"- salvaged: {self.salvaged}",
            f"- columns: {self.columns}",
            f"- row_count: {self.row_count}",
        ]
        if self.salvaged_error:
            lines.append(f"- salvaged_error: {self.salvaged_error}")
        if not self.finalization:
            lines.append("- finalization_metadata: (salvaged; no finalization metadata)")
        for key in ("final_title", "final_intent", "calculation_summary", "reasoning_summary"):
            value = self.finalization.get(key)
            if value:
                lines.append(f"- {key}: {value}")
        for key in ("column_justifications", "alternative_decisions", "warnings", "source_files"):
            values = self.finalization.get(key)
            if values:
                lines.append(f"- {key}:")
                lines.extend(f"  - {item}" for item in values)
        lines.append("- column_profiles:")
        for profile in self.column_profiles:
            lines.append(
                f"  - `{profile.name}`: rows={profile.row_count}, nonblank={profile.nonblank_count}, "
                f"distinct={profile.distinct_count}, samples={profile.samples}"
            )
        return "\n".join(lines)

    def _render_finalization_code(self) -> str:
        code = self.finalization_code or {}
        lines = [f"- execution_id: {code.get('id')}", f"- returncode: {code.get('returncode')}"]
        code_text = str(code.get("code") or "").strip()
        if code_text:
            lines.extend(["```python", code_text, "```"])
        stdout = str(code.get("stdout") or "").strip()
        if stdout:
            lines.extend(["stdout:", "```text", stdout, "```"])
        return "\n".join(lines)


def build_verify_source_pack(
    *,
    question: str,
    output_goal: str | None,
    knowledge: str | None,
    context_dir: Path,
    pass_index: int,
    table: TableOutput,
    work_dir: Path,
    salvaged_error: str | None,
) -> VerifySourcePack:
    final_check = load_final_check_payload(work_dir)
    finalization: dict[str, Any] = {}
    if final_check is not None:
        for key in (
            "final_title",
            "final_intent",
            "calculation_summary",
            "column_justifications",
            "alternative_decisions",
            "reasoning_summary",
            "warnings",
            "source_files",
        ):
            value = final_check.get(key)
            if value:
                finalization[key] = value
    return VerifySourcePack(
        question=question,
        output_goal=output_goal,
        knowledge=knowledge,
        evidence_notes=load_task_evidence_notes(context_dir),
        pass_index=pass_index,
        salvaged=final_check is None or salvaged_error is not None,
        salvaged_error=salvaged_error,
        columns=list(table.columns),
        row_count=len(table.rows),
        column_profiles=_column_profiles(table),
        finalization=finalization,
        finalization_code=load_finalization_code(work_dir),
        semantic_commits=load_pass_semantic_commits(work_dir),
        rendered_table=_render_table(table),
    )


def load_task_evidence_notes(context_dir: Path) -> str:
    """動画/文書から生成済みの証拠ノートを集める。

    方案画面の規則・境界サンプル・表示統計など、解釈フォーク (グレイン・単位・母集団) を決める
    証拠はここに載っていることが多い。source pack に同梱することで、judge が tool budget を
    証拠探しに使わずに済み、ツールなしの rescue でも解釈の妥当性を判定できる。
    """
    generated_dir = context_dir / "doc" / "_generated_video"
    if not generated_dir.is_dir():
        return ""
    chunks: list[str] = []
    for path in sorted(generated_dir.glob("*.md"), key=_evidence_note_sort_key):
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        chunks.extend([f"### `{path.name}`", text, ""])
    if not chunks:
        return ""
    return truncate_middle("\n".join(chunks).strip(), limit=VERIFY_EVIDENCE_NOTES_CHAR_LIMIT)


def _evidence_note_sort_key(path: Path) -> tuple[str, int, str]:
    # NOTE: 要約ノート (briefing) を frame 詳細より先に置き、truncate されても方案規則が残るようにする
    name = path.name
    base = name.removesuffix(".frames.md").removesuffix(".md")
    is_frame_detail = 1 if name.endswith(".frames.md") else 0
    return (base, is_frame_detail, name)


def load_final_check_payload(work_dir: Path) -> dict[str, Any] | None:
    path = work_dir / "final_check.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def load_finalization_code(work_dir: Path) -> dict[str, Any] | None:
    """complete_task が実行した最終化コードの最新レコードを execution history から取り出す。"""
    store = ExecutionHistoryStore(history_dir=work_dir / "execution_history")
    try:
        index = store.read_index()
    except (OSError, ValueError):
        return None
    for entry in reversed(index):
        execution_id = str(entry.get("id") or "")
        if not execution_id.startswith("final-code"):
            continue
        try:
            return store.load_record(
                execution_id,
                keys=["id", "code", "returncode", "stdout"],
                max_text_chars=VERIFY_FINALIZATION_CODE_TEXT_CHARS,
            )
        except Exception:
            return None
    return None


def load_pass_semantic_commits(work_dir: Path) -> list[str]:
    """pass 中の意思決定履歴 (semantic commit) を新しい attempt から順に集める。

    commit は根拠付きの決定トレイルなので、検証 agent が calculation_summary の自己申告だけに
    頼らず疑義を判定するための材料になる。
    """
    attempt_state_dir = work_dir / "attempt_state"
    if not attempt_state_dir.is_dir():
        return []
    attempt_numbers: list[int] = []
    for path in attempt_state_dir.glob("attempt_*"):
        suffix = path.name.removeprefix("attempt_")
        if suffix.isdigit():
            attempt_numbers.append(int(suffix))

    commits: list[str] = []
    for attempt in sorted(attempt_numbers, reverse=True):
        ledger = attempt_state_dir / f"attempt_{attempt}" / "semantic_memory" / "ledger.jsonl"
        if not ledger.is_file():
            continue
        try:
            lines = ledger.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            message = str(payload.get("message") or "").strip()
            if not message:
                continue
            ambiguous = str(payload.get("ambiguous") or "").strip()
            entry = f"[attempt {attempt}] {message}"
            if ambiguous:
                entry += f" (ambiguous: {ambiguous})"
            commits.append(entry)
            if len(commits) >= VERIFY_MAX_SEMANTIC_COMMITS:
                return commits
    return commits


def _column_profiles(table: TableOutput) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    for index, name in enumerate(table.columns):
        cells = [row[index] if index < len(row) else "" for row in table.rows]
        nonblank = [cell for cell in cells if str(cell).strip()]
        head = cells[: VERIFY_COLUMN_SAMPLE_VALUES // 2]
        tail = cells[-(VERIFY_COLUMN_SAMPLE_VALUES - len(head)) :] if len(cells) > len(head) else []
        profiles.append(
            ColumnProfile(
                name=name,
                row_count=len(cells),
                nonblank_count=len(nonblank),
                distinct_count=len({normalize_cell(cell) for cell in cells}),
                samples=[str(cell) for cell in [*head, *tail]][:VERIFY_COLUMN_SAMPLE_VALUES],
            )
        )
    return profiles


def _render_table(table: TableOutput) -> str:
    if len(table.rows) > VERIFY_INLINE_TABLE_MAX_ROWS:
        return (
            f"[prediction_table]\n(row_count={len(table.rows)} exceeds inline limit; see column_profiles above and "
            "read `prediction.csv` under OUTPUT_DIR with run_python when exact rows matter)"
        )
    lines = ["[prediction_table]", ",".join(table.columns)]
    lines.extend(",".join(str(cell) for cell in row) for row in table.rows)
    return "\n".join(lines)
