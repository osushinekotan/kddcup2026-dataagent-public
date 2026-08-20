"""Compare per-task scores of two dataagent runs (before vs after).

Each run directory holds the ``per_task_scores.csv`` written by ``evaluate_run``.
This script diffs two of them — typically a baseline experiment against a
changed one on the same task set — and reports the overall, per-difficulty, and
per-task score deltas so a before/after evaluation is actionable.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import tyro
from pydantic import BaseModel, ConfigDict, Field

_SCORES_FILENAME = "per_task_scores.csv"


class CliArgs(BaseModel):
    """Compare per-task scores of two runs."""

    model_config = ConfigDict(frozen=True)

    before: Path = Field(description="Baseline run directory or per_task_scores.csv (e.g. data/runs/g/v03/<ts>).")
    after: Path = Field(description="Changed run directory or per_task_scores.csv (e.g. data/runs/g/v04/<ts>).")
    epsilon: float = Field(default=1e-6, description="Score gaps below this are treated as unchanged.")


@dataclass(frozen=True)
class TaskRow:
    difficulty: str
    status: str
    score: float


def main() -> None:
    args = tyro.cli(CliArgs)
    before = load_scores(args.before)
    after = load_scores(args.after)
    report(before, after, before_label=str(args.before), after_label=str(args.after), epsilon=args.epsilon)


def load_scores(path: Path) -> dict[str, TaskRow]:
    """Load per-task scores from a run directory or a per_task_scores.csv path.

    Args:
        path: A run directory containing ``per_task_scores.csv``, or that file.

    Returns:
        Mapping from task id to its difficulty, status, and score.

    Raises:
        FileNotFoundError: If the scores file cannot be located.
    """
    scores_path = path / _SCORES_FILENAME if path.is_dir() else path
    if not scores_path.is_file():
        raise FileNotFoundError(f"per_task_scores.csv not found at: {scores_path}")
    rows: dict[str, TaskRow] = {}
    with scores_path.open(encoding="utf-8", newline="") as file:
        for record in csv.DictReader(file):
            task_id = record["task_id"]
            rows[task_id] = TaskRow(
                difficulty=record.get("difficulty", ""),
                status=record.get("status", ""),
                score=float(record.get("score", "0") or 0.0),
            )
    return rows


def report(
    before: dict[str, TaskRow],
    after: dict[str, TaskRow],
    *,
    before_label: str,
    after_label: str,
    epsilon: float,
) -> None:
    """Print an overall, per-difficulty, and per-task before/after comparison."""
    common = sorted(set(before) & set(after))
    only_before = sorted(set(before) - set(after))
    only_after = sorted(set(after) - set(before))

    print(f"before  {before_label}  ({len(before)} tasks)")
    print(f"after   {after_label}  ({len(after)} tasks)")
    print(f"common  {len(common)} tasks")
    if only_before:
        print(f"only in before ({len(only_before)}): {', '.join(only_before)}")
    if only_after:
        print(f"only in after ({len(only_after)}): {', '.join(only_after)}")
    if not common:
        print("\nno shared tasks to compare.")
        return

    before_avg = _mean(before[task_id].score for task_id in common)
    after_avg = _mean(after[task_id].score for task_id in common)
    print(f"\noverall average_score: {before_avg:+.4f} -> {after_avg:+.4f}   delta {after_avg - before_avg:+.4f}")

    print("\nby difficulty:")
    by_difficulty: dict[str, list[str]] = defaultdict(list)
    for task_id in common:
        by_difficulty[after[task_id].difficulty or before[task_id].difficulty].append(task_id)
    for difficulty in sorted(by_difficulty):
        ids = by_difficulty[difficulty]
        b = _mean(before[task_id].score for task_id in ids)
        a = _mean(after[task_id].score for task_id in ids)
        print(f"  {difficulty:8s} ({len(ids):3d})  {b:+.4f} -> {a:+.4f}  {a - b:+.4f}")

    improved: list[tuple[str, float, float]] = []
    regressed: list[tuple[str, float, float]] = []
    for task_id in common:
        delta = after[task_id].score - before[task_id].score
        if delta > epsilon:
            improved.append((task_id, before[task_id].score, after[task_id].score))
        elif delta < -epsilon:
            regressed.append((task_id, before[task_id].score, after[task_id].score))

    improved.sort(key=lambda item: item[2] - item[1], reverse=True)
    regressed.sort(key=lambda item: item[2] - item[1])
    _print_changed("improved", improved, after, before)
    _print_changed("regressed", regressed, after, before)
    print(f"\nunchanged: {len(common) - len(improved) - len(regressed)}")


def _print_changed(
    label: str,
    changed: list[tuple[str, float, float]],
    after: dict[str, TaskRow],
    before: dict[str, TaskRow],
) -> None:
    print(f"\n{label} ({len(changed)}):")
    for task_id, before_score, after_score in changed:
        difficulty = after[task_id].difficulty or before[task_id].difficulty
        print(
            f"  {task_id:28s} {difficulty:8s} {before_score:+.4f} -> {after_score:+.4f}  ({after_score - before_score:+.4f})"
        )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


if __name__ == "__main__":
    main()
