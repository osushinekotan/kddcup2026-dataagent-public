from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import tyro
from pydantic import BaseModel, ConfigDict, Field

# 既知の context モダリティ。ここに無いサブディレクトリは extra_dirs として記録する。
KNOWN_MODALITY_DIRS = ("csv", "db", "json", "doc")
KNOWLEDGE_FILE = "knowledge.md"

DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2, "extreme": 3}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLIC_DIR = REPO_ROOT / "data" / "synthetic"
DEFAULT_OUTPUT = DEFAULT_PUBLIC_DIR / "tasks_index.csv"


def task_sort_key(row: dict[str, object]) -> tuple[int, int, str]:
    diff_rank = DIFFICULTY_ORDER.get(str(row["difficulty"]), 99)
    task_num = row["task_num"]
    if not isinstance(task_num, int):
        task_num = 10**9
    return diff_rank, task_num, str(row["task_id"])


def parse_task_num(task_id: str) -> int | None:
    m = re.search(r"(\d+)$", task_id)
    return int(m.group(1)) if m else None


def count_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file())


def collect_task_row(task_dir: Path, output_root: Path) -> dict[str, object]:
    task_json_path = task_dir / "task.json"
    with task_json_path.open(encoding="utf-8") as f:
        meta = json.load(f)

    task_id = str(meta["task_id"])
    difficulty = str(meta.get("difficulty", ""))
    question = str(meta.get("question", "")).strip()

    context_dir = task_dir / "context"
    modality_counts: dict[str, int] = {}
    extra_entries: list[str] = []
    has_knowledge = False

    if context_dir.is_dir():
        for entry in sorted(context_dir.iterdir()):
            if entry.is_file():
                if entry.name == KNOWLEDGE_FILE:
                    has_knowledge = True
                else:
                    extra_entries.append(entry.name)
                continue
            if entry.is_dir():
                if entry.name in KNOWN_MODALITY_DIRS:
                    modality_counts[entry.name] = count_files(entry)
                else:
                    extra_entries.append(f"{entry.name}/")

    modalities_present = sorted(name for name, n in modality_counts.items() if n > 0)
    if has_knowledge:
        modalities_present.append("knowledge")

    gold_path = output_root / task_id / "gold.csv"

    return {
        "task_id": task_id,
        "task_num": parse_task_num(task_id),
        "difficulty": difficulty,
        "question": question,
        "n_csv": modality_counts.get("csv", 0),
        "n_db": modality_counts.get("db", 0),
        "n_json": modality_counts.get("json", 0),
        "n_doc": modality_counts.get("doc", 0),
        "has_knowledge": int(has_knowledge),
        "modalities": ",".join(modalities_present),
        "extra_entries": ",".join(extra_entries),
        "has_gold": int(gold_path.is_file()),
    }


def build_index(public_dir: Path) -> list[dict[str, object]]:
    input_root = public_dir / "input"
    output_root = public_dir / "output"
    if not input_root.is_dir():
        raise FileNotFoundError(f"input directory not found: {input_root}")

    rows: list[dict[str, object]] = []
    for task_dir in sorted(input_root.iterdir()):
        if not task_dir.is_dir():
            continue
        if not (task_dir / "task.json").is_file():
            continue
        rows.append(collect_task_row(task_dir, output_root))

    rows.sort(key=task_sort_key)
    return rows


def write_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = [
        "task_id",
        "task_num",
        "difficulty",
        "question",
        "n_csv",
        "n_db",
        "n_json",
        "n_doc",
        "has_knowledge",
        "modalities",
        "extra_entries",
        "has_gold",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(rows: list[dict[str, object]]) -> None:
    by_diff: dict[str, int] = {}
    for row in rows:
        d = str(row["difficulty"]) or "(missing)"
        by_diff[d] = by_diff.get(d, 0) + 1
    print(f"Indexed {len(rows)} tasks.")
    for diff in sorted(by_diff, key=lambda x: DIFFICULTY_ORDER.get(x, 99)):
        print(f"  {diff:8s} {by_diff[diff]:>3d}")


class CliArgs(BaseModel):
    """Index data/public tasks into a CSV summary."""

    model_config = ConfigDict(frozen=True)

    public_dir: Path = Field(
        default=DEFAULT_PUBLIC_DIR,
        description=f"Path to data/public. Defaults to {DEFAULT_PUBLIC_DIR}.",
    )
    output: Path = Field(
        default=DEFAULT_OUTPUT,
        description=f"Output CSV path. Defaults to {DEFAULT_OUTPUT}.",
    )


def main() -> None:
    args = tyro.cli(CliArgs)
    rows = build_index(args.public_dir)
    write_csv(rows, args.output)
    print_summary(rows)
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
