from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import tyro
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO_ROOT / "dataagent"

BumpKind = Literal["minor", "major"]


class CliArgs(BaseModel):
    """Scaffold a new experiment directory under dataagent/<major>/<minor>/.

    With --source, the chosen experiment is copied into the new directory.
    Without --source, an empty __main__.py and a README.md with only the title line are created.
    By default a backlog task is created and linked to the experiment; pass --no-task to skip.
    """

    model_config = ConfigDict(frozen=True)

    bump: BumpKind = Field(
        description="minor advances vNN within the same major; major advances the letter and resets to v01."
    )
    source: str | None = Field(
        default=None,
        description="Existing experiment to copy from, e.g. a.v01. When omitted, an empty skeleton is created.",
    )
    no_task: bool = Field(
        default=False,
        description="Skip auto-creating a backlog task for the new experiment.",
    )
    root: Path = Field(
        default=DEFAULT_ROOT,
        description=f"Experiment package root. Defaults to {DEFAULT_ROOT.relative_to(REPO_ROOT)}.",
    )


def main() -> None:
    args = tyro.cli(CliArgs)
    major, minor = derive_target(args.root, args.bump, args.source)
    target_dir = args.root / major / minor
    target_name = f"{major}.{minor}"

    if target_dir.exists():
        raise RuntimeError(f"Target already exists: {target_name}")

    if args.source is not None:
        copy_source(args.root, args.source, target_dir)
        action = f"copied from {args.source}"
    else:
        create_empty(target_dir, target_name)
        action = "empty skeleton"

    task_id: str | None = None
    if not args.no_task:
        task_id = create_backlog_task(target_name, args.source, target_dir)
        if task_id is not None:
            append_backlog_section(target_dir / "README.md", task_id)

    try:
        display = target_dir.relative_to(REPO_ROOT)
    except ValueError:
        display = target_dir
    suffix = f", linked {task_id}" if task_id else ""
    print(f"Created {display} ({action}){suffix}")


def parse_exp(name: str) -> tuple[str, str]:
    parts = name.split(".")
    if len(parts) != 2:
        raise ValueError(f"Invalid experiment name: {name!r} (expected '<letter>.v<NN>')")
    major, minor = parts
    if len(major) != 1 or not (major.isalpha() and major.islower()):
        raise ValueError(f"Invalid major in {name!r}: must be a single lowercase letter")
    if not minor.startswith("v") or not minor[1:].isdigit():
        raise ValueError(f"Invalid minor in {name!r}: must look like 'vNN'")
    return major, minor


def next_major(major: str) -> str:
    if major == "z":
        raise RuntimeError("Major exceeded 'z'. Revisit the naming scheme (see decision-1).")
    return chr(ord(major) + 1)


def next_minor(minor: str) -> str:
    return f"v{int(minor[1:]) + 1:02d}"


def scan_experiments(root: Path) -> list[tuple[str, str]]:
    if not root.is_dir():
        return []
    pairs: list[tuple[str, str]] = []
    for major_dir in sorted(root.iterdir()):
        name = major_dir.name
        if not major_dir.is_dir() or len(name) != 1 or not (name.isalpha() and name.islower()):
            continue
        for minor_dir in sorted(major_dir.iterdir()):
            minor_name = minor_dir.name
            if minor_dir.is_dir() and minor_name.startswith("v") and minor_name[1:].isdigit():
                pairs.append((name, minor_name))
    return pairs


def derive_target(root: Path, bump: BumpKind, source: str | None) -> tuple[str, str]:
    if source is not None:
        major, minor = parse_exp(source)
        if not (root / major / minor).is_dir():
            raise RuntimeError(f"Source not found: {source}")
        pairs = scan_experiments(root)
        if bump == "minor":
            # NOTE: SOURCE が存在することを既に検証済みなので、同じ major の minor は必ず 1 件以上ある。
            latest_minor = max(m for maj, m in pairs if maj == major)
            return major, next_minor(latest_minor)
        latest_major = max(maj for maj, _ in pairs)
        return next_major(latest_major), "v01"

    pairs = scan_experiments(root)
    if not pairs:
        return "a", "v01"

    latest_major = max(major for major, _ in pairs)
    if bump == "minor":
        latest_minor = max(minor for major, minor in pairs if major == latest_major)
        return latest_major, next_minor(latest_minor)
    return next_major(latest_major), "v01"


def copy_source(root: Path, source: str, target_dir: Path) -> None:
    src_major, src_minor = parse_exp(source)
    src_dir = root / src_major / src_minor
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, target_dir, ignore=shutil.ignore_patterns("__pycache__"))


def create_empty(target_dir: Path, target_name: str) -> None:
    target_dir.mkdir(parents=True, exist_ok=False)
    (target_dir / "__main__.py").write_text("", encoding="utf-8")
    (target_dir / "README.md").write_text(f"# {target_name}\n", encoding="utf-8")


def create_backlog_task(target_name: str, source: str | None, target_dir: Path) -> str | None:
    """Create a backlog task tracking the new experiment. Returns the task id, or None on failure."""
    title = f"Experiment {target_name}"
    if source is not None:
        title += f" (based on {source})"

    try:
        rel_dir = target_dir.relative_to(REPO_ROOT)
    except ValueError:
        rel_dir = target_dir

    description = build_task_description(target_name, source, rel_dir)

    try:
        result = subprocess.run(
            [
                "backlog",
                "task",
                "create",
                title,
                "--description",
                description,
                "--labels",
                f"exp:{target_name}",
                "--ref",
                str(rel_dir),
                "--plain",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        print("warning: backlog CLI not found; skipping task creation")
        return None
    except subprocess.CalledProcessError as error:
        print(f"warning: backlog task create failed: {error.stderr.strip() or error}")
        return None

    # NOTE: backlog --plain は冒頭の "File: .../task-NN - ...md" 行で task id が確定するのでそこから抽出する。
    match = re.search(r"task-\d+", result.stdout)
    if match is None:
        print(f"warning: could not parse task id from backlog output:\n{result.stdout}")
        return None
    return match.group(0)


def build_task_description(target_name: str, source: str | None, rel_dir: Path) -> str:
    lines = [
        f"Tracking task for experiment **{target_name}**.",
        "",
        f"- Directory: `{rel_dir}`",
    ]
    if source is not None:
        lines.append(f"- Source: `{source}`")
    if source is not None:
        lines.extend(
            [
                "",
                "## Changes vs source",
                "",
                "_Record what differs from the source here._",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Approach",
                "",
                "_Describe the approach here._",
            ]
        )
    lines.extend(
        [
            "",
            "## Results",
            "",
            "_Record evaluation results here._",
            "",
            "## Follow-ups",
            "",
            "_Record open questions and next steps here._",
        ]
    )
    return "\n".join(lines)


def append_backlog_section(readme: Path, task_id: str) -> None:
    text = readme.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    section = f"\n## Backlog\n\n- {task_id}: primary tracking ticket\n"
    readme.write_text(text + section, encoding="utf-8")


if __name__ == "__main__":
    main()
