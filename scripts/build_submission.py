from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import tyro

ARCHIVE_SIZE_LIMIT_BYTES = 10 * 1024 * 1024 * 1024
DEFAULT_OUTPUT_DIR = Path("dist/submissions")
TEAM_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
EXP_RE = re.compile(r"[a-z]\.v[0-9]{2,}\Z")
VERSION_RE = re.compile(r"v?([1-9][0-9]*)\Z")
FINAL_VERSION = "final"


@dataclass(frozen=True)
class SubmissionSpec:
    team_id: str
    version_tag: str
    exp: str
    image_tag: str
    archive_path: Path


@dataclass(frozen=True)
class BuildOptions:
    context_dir: Path
    dockerfile: Path
    output_dir: Path
    force: bool
    skip_load_check: bool
    dry_run: bool


@dataclass(frozen=True)
class CliArgs:
    submission_version: Annotated[str, tyro.conf.arg(aliases=["--version"])]
    exp: str
    team_id: str | None = None
    team_number: str | None = None
    context_dir: Path = Path(".")
    dockerfile: Path = Path("Dockerfile")
    output_dir: Path = DEFAULT_OUTPUT_DIR
    force: bool = False
    skip_load_check: bool = False
    dry_run: bool = False


class SubmissionError(RuntimeError):
    pass


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        spec = make_submission_spec(
            team_id=args.team_id,
            team_number=args.team_number,
            submission_version=args.submission_version,
            exp=args.exp,
            output_dir=args.output_dir,
        )
        options = BuildOptions(
            context_dir=args.context_dir,
            dockerfile=args.dockerfile,
            output_dir=args.output_dir,
            force=args.force,
            skip_load_check=args.skip_load_check,
            dry_run=args.dry_run,
        )
        build_submission(spec, options)
    except SubmissionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


def parse_args(argv: Sequence[str] | None = None) -> CliArgs:
    return tyro.cli(CliArgs, args=argv, description="Build a KDD Cup Data Agents Docker submission archive.")


def make_submission_spec(
    *,
    team_id: str | None,
    team_number: str | None,
    submission_version: str,
    exp: str,
    output_dir: Path,
) -> SubmissionSpec:
    normalized_team_id = normalize_team(team_id=team_id, team_number=team_number)
    version_tag = normalize_version(submission_version)
    normalized_exp = normalize_exp(exp)
    image_tag = f"{normalized_team_id}:{version_tag}"
    archive_path = output_dir / f"{normalized_team_id}_{version_tag}.tar.gz"
    return SubmissionSpec(
        team_id=normalized_team_id,
        version_tag=version_tag,
        exp=normalized_exp,
        image_tag=image_tag,
        archive_path=archive_path,
    )


def normalize_team(*, team_id: str | None, team_number: str | None) -> str:
    if team_id is not None and team_number is not None:
        raise SubmissionError("Use either --team-id or --team-number, not both.")
    if team_id is not None:
        value = team_id.strip()
        if not value:
            raise SubmissionError("--team-id cannot be empty.")
        if ":" in value or "/" in value:
            raise SubmissionError("--team-id must not contain ':' or '/'.")
        if not TEAM_ID_RE.fullmatch(value):
            raise SubmissionError("--team-id contains unsupported characters.")
        return value

    if team_number is None:
        raise SubmissionError("Either --team-id or --team-number is required.")
    value = team_number.strip()
    if not value.isdigit() or int(value) <= 0:
        raise SubmissionError("--team-number must be a positive integer.")
    return f"team{int(value)}"


def normalize_version(value: str) -> str:
    normalized = value.strip()
    if normalized == FINAL_VERSION:
        return FINAL_VERSION
    match = VERSION_RE.fullmatch(normalized)
    if match is None:
        raise SubmissionError("--submission-version must be a positive integer with optional v prefix, or final.")
    return f"v{int(match.group(1))}"


def normalize_exp(value: str) -> str:
    normalized = value.strip()
    if not EXP_RE.fullmatch(normalized):
        raise SubmissionError("--exp must look like d.v01.")
    return normalized


def build_submission(spec: SubmissionSpec, options: BuildOptions) -> None:
    preflight(spec, options)
    options.output_dir.mkdir(parents=True, exist_ok=True)

    save_command = ["docker", "save", spec.image_tag]
    load_command = ["docker", "load", "--input", str(spec.archive_path)]

    print(f"image: {spec.image_tag}", flush=True)
    print(f"archive: {spec.archive_path}", flush=True)
    print(f"save: {shlex_join(save_command)} | gzip -c > {shlex_quote(str(spec.archive_path))}", flush=True)

    with prepared_build_context(spec, options) as build_context:
        build_options = BuildOptions(
            context_dir=build_context,
            dockerfile=Path("Dockerfile"),
            output_dir=options.output_dir,
            force=options.force,
            skip_load_check=options.skip_load_check,
            dry_run=options.dry_run,
        )
        build_command = docker_build_command(spec, build_options)
        print_command("build", build_command)

        if options.dry_run:
            if not options.skip_load_check:
                print_command("load-check", load_command)
            print("dry-run: no Docker commands were executed.", flush=True)
            return

        run_checked(build_command)
        save_image_archive(save_command, spec.archive_path)
        validate_archive_size(spec.archive_path)
        inspect_built_image(spec)
        if not options.skip_load_check:
            print_command("load-check", load_command)
            run_checked(load_command)
            inspect_built_image(spec)

    print(f"created: {spec.archive_path}", flush=True)


@contextmanager
def prepared_build_context(spec: SubmissionSpec, options: BuildOptions) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="dataagent-submission-") as temp_dir:
        build_context = Path(temp_dir)
        copy_submission_context(options.context_dir, build_context, spec)
        yield build_context


def copy_submission_context(source_root: Path, build_context: Path, spec: SubmissionSpec) -> None:
    source_root = source_root.resolve()
    exp_major, exp_version = spec.exp.split(".", maxsplit=1)
    required_files = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "Dockerfile",
        ".dockerignore",
        "dataagent/__init__.py",
        "scripts/submission_entrypoint.sh",
    ]
    shared_runtime_metrics = f"dataagent/{exp_major}/runtime_metrics.py"
    if (source_root / shared_runtime_metrics).is_file():
        required_files.append(shared_runtime_metrics)
    for relative_file in required_files:
        source = source_root / relative_file
        if source.is_file():
            copy_file(source, build_context / relative_file)

    exp_source = source_root / "dataagent" / exp_major / exp_version
    exp_target = build_context / "dataagent" / exp_major / exp_version
    if not exp_source.is_dir():
        raise SubmissionError(f"Experiment directory does not exist: {exp_source}")
    shutil.copytree(exp_source, exp_target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    included_paths = sorted(path.relative_to(build_context).as_posix() for path in build_context.rglob("*"))
    forbidden_fragments = ("tests/", "backlog/", "data/runs/", "data/public/")
    for path in included_paths:
        if any(fragment in f"/{path}" for fragment in forbidden_fragments):
            raise SubmissionError(f"Slim build context unexpectedly includes unrelated path: {path}")
        if _is_unrelated_experiment_path(path, exp_major=exp_major):
            raise SubmissionError(f"Slim build context unexpectedly includes unrelated path: {path}")


def _is_unrelated_experiment_path(path: str, *, exp_major: str) -> bool:
    parts = path.split("/")
    return len(parts) >= 2 and parts[0] == "dataagent" and len(parts[1]) == 1 and parts[1] != exp_major


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def preflight(spec: SubmissionSpec, options: BuildOptions) -> None:
    context_dir = options.context_dir
    dockerfile = resolve_under_context(context_dir, options.dockerfile)
    exp_dir = context_dir / "dataagent" / spec.exp.replace(".", "/")
    entrypoint = context_dir / "scripts" / "submission_entrypoint.sh"

    if not dockerfile.is_file():
        raise SubmissionError(f"Dockerfile does not exist: {dockerfile}")
    if not exp_dir.is_dir():
        raise SubmissionError(f"Experiment directory does not exist: {exp_dir}")
    if not (exp_dir / "__main__.py").is_file():
        raise SubmissionError(f"Experiment is not runnable with python -m: {exp_dir}")
    if not entrypoint.is_file():
        raise SubmissionError(f"Submission entrypoint is missing: {entrypoint}")

    dockerfile_text = dockerfile.read_text(encoding="utf-8")
    require_text(dockerfile_text, "SUBMISSION_EXP", dockerfile)
    require_text(dockerfile_text, "scripts/submission_entrypoint.sh", dockerfile)
    require_text(dockerfile_text, "linux/amd64", dockerfile)

    entrypoint_text = entrypoint.read_text(encoding="utf-8")
    require_text(entrypoint_text, "/logs/runtime.log", entrypoint)
    require_text(entrypoint_text, "python -m", entrypoint)
    require_text(entrypoint_text, "dataagent.${exp}", entrypoint)

    dockerignore = context_dir / ".dockerignore"
    if not dockerignore.is_file():
        raise SubmissionError(".dockerignore is missing.")
    dockerignore_entries = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    for entry in (".env", "data", "dist", ".git", ".venv"):
        if entry not in dockerignore_entries:
            raise SubmissionError(f".dockerignore must exclude {entry!r}.")

    model_config = first_existing_file(exp_dir / "configs" / "model.py", exp_dir / "config" / "llm.py")
    io_module = first_existing_file(exp_dir / "io.py", exp_dir / "core" / "paths.py")
    for env_name in ("MODEL_API_URL", "MODEL_API_KEY", "MODEL_NAME"):
        require_text(model_config.read_text(encoding="utf-8"), env_name, model_config)
    io_text = io_module.read_text(encoding="utf-8")
    for path in ('Path("/input")', 'Path("/output")', 'Path("/logs")'):
        require_text(io_text, path, io_module)

    if spec.archive_path.exists() and not options.force:
        raise SubmissionError(f"Archive already exists. Use --force to overwrite: {spec.archive_path}")
    if shutil.which("docker") is None and not options.dry_run:
        raise SubmissionError("docker executable was not found in PATH.")
    if shutil.which("gzip") is None and not options.dry_run:
        raise SubmissionError("gzip executable was not found in PATH.")


def resolve_under_context(context_dir: Path, dockerfile: Path) -> Path:
    if dockerfile.is_absolute():
        return dockerfile
    return context_dir / dockerfile


def first_existing_file(*paths: Path) -> Path:
    for path in paths:
        if path.is_file():
            return path
    candidates = ", ".join(str(path) for path in paths)
    raise SubmissionError(f"None of the expected files exist: {candidates}")


def require_text(text: str, needle: str, path: Path) -> None:
    if needle not in text:
        raise SubmissionError(f"{path} does not contain required text: {needle}")


def docker_build_command(spec: SubmissionSpec, options: BuildOptions) -> list[str]:
    return [
        "docker",
        "build",
        "--platform",
        "linux/amd64",
        "--build-arg",
        f"SUBMISSION_EXP={spec.exp}",
        "-t",
        spec.image_tag,
        "-f",
        str(resolve_under_context(options.context_dir, options.dockerfile)),
        str(options.context_dir),
    ]


def print_command(label: str, command: Sequence[str]) -> None:
    print(f"{label}: {shlex_join(command)}", flush=True)


def shlex_join(command: Sequence[str]) -> str:
    return " ".join(shlex_quote(part) for part in command)


def shlex_quote(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:=+-]+", value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def run_checked(command: Sequence[str]) -> None:
    subprocess.run(command, check=True)


def save_image_archive(save_command: Sequence[str], archive_path: Path) -> None:
    with archive_path.open("wb") as output_file:
        save_process = subprocess.Popen(save_command, stdout=subprocess.PIPE)
        if save_process.stdout is None:
            raise SubmissionError("docker save did not provide stdout.")
        gzip_process = subprocess.Popen(["gzip", "-c"], stdin=save_process.stdout, stdout=output_file)
        save_process.stdout.close()
        gzip_returncode = gzip_process.wait()
        save_returncode = save_process.wait()

    if save_returncode != 0:
        raise SubmissionError(f"docker save failed with exit code {save_returncode}.")
    if gzip_returncode != 0:
        raise SubmissionError(f"gzip failed with exit code {gzip_returncode}.")


def validate_archive_size(archive_path: Path) -> None:
    size = archive_path.stat().st_size
    if size > ARCHIVE_SIZE_LIMIT_BYTES:
        size_gb = size / 1024 / 1024 / 1024
        raise SubmissionError(f"Archive is {size_gb:.2f} GiB, exceeding the 10 GiB limit.")


def inspect_built_image(spec: SubmissionSpec) -> None:
    result = subprocess.run(
        ["docker", "image", "inspect", spec.image_tag, "--format", "{{json .Config}}"],
        check=True,
        text=True,
        capture_output=True,
    )
    config = json.loads(result.stdout)
    env = config.get("Env") or []
    entrypoint = config.get("Entrypoint") or []
    cmd = config.get("Cmd") or []
    if f"SUBMISSION_EXP={spec.exp}" not in env:
        raise SubmissionError(f"Image env does not pin SUBMISSION_EXP={spec.exp}.")
    if "scripts/submission_entrypoint.sh" not in " ".join([*entrypoint, *cmd]):
        raise SubmissionError("Image command does not run scripts/submission_entrypoint.sh.")


if __name__ == "__main__":
    raise SystemExit(main())
