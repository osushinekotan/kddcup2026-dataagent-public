from __future__ import annotations

from pathlib import Path

import pytest

from scripts import build_submission


def test_parse_args_requires_experiment() -> None:
    with pytest.raises(SystemExit):
        build_submission.parse_args(["--team-id", "team1", "--submission-version", "2"])


def test_parse_args_accepts_explicit_experiment() -> None:
    args = build_submission.parse_args(["--team-id", "team1", "--submission-version", "2", "--exp", "d.v01"])

    assert args.exp == "d.v01"


def test_parse_args_supports_version_alias() -> None:
    args = build_submission.parse_args(["--team-id", "team1", "--version", "2", "--exp", "d.v01"])

    assert args.submission_version == "2"


def test_make_submission_spec_from_team_number() -> None:
    spec = build_submission.make_submission_spec(
        team_id=None,
        team_number="0012",
        submission_version="3",
        exp="c.v05",
        output_dir=Path("dist/submissions"),
    )

    assert spec.team_id == "team12"
    assert spec.version_tag == "v3"
    assert spec.exp == "c.v05"
    assert spec.image_tag == "team12:v3"
    assert spec.archive_path == Path("dist/submissions/team12_v3.tar.gz")


def test_make_submission_spec_from_exact_team_id_and_v_prefixed_version() -> None:
    spec = build_submission.make_submission_spec(
        team_id="team-alpha_1",
        team_number=None,
        submission_version="v7",
        exp="c.v05",
        output_dir=Path("dist/submissions"),
    )

    assert spec.team_id == "team-alpha_1"
    assert spec.version_tag == "v7"
    assert spec.image_tag == "team-alpha_1:v7"


def test_make_submission_spec_supports_final_version() -> None:
    spec = build_submission.make_submission_spec(
        team_id="team1683",
        team_number=None,
        submission_version="final",
        exp="f.v03",
        output_dir=Path("dist/submissions"),
    )

    assert spec.version_tag == "final"
    assert spec.image_tag == "team1683:final"
    assert spec.archive_path == Path("dist/submissions/team1683_final.tar.gz")


@pytest.mark.parametrize(
    ("team_id", "team_number", "submission_version", "exp"),
    [
        ("bad/name", None, "1", "c.v05"),
        ("team1", None, "v0", "c.v05"),
        ("team1", "1", "1", "c.v05"),
        ("team1", None, "1", "c05"),
    ],
)
def test_make_submission_spec_rejects_invalid_values(
    team_id: str | None,
    team_number: str | None,
    submission_version: str,
    exp: str,
) -> None:
    with pytest.raises(build_submission.SubmissionError):
        build_submission.make_submission_spec(
            team_id=team_id,
            team_number=team_number,
            submission_version=submission_version,
            exp=exp,
            output_dir=Path("dist/submissions"),
        )


def test_docker_build_command_targets_amd64_and_selected_experiment() -> None:
    spec = build_submission.make_submission_spec(
        team_id="team1",
        team_number=None,
        submission_version="2",
        exp="c.v05",
        output_dir=Path("dist/submissions"),
    )
    options = build_submission.BuildOptions(
        context_dir=Path("."),
        dockerfile=Path("Dockerfile"),
        output_dir=Path("dist/submissions"),
        force=False,
        skip_load_check=False,
        dry_run=False,
    )

    command = build_submission.docker_build_command(spec, options)

    assert command == [
        "docker",
        "build",
        "--platform",
        "linux/amd64",
        "--build-arg",
        "SUBMISSION_EXP=c.v05",
        "-t",
        "team1:v2",
        "-f",
        "Dockerfile",
        ".",
    ]


def test_copy_submission_context_only_includes_selected_experiment(tmp_path: Path) -> None:
    spec = build_submission.make_submission_spec(
        team_id="team1",
        team_number=None,
        submission_version="2",
        exp="a.v01",
        output_dir=Path("dist/submissions"),
    )

    build_submission.copy_submission_context(Path("."), tmp_path, spec)

    assert (tmp_path / "dataagent/a/v01/__main__.py").is_file()
    assert not (tmp_path / "dataagent/a/v02").exists()
    assert not (tmp_path / "tests").exists()
    assert not (tmp_path / "backlog").exists()


def test_copy_submission_context_supports_experiment_local_runtime_metrics(tmp_path: Path) -> None:
    spec = build_submission.make_submission_spec(
        team_id="team1",
        team_number=None,
        submission_version="2",
        exp="a.v02",
        output_dir=Path("dist/submissions"),
    )

    build_submission.copy_submission_context(Path("."), tmp_path, spec)

    assert (tmp_path / "dataagent/a/v02/__main__.py").is_file()
    assert (tmp_path / "dataagent/a/v02/reporting/runtime_metrics.py").is_file()
    assert not (tmp_path / "dataagent/d/runtime_metrics.py").exists()
    assert not (tmp_path / "dataagent/c").exists()
    assert not (tmp_path / "dataagent/b").exists()
