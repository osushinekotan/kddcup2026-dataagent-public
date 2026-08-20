from pathlib import Path

from dataagent.a.v02.core.runner import private_task_artifact_dir
from dataagent.a.v02.core.tasks import TaskSpec


def test_submission_private_artifacts_stay_out_of_logs() -> None:
    task = TaskSpec(
        task_id="task_86",
        difficulty="easy",
        question="List races.",
        task_dir=Path("/input/task_86"),
        context_dir=Path("/input/task_86/context"),
    )

    artifact_dir = private_task_artifact_dir(task)

    assert artifact_dir == Path("/tmp/dataagent/a.v02/task_86")
    assert not str(artifact_dir).startswith("/logs")
