from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict

from ..core.paths import RunPaths
from ..core.tables import normalize_cell
from ..core.tasks import TaskSpec
from ..core.text import compact_one_line
from .runtime_metrics import write_runtime_reports


class TaskScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    difficulty: str
    status: Literal["scored", "missing_prediction"]
    gold_columns: int
    predicted_columns: int
    matched_columns: int
    recall: float
    extra_columns: int
    score: float


def evaluate_run(paths: RunPaths, tasks: list[TaskSpec]) -> list[TaskScore]:
    if not paths.dev:
        return []

    scores: list[TaskScore] = []
    if paths.gold_dir is not None:
        for task in tasks:
            prediction_path = paths.output_dir / task.task_id / "prediction.csv"
            gold_path = paths.gold_dir / task.task_id / "gold.csv"
            if not gold_path.exists():
                continue
            scores.append(evaluate_task(task.task_id, task.difficulty, prediction_path, gold_path))

        write_scores(paths.logs_dir, scores)
        write_second_pass_report(paths, tasks)
    write_runtime_reports(paths.logs_dir)
    return scores


def write_second_pass_report(paths: RunPaths, tasks: list[TaskSpec]) -> None:
    """pass ごとの採点と検証判定・最終結果を並べ、二週目採用の後悔 (oracle 比) を測る dev 専用レポート。"""
    if paths.gold_dir is None:
        return
    rows: list[dict[str, object]] = []
    for task in tasks:
        task_dir = paths.output_dir / task.task_id
        passes_dir = task_dir / "passes"
        gold_path = paths.gold_dir / task.task_id / "gold.csv"
        if not gold_path.exists() or not passes_dir.is_dir():
            continue
        adoption = _load_json_dict(passes_dir / "adoption.json")
        adopted_pass = adoption.get("adopted_pass")
        selection = _load_json_dict(passes_dir / "final_select" / "decision.json")
        pass1_path = passes_dir / "pass_1" / "prediction.csv"
        if not pass1_path.is_file() and adopted_pass != 2:
            # NOTE: 一週目失敗時の eager write など、スナップショットなしで公式 prediction が
            # 一週目の内容のままのケース
            pass1_path = task_dir / "prediction.csv"
        pass1_score = evaluate_task(task.task_id, task.difficulty, pass1_path, gold_path).score
        verdict_record = _load_json_dict(passes_dir / "verify_1" / "verdict.json")
        raw_verdict = verdict_record.get("verdict")
        verdict: dict[str, object] = cast("dict[str, object]", raw_verdict) if isinstance(raw_verdict, dict) else {}
        raw_issues = verdict.get("issues")
        issues: list[object] = cast("list[object]", raw_issues) if isinstance(raw_issues, list) else []
        pass2_prediction = passes_dir / "pass_2" / "prediction.csv"
        pass2_score = (
            evaluate_task(task.task_id, task.difficulty, pass2_prediction, gold_path).score
            if pass2_prediction.is_file()
            else None
        )
        final_score = evaluate_task(task.task_id, task.difficulty, task_dir / "prediction.csv", gold_path).score
        pass_scores = [pass1_score] + ([pass2_score] if pass2_score is not None else [])
        rows.append(
            {
                "task_id": task.task_id,
                "difficulty": task.difficulty,
                "pass1_score": pass1_score,
                "verify_suspicious": verdict.get("suspicious"),
                "verify_confidence": verdict.get("confidence"),
                "verify_mode": verdict_record.get("mode"),
                "verify_reason": compact_one_line(str(issues[0]), limit=160) if issues else "",
                "verify_error": verdict_record.get("verifier_error"),
                "pass2_triggered": (passes_dir / "pass_2").is_dir(),
                "pass2_completed": pass2_prediction.is_file(),
                "pass2_score": pass2_score,
                "final_selection_mode": selection.get("mode"),
                "final_selection_error": selection.get("error"),
                "adopted_pass": adopted_pass,
                "final_score": final_score,
                "oracle_score": max(pass_scores),
            }
        )
    if not rows:
        return
    report_path = paths.logs_dir / "second_pass_report.csv"
    with report_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "task_id",
                "difficulty",
                "pass1_score",
                "verify_suspicious",
                "verify_confidence",
                "verify_mode",
                "verify_reason",
                "verify_error",
                "pass2_triggered",
                "pass2_completed",
                "pass2_score",
                "final_selection_mode",
                "final_selection_error",
                "adopted_pass",
                "final_score",
                "oracle_score",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _load_json_dict(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def evaluate_task(task_id: str, difficulty: str, prediction_path: Path, gold_path: Path) -> TaskScore:
    gold_columns = _read_column_vectors(gold_path)
    if not prediction_path.exists():
        return TaskScore(
            task_id=task_id,
            difficulty=difficulty,
            status="missing_prediction",
            gold_columns=len(gold_columns),
            predicted_columns=0,
            matched_columns=0,
            recall=0.0,
            extra_columns=0,
            score=0.0,
        )

    predicted_columns = _read_column_vectors(prediction_path)

    unmatched_predictions = list(predicted_columns)
    matched = 0
    for gold_column in gold_columns:
        try:
            match_index = unmatched_predictions.index(gold_column)
        except ValueError:
            continue
        matched += 1
        unmatched_predictions.pop(match_index)

    recall = matched / len(gold_columns) if gold_columns else 0.0
    extra_columns = max(len(predicted_columns) - matched, 0)
    penalty = extra_columns / len(predicted_columns) if predicted_columns else 0.0
    return TaskScore(
        task_id=task_id,
        difficulty=difficulty,
        status="scored",
        gold_columns=len(gold_columns),
        predicted_columns=len(predicted_columns),
        matched_columns=matched,
        recall=recall,
        extra_columns=extra_columns,
        score=recall - penalty,
    )


def write_scores(logs_dir: Path, scores: list[TaskScore]) -> None:
    metrics = {
        "tasks": len(scores),
        "average_score": sum(score.score for score in scores) / len(scores) if scores else 0.0,
        "average_recall": sum(score.recall for score in scores) / len(scores) if scores else 0.0,
        "column_match_mode": "content_vectors_ignore_headers",
    }
    (logs_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    with (logs_dir / "per_task_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "task_id",
                "difficulty",
                "status",
                "gold_columns",
                "predicted_columns",
                "matched_columns",
                "recall",
                "extra_columns",
                "score",
            ]
        )
        for score in scores:
            writer.writerow(
                [
                    score.task_id,
                    score.difficulty,
                    score.status,
                    score.gold_columns,
                    score.predicted_columns,
                    score.matched_columns,
                    f"{score.recall:.6f}",
                    score.extra_columns,
                    f"{score.score:.6f}",
                ]
            )


def _read_column_vectors(path: Path) -> list[tuple[str, ...]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    if not rows:
        return []
    # NOTE: 公式評価ではヘッダー名を採点に使わず、列ごとの値ベクトルだけを比較する
    body = rows[1:]
    column_count = len(rows[0])
    # NOTE: 行順は問わず multiset として比較したいので、各カラムを sorted tuple に正規化する
    return [
        tuple(sorted(normalize_cell(row[index] if index < len(row) else "") for row in body))
        for index in range(column_count)
    ]
