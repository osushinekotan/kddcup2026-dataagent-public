from __future__ import annotations

import csv
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class TableOutput(BaseModel):
    columns: list[str]
    rows: list[list[str]]


_THOUSANDS_DISPLAY_NUMBER_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def write_prediction(output_dir: Path, table: TableOutput) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "prediction.csv"
    # NOTE: run timeout の SIGKILL や二週目採用の上書きで壊れた CSV を残さないよう、
    # 一時ファイルへ書いてから os.replace で原子的に置き換える
    tmp_path = output_dir / f"prediction.csv.tmp-{os.getpid()}"
    with tmp_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([serialize_prediction_cell(column) for column in table.columns])
        for row in table.rows:
            padded = list(row[: len(table.columns)])
            if len(padded) < len(table.columns):
                padded.extend([""] * (len(table.columns) - len(padded)))
            writer.writerow([canonicalize_final_answer_cell(value) for value in padded])
    os.replace(tmp_path, prediction_path)
    return prediction_path


def serialize_prediction_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    text = str(value).strip()
    return "" if text == "" else text


def canonicalize_final_answer_table(table: TableOutput) -> TableOutput:
    return TableOutput(
        columns=[serialize_prediction_cell(column) for column in table.columns],
        rows=[[canonicalize_final_answer_cell(cell) for cell in row] for row in table.rows],
    )


def canonicalize_final_answer_cell(value: Any) -> str:
    text = serialize_prediction_cell(value)
    if text == "":
        return ""
    return _canonicalize_thousands_display_number(text) or text


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _normalize_number(str(value)) or str(value)

    text = str(value).strip()
    if text == "":
        return ""
    number = _normalize_number(text)
    return number if number is not None else text


def _canonicalize_thousands_display_number(text: str) -> str | None:
    if _THOUSANDS_DISPLAY_NUMBER_RE.fullmatch(text) is None:
        return None

    unsigned = text[1:] if text[:1] in {"+", "-"} else text
    first_group = unsigned.split(",", 1)[0]
    if len(first_group) > 1 and first_group.startswith("0"):
        return None

    candidate = text.replace(",", "")
    try:
        decimal = Decimal(candidate)
    except InvalidOperation:
        return None
    if not decimal.is_finite():
        return None
    return candidate


def _normalize_number(text: str) -> str | None:
    try:
        decimal = Decimal(text)
    except InvalidOperation:
        return None
    if not decimal.is_finite():
        return text

    rounded = decimal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if rounded == rounded.to_integral():
        return str(rounded.quantize(Decimal("1")))
    return format(rounded, "f")
