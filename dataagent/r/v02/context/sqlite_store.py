from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def write_table(
    connection: sqlite3.Connection,
    table_name: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    *,
    column_type_overrides: dict[str, str] | None = None,
) -> None:
    column_types = {column: _infer_sql_type([row.get(column) for row in rows]) for column in columns}
    if column_type_overrides:
        column_types.update(column_type_overrides)
    column_defs = ", ".join(f"{quote_identifier(column)} {column_types[column]}" for column in columns)
    connection.execute(f"drop table if exists {quote_identifier(table_name)}")
    connection.execute(f"create table {quote_identifier(table_name)} ({column_defs})")
    if not rows:
        return

    placeholders = ", ".join("?" for _ in columns)
    column_names = ", ".join(quote_identifier(column) for column in columns)
    values = [[_sqlite_value(row.get(column), column_types[column]) for column in columns] for row in rows]
    connection.executemany(
        f"insert into {quote_identifier(table_name)} ({column_names}) values ({placeholders})",
        values,
    )


def existing_table_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with sqlite3.connect(path) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "select name from sqlite_master where type = 'table' and name not like 'sqlite_%'"
            )
        }


def unique_table_name(base_name: str, used_names: set[str]) -> str:
    candidate = base_name or "source"
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    suffix = 2
    while f"{candidate}_{suffix}" in used_names:
        suffix += 1
    unique = f"{candidate}_{suffix}"
    used_names.add(unique)
    return unique


def sanitize_identifier(value: str) -> str:
    sanitized = re.sub(r"\W+", "_", value.strip())
    sanitized = sanitized.strip("_")
    if not sanitized:
        return "source"
    if sanitized[0].isdigit():
        return f"source_{sanitized}"
    return sanitized


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _infer_sql_type(values: Iterable[Any]) -> str:
    non_empty_values = [value for value in values if value not in (None, "")]
    if not non_empty_values:
        return "TEXT"
    if all(looks_like_int(value) for value in non_empty_values):
        return "INTEGER"
    if all(_looks_like_number(value) for value in non_empty_values):
        return "REAL"
    return "TEXT"


def _sqlite_value(value: Any, sql_type: str) -> Any:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if sql_type == "INTEGER" and looks_like_int(value):
        return int(value)
    if sql_type == "REAL" and _looks_like_number(value):
        return float(value)
    return str(value)


def looks_like_int(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if not isinstance(value, str):
        return False
    return re.fullmatch(r"[+-]?\d+", value.strip()) is not None


def _looks_like_number(value: Any) -> bool:
    if isinstance(value, bool | int | float):
        return True
    if not isinstance(value, str):
        return False
    try:
        float(value.strip())
    except ValueError:
        return False
    return True
