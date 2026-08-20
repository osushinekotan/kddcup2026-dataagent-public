from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd


@dataclass(frozen=True)
class DataAgentPaths:
    context: Path
    task: Path
    output: Path
    prediction: Path

    def context_path(self, relative_path: str | Path) -> Path:
        return _safe_child(self.context, relative_path, label="CONTEXT_DIR")

    def task_path(self, relative_path: str | Path) -> Path:
        return _safe_child(self.task, relative_path, label="TASK_DIR")

    def output_path(self, relative_path: str | Path) -> Path:
        return _safe_child(self.output, relative_path, label="OUTPUT_DIR")

    def prediction_path(self, relative_path: str | Path) -> Path:
        return _safe_child(self.prediction, relative_path, label="PREDICTION_DIR")


def load_paths() -> DataAgentPaths:
    return DataAgentPaths(
        context=_required_path("CONTEXT_DIR"),
        task=_required_path("TASK_DIR"),
        output=_required_path("OUTPUT_DIR"),
        prediction=_required_path("PREDICTION_DIR"),
    )


def read_sqlite(
    relative_db_path: str | Path,
    sql: str,
    params: Sequence[Any] | Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    db_path = _sqlite_path(relative_db_path)
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        return CaseTolerantDataFrame(pd.read_sql_query(sql, connection, params=_normalize_sql_params(params)))


def inspect_source_availability(
    source_name: str | None = None,
    relative_db_path: str | Path = "db/sub_db.sqlite",
) -> pd.DataFrame:
    db_path = _sqlite_path(relative_db_path)
    uri = f"file:{db_path}?mode=ro"
    rows: list[dict[str, Any]] = []
    with sqlite3.connect(uri, uri=True) as connection:
        sqlite_objects = connection.execute(
            "select name, type from sqlite_master where type in ('table', 'view') order by name"
        ).fetchall()
        for name, kind in sqlite_objects:
            columns = [
                str(column[1])
                for column in connection.execute(f"pragma table_info({quote_identifier(str(name))})").fetchall()
            ]
            row_count: int | None
            try:
                row_count = int(connection.execute(f"select count(*) from {quote_identifier(str(name))}").fetchone()[0])
            except sqlite3.Error:
                row_count = None
            rows.append(
                {
                    "source_kind": f"sqlite_{kind}",
                    "name": str(name),
                    "table_hint": "",
                    "doc_path": "",
                    "row_count": row_count,
                    "columns": ", ".join(columns),
                }
            )

        if _sqlite_has_table(connection, "_doc_files"):
            doc_rows = connection.execute(
                """
                select doc_path, table_hint, line_count, section_count, paragraph_count
                from _doc_files
                order by doc_path
                """
            ).fetchall()
            for doc_path, table_hint, line_count, section_count, paragraph_count in doc_rows:
                rows.append(
                    {
                        "source_kind": "document_source",
                        "name": str(table_hint or doc_path or ""),
                        "table_hint": str(table_hint or ""),
                        "doc_path": str(doc_path or ""),
                        "row_count": None,
                        "columns": (
                            f"lines={line_count}, sections={section_count}, paragraphs={paragraph_count}; "
                            "use _doc_records/_doc_key_values/_doc_numbers"
                        ),
                    }
                )

    catalog = pd.DataFrame(
        rows,
        columns=["source_kind", "name", "table_hint", "doc_path", "row_count", "columns"],
    )
    if source_name is None or not str(source_name).strip() or catalog.empty:
        return catalog

    needle = _normalize_source_lookup_text(source_name)
    match_mask = catalog.apply(
        lambda row: (
            needle
            in _normalize_source_lookup_text(
                " ".join(
                    [
                        str(row.get("name") or ""),
                        str(row.get("table_hint") or ""),
                        str(row.get("doc_path") or ""),
                    ]
                )
            )
        ),
        axis=1,
    )
    return catalog[match_mask].reset_index(drop=True)


def reconstruct_doc_field_vector(
    doc_path: str,
    target_terms: Sequence[str],
    relative_db_path: str | Path = "db/sub_db.sqlite",
    *,
    output_column: str = "value",
    prefer: str = "number",
    include_evidence: bool = False,
) -> pd.DataFrame:
    records = bundle_doc_records_by_key(doc_path, relative_db_path)
    base_columns = ["record_key", "source_order", output_column]
    evidence_columns = ["confidence", "target_score", "evidence"] if include_evidence else []
    if records.empty:
        return pd.DataFrame(columns=base_columns + evidence_columns)

    candidates = (
        extract_doc_label_value_candidates(records, target_terms, relative_db_path)
        if prefer == "label"
        else extract_doc_number_candidates(records, target_terms, relative_db_path)
    )
    if candidates.empty:
        result = records[["record_key", "source_order"]].copy()
        result[output_column] = ""
        if include_evidence:
            result["confidence"] = ""
            result["target_score"] = ""
            result["evidence"] = ""
        return result[base_columns + evidence_columns]

    value_column = "numeric_value" if "numeric_value" in candidates.columns else "value"
    sort_columns = [
        column
        for column in [
            "record_key",
            "confidence",
            "binding_score",
            "target_score",
            "finality_score",
            "source_order",
            "paragraph_id",
        ]
        if column in candidates.columns
    ]
    ascending_by_column = {
        "record_key": True,
        "confidence": False,
        "binding_score": False,
        "target_score": False,
        "finality_score": False,
        "source_order": True,
        "paragraph_id": True,
    }
    ascending = [ascending_by_column.get(column, True) for column in sort_columns]
    if sort_columns:
        selected = candidates.sort_values(sort_columns, ascending=ascending, kind="stable")
    else:
        selected = candidates.copy()
    selected = selected.drop_duplicates(subset=["record_key"], keep="first").copy()
    selected[output_column] = selected[value_column].map(_format_source_cell)

    keep_columns = ["record_key", output_column]
    if include_evidence:
        for column in ["confidence", "target_score", "evidence"]:
            if column not in selected.columns:
                selected[column] = ""
        keep_columns.extend(["confidence", "target_score", "evidence"])

    result = records[["record_key", "source_order"]].merge(selected[keep_columns], on="record_key", how="left")
    result[output_column] = result[output_column].fillna("")
    if include_evidence:
        for column in ["confidence", "target_score", "evidence"]:
            result[column] = result[column].fillna("")
    return result[base_columns + evidence_columns]


class CaseTolerantDataFrame(pd.DataFrame):
    @property
    def _constructor(self) -> type[CaseTolerantDataFrame]:
        return CaseTolerantDataFrame

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(_resolve_column_key(self.columns, key))


def _resolve_column_key(columns: pd.Index, key: Any) -> Any:
    if isinstance(key, str):
        return _resolve_single_column_key(columns, key)
    if isinstance(key, list) and all(isinstance(item, str) for item in key):
        return [_resolve_single_column_key(columns, item) for item in key]
    if isinstance(key, tuple) and key not in columns and all(isinstance(item, str) for item in key):
        return tuple(_resolve_single_column_key(columns, item) for item in key)
    if isinstance(key, pd.Index) and all(isinstance(item, str) for item in key.tolist()):
        return pd.Index([_resolve_single_column_key(columns, item) for item in key], name=key.name)
    return key


def _resolve_single_column_key(columns: pd.Index, key: str) -> str:
    if key in columns:
        return key
    return _case_tolerant_column_aliases(columns).get(_normalize_column_lookup_key(key), key)


def _case_tolerant_column_aliases(columns: pd.Index) -> dict[str, str]:
    aliases: dict[str, str] = {}
    ambiguous: set[str] = set()
    for column in columns:
        if not isinstance(column, str):
            continue
        normalized = _normalize_column_lookup_key(column)
        if not normalized:
            continue
        if normalized in aliases and aliases[normalized] != column:
            ambiguous.add(normalized)
            continue
        aliases[normalized] = column
    for normalized in ambiguous:
        aliases.pop(normalized, None)
    return aliases


def _normalize_column_lookup_key(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _normalize_source_lookup_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


def _format_source_cell(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_doc_records(
    doc_path: str,
    relative_db_path: str | Path = "db/sub_db.sqlite",
) -> pd.DataFrame:
    db_path = _sqlite_path(relative_db_path)
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        if _sqlite_has_table(connection, "_doc_records"):
            return pd.read_sql_query(
                """
                select
                    record_id,
                    paragraph_id,
                    doc_path,
                    source_page,
                    section_title,
                    start_line,
                    end_line,
                    record_label,
                    record_key as source_record_key,
                    numbers_json,
                    text
                from _doc_records
                where doc_path = ?
                order by paragraph_id, record_id
                """,
                connection,
                params=[doc_path],
            )
        if _sqlite_has_table(connection, "_doc_paragraphs"):
            return pd.read_sql_query(
                """
                select
                    null as record_id,
                    paragraph_id,
                    doc_path,
                    source_page,
                    section_title,
                    start_line,
                    end_line,
                    null as record_label,
                    null as source_record_key,
                    null as numbers_json,
                    text
                from _doc_paragraphs
                where doc_path = ?
                order by paragraph_id
                """,
                connection,
                params=[doc_path],
            )
    return pd.DataFrame()


def extract_document_record_keys(text: str, key_patterns: Sequence[str] | None = None) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for _, key in _extract_document_record_key_mentions(text, key_patterns):
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def infer_document_record_key_candidates(
    doc_path: str,
    relative_db_path: str | Path = "db/sub_db.sqlite",
) -> pd.DataFrame:
    number_mentions = _read_doc_number_mentions(doc_path, relative_db_path)
    return _record_key_candidates_from_number_mentions(number_mentions)


def bundle_doc_records_by_key(
    doc_path: str,
    relative_db_path: str | Path = "db/sub_db.sqlite",
    key_patterns: Sequence[str] | None = None,
    include_unkeyed: bool = False,
    infer_keys: bool = True,
) -> pd.DataFrame:
    records = read_doc_records(doc_path, relative_db_path)
    inferred_keys_by_paragraph = _inferred_record_keys_by_paragraph(doc_path, relative_db_path) if infer_keys else {}
    groups: dict[str, dict[str, Any]] = {}
    for source_order, row in enumerate(records.to_dict("records"), start=1):
        text = str(row.get("text") or "")
        if _is_generated_document_metadata_text(text):
            continue
        keys = [key for _, key in _extract_document_record_key_mentions(text, key_patterns)[:1]]
        paragraph_id = _coerce_int(row.get("paragraph_id"))
        for inferred_key in inferred_keys_by_paragraph.get(paragraph_id, []):
            if inferred_key not in keys:
                keys.append(inferred_key)
        if not keys and include_unkeyed:
            keys = [f"paragraph:{paragraph_id}"]
        for key in keys:
            group = groups.setdefault(
                key,
                {
                    "record_key": key,
                    "doc_path": row.get("doc_path"),
                    "source_order": source_order,
                    "record_ids": [],
                    "paragraph_ids": [],
                    "source_record_keys": [],
                    "section_titles": [],
                    "source_pages": [],
                    "texts": [],
                },
            )
            group["source_order"] = min(int(group["source_order"]), source_order)
            _append_unique(group["record_ids"], row.get("record_id"))
            _append_unique(group["paragraph_ids"], row.get("paragraph_id"))
            _append_unique(group["source_record_keys"], row.get("source_record_key"))
            _append_unique(group["section_titles"], row.get("section_title"))
            _append_unique(group["source_pages"], row.get("source_page"))
            if text and text not in group["texts"]:
                group["texts"].append(text)

    bundled_rows: list[dict[str, Any]] = []
    for group in sorted(groups.values(), key=lambda item: (int(item["source_order"]), str(item["record_key"]))):
        texts = [str(value) for value in group["texts"] if str(value).strip()]
        bundled_rows.append(
            {
                "record_key": group["record_key"],
                "doc_path": group.get("doc_path"),
                "source_order": group["source_order"],
                "paragraph_count": len(group["paragraph_ids"]),
                "record_ids": "|".join(str(value) for value in group["record_ids"]),
                "paragraph_ids": "|".join(str(value) for value in group["paragraph_ids"]),
                "source_record_keys": "|".join(str(value) for value in group["source_record_keys"]),
                "section_titles": "|".join(str(value) for value in group["section_titles"]),
                "source_pages": "|".join(str(value) for value in group["source_pages"]),
                "text": "\n\n".join(texts),
            }
        )
    return pd.DataFrame(bundled_rows)


def normalize_doc_quote_chars(text: str) -> str:
    return str(text).translate(_QUOTE_TRANSLATION)


def extract_doc_label_value_candidates(
    records_or_doc_path: pd.DataFrame | str,
    target_terms: Sequence[str] | None = None,
    relative_db_path: str | Path = "db/sub_db.sqlite",
    *,
    text_column: str = "text",
    key_column: str = "record_key",
    context_chars: int = 36,
    max_value_chars: int = 120,
) -> pd.DataFrame:
    records = (
        bundle_doc_records_by_key(records_or_doc_path, relative_db_path)
        if isinstance(records_or_doc_path, str)
        else records_or_doc_path
    )
    columns = [
        "record_key",
        "source_order",
        "value",
        "label_phrase",
        "evidence",
        "left_context",
        "right_context",
        "quote_open",
        "quote_close",
        "start_char",
        "end_char",
        "label_record_count",
        "label_mention_count",
        "target_score",
        "confidence",
    ]
    if records.empty or text_column not in records.columns:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for source_order, record in enumerate(records.to_dict("records"), start=1):
        text = str(record.get(text_column) or "")
        record_key = record.get(key_column) if key_column in record else record.get("record_key")
        if not text:
            continue
        for span in _iter_quoted_spans(text, max_value_chars=max_value_chars):
            value = _clean_quoted_value(span["value"])
            if not value:
                continue
            label_phrase = _quoted_label_phrase(
                text,
                int(span["start"]),
                int(span["end"]),
                context_chars=context_chars,
            )
            left_context = text[max(0, int(span["start"]) - context_chars) : int(span["start"])]
            right_context = text[int(span["end"]) : int(span["end"]) + context_chars]
            rows.append(
                {
                    "record_key": record_key,
                    "source_order": record.get("source_order", source_order),
                    "value": value,
                    "label_phrase": label_phrase,
                    "evidence": (left_context + text[int(span["start"]) : int(span["end"])] + right_context).strip(),
                    "left_context": left_context.strip(),
                    "right_context": right_context.strip(),
                    "quote_open": span["open"],
                    "quote_close": span["close"],
                    "start_char": span["start"],
                    "end_char": span["end"],
                }
            )

    if not rows:
        return pd.DataFrame(columns=columns)

    candidates = pd.DataFrame(rows)
    candidates["_label_signature"] = candidates["label_phrase"].map(_label_signature)
    label_stats = (
        candidates.groupby("_label_signature", dropna=False)
        .agg(
            label_record_count=("record_key", "nunique"),
            label_mention_count=("value", "size"),
        )
        .reset_index()
    )
    candidates = candidates.merge(label_stats, on="_label_signature", how="left")
    total_records = max(1, int(records[key_column].nunique()) if key_column in records.columns else len(records))
    candidates["target_score"] = candidates.apply(
        lambda row: _target_term_score(
            str(row["label_phrase"]),
            target_terms,
        ),
        axis=1,
    )
    candidates["confidence"] = candidates.apply(
        lambda row: _label_value_confidence(row, total_records=total_records),
        axis=1,
    )
    candidates = candidates.sort_values(
        ["confidence", "target_score", "label_record_count", "source_order", "start_char"],
        ascending=[False, False, False, True, True],
        kind="stable",
    ).drop_duplicates(subset=["record_key", "value", "_label_signature"], keep="first")
    return candidates[columns].reset_index(drop=True)


def extract_doc_number_candidates(
    records_or_doc_path: pd.DataFrame | str,
    target_terms: Sequence[str] | None = None,
    relative_db_path: str | Path = "db/sub_db.sqlite",
    *,
    context_chars: int = 80,
) -> pd.DataFrame:
    records = (
        bundle_doc_records_by_key(records_or_doc_path, relative_db_path)
        if isinstance(records_or_doc_path, str)
        else records_or_doc_path
    )
    doc_path = _single_doc_path_for_records(records_or_doc_path, records)
    columns = [
        "record_key",
        "source_order",
        "paragraph_id",
        "number_mention_id",
        "raw_value",
        "numeric_value",
        "unit",
        "target_score",
        "binding_score",
        "finality_score",
        "id_like_score",
        "confidence",
        "years",
        "evidence",
        "left_context",
        "right_context",
        "section_title",
    ]
    if records.empty or not doc_path:
        return pd.DataFrame(columns=columns)

    numbers = _read_doc_number_mentions(doc_path, relative_db_path)
    if numbers.empty:
        return pd.DataFrame(columns=columns)

    paragraph_text = _read_doc_paragraph_text(doc_path, relative_db_path)
    paragraph_to_record = _paragraph_to_record_index(records)
    rows: list[dict[str, Any]] = []
    for number in numbers.to_dict("records"):
        paragraph_id = _coerce_int(number.get("paragraph_id"))
        record_info = paragraph_to_record.get(paragraph_id, {})
        paragraph = paragraph_text.get(paragraph_id, "")
        left = str(number.get("left_context") or "")
        right = str(number.get("right_context") or "")
        context = f"{left} {str(number.get('raw_value') or '')} {right}"
        evidence = _number_evidence(paragraph, number, context_chars=context_chars) or context.strip()
        record_key = record_info.get("record_key")
        target_score = max(
            _target_term_score(context, target_terms),
            _target_term_score(evidence, target_terms),
            _target_term_score(str(number.get("section_title") or ""), target_terms),
        )
        binding_score = _target_binding_score(left, right, target_terms)
        finality_score = _finality_score(context, evidence)
        id_like_score = _id_like_number_score(number, record_key=record_key, evidence=evidence)
        confidence = round(
            max(
                0.0, min(1.0, 0.45 * binding_score + 0.3 * target_score + 0.15 * finality_score - 0.35 * id_like_score)
            ),
            4,
        )
        rows.append(
            {
                "record_key": record_key,
                "source_order": record_info.get("source_order"),
                "paragraph_id": paragraph_id,
                "number_mention_id": number.get("number_mention_id"),
                "raw_value": number.get("raw_value"),
                "numeric_value": number.get("numeric_value"),
                "unit": number.get("unit"),
                "target_score": round(target_score, 4),
                "binding_score": binding_score,
                "finality_score": finality_score,
                "id_like_score": id_like_score,
                "confidence": confidence,
                "years": "|".join(_extract_years(f"{paragraph} {context}")),
                "evidence": evidence,
                "left_context": left.strip(),
                "right_context": right.strip(),
                "section_title": number.get("section_title"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(
            ["confidence", "target_score", "finality_score", "source_order", "paragraph_id", "number_mention_id"],
            ascending=[False, False, False, True, True, True],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def _sqlite_path(db_path: str | Path) -> Path:
    paths = load_paths()
    path = Path(db_path)
    if not path.is_absolute():
        return paths.context_path(path)

    root = paths.context.resolve()
    resolved = path.resolve()
    if root != resolved and root not in resolved.parents:
        raise ValueError(f"SQLite database path must be under CONTEXT_DIR: {db_path}")
    return resolved


def _normalize_sql_params(
    params: Sequence[Any] | Mapping[str, Any] | None,
) -> list[Any] | Mapping[str, Any] | None:
    if params is None:
        return None
    if isinstance(params, Mapping):
        return cast("Mapping[str, Any]", {key: _normalize_sql_value(value) for key, value in params.items()})
    return [_normalize_sql_value(value) for value in params]


def _normalize_sql_value(value: Any) -> Any:
    if value is pd.NA:
        return None
    module = type(value).__module__
    if module.startswith("numpy"):
        return value.item()
    return value


def _required_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set")
    return Path(value)


def _safe_child(base: Path, relative_path: str | Path, *, label: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError(f"{label} child path must be relative: {relative_path}")
    root = base.resolve()
    path = (root / relative).resolve()
    if root != path and root not in path.parents:
        raise ValueError(f"{label} child path escapes base directory: {relative_path}")
    return path


_DEFAULT_RECORD_KEY_PATTERNS = (
    r"(?:记录|紀錄|纪录)\s*[#编号號：:]*\s*([A-Za-z0-9][A-Za-z0-9_./-]*)",
    r"(?:条目|條目)\s*[#编号號：:]*\s*([A-Za-z0-9][A-Za-z0-9_./-]*)",
    r"(?:档案|檔案)\s*[#编号號：:]*\s*([A-Za-z0-9][A-Za-z0-9_./-]*)",
    r"(?:战略单元|戰略單元|策略单元|策略單元|单元|單元)\s*[#编号號：:]*\s*([A-Za-z0-9][A-Za-z0-9_./-]*)",
    r"(?:record|archive|file|unit|item)\s*(?:#|id\b|identifier\b|code\b|number\b|no\.?|:|-)\s*([A-Za-z0-9][A-Za-z0-9_./-]*)",
    r"(?:record|archive|file|unit|item)\s+(?:registered|identified)\s+as\s+(\d+)",
    r"(?:record|archive|file|unit|item)\s+(?:under|as)\s+(\d+)",
)

_QUOTE_PAIRS = {
    '"': '"',
    "'": "'",
    "“": "”",
    "‘": "’",
    "「": "」",
    "『": "』",
    "《": "》",
    "〈": "〉",
    "‹": "›",
    "«": "»",
}
_QUOTE_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
        "《": '"',
        "》": '"',
        "〈": '"',
        "〉": '"',
        "‹": '"',
        "›": '"',
        "«": '"',
        "»": '"',
        "‘": "'",
        "’": "'",
    }
)
_LABEL_HINT_PATTERN = re.compile(
    r"(?:简称|簡稱|全称|全稱|名称|名稱|通称|通稱|代码|代碼|编码|編碼|标识|標識|"
    r"ticker|symbol|code|name|label|abbr|abbreviation|short\s+name)",
    flags=re.IGNORECASE,
)
_LABEL_BOUNDARY_PATTERN = re.compile(r"[\n。；;，,、：:（）()\[\]{}]+")


def _iter_quoted_spans(text: str, *, max_value_chars: int) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    index = 0
    text_len = len(text)
    while index < text_len:
        char = text[index]
        close = _QUOTE_PAIRS.get(char)
        if close is None:
            index += 1
            continue
        end = text.find(close, index + 1)
        if end < 0 or end == index + 1:
            index += 1
            continue
        value = text[index + 1 : end]
        if len(value) <= max_value_chars and _quoted_value_has_signal(value):
            spans.append(
                {
                    "start": index,
                    "end": end + 1,
                    "value": value,
                    "open": char,
                    "close": close,
                }
            )
        index = end + 1
    return spans


def _clean_quoted_value(value: str) -> str:
    text = " ".join(str(value).split()).strip(" \t\r\n:：,，;；.。")
    if not text:
        return ""
    if len(text) > 1 and text[0] in _QUOTE_PAIRS and text[-1] == _QUOTE_PAIRS[text[0]]:
        return _clean_quoted_value(text[1:-1])
    return text


def _quoted_value_has_signal(value: str) -> bool:
    text = str(value).strip()
    if not text:
        return False
    if _LABEL_BOUNDARY_PATTERN.search(text):
        return False
    return bool(re.search(r"[\w\u3400-\u9fff]", text))


def _quoted_label_phrase(text: str, start: int, end: int, *, context_chars: int) -> str:
    left = text[max(0, start - context_chars) : start]
    right = text[end : end + context_chars]
    left_phrase = _left_label_phrase(left)
    right_phrase = _right_label_phrase(right)
    if (
        left_phrase
        and right_phrase
        and _LABEL_HINT_PATTERN.search(right_phrase)
        and not _LABEL_HINT_PATTERN.search(left_phrase)
    ):
        return right_phrase
    if (
        left_phrase
        and right_phrase
        and _LABEL_HINT_PATTERN.search(left_phrase)
        and _LABEL_HINT_PATTERN.search(right_phrase)
    ):
        return f"{left_phrase}...{right_phrase}"
    if left_phrase:
        return left_phrase
    return right_phrase


def _left_label_phrase(text: str) -> str:
    segment = _tail_segment(text)
    segment = re.sub(r"(?:被)?(?:记录|記錄|标识|標識)?(?:为|為|是|即|叫做)\s*$", "", segment)
    segment = re.sub(r"(?:以|为|為)\s*$", "", segment)
    return _clean_label_phrase(segment)


def _right_label_phrase(text: str) -> str:
    if re.match(r"^\s*[\n。；;]", text):
        return ""
    segment = _head_segment(text)
    match = re.search(r"(?:的)?[^。；;，,、]{0,16}?" + _LABEL_HINT_PATTERN.pattern, segment, flags=re.IGNORECASE)
    if match:
        return _clean_label_phrase(match.group(0))
    return ""


def _tail_segment(text: str) -> str:
    parts = [part for part in _LABEL_BOUNDARY_PATTERN.split(text) if part.strip()]
    return parts[-1].strip() if parts else ""


def _head_segment(text: str) -> str:
    parts = [part for part in _LABEL_BOUNDARY_PATTERN.split(text) if part.strip()]
    return parts[0].strip() if parts else ""


def _clean_label_phrase(text: str) -> str:
    phrase = " ".join(str(text).split()).strip(" \t\r\n:：,，;；.。的")
    phrase = re.sub(r"^(?:其|该|該|此|这个|這個|本|在|而|并|並|同时|同時|以及|和)", "", phrase)
    phrase = re.sub(r"^(?:基金|产品|產品|工具|组合|組合|投资组合|投資組合)(?:的)?", "", phrase)
    phrase = phrase.strip(" \t\r\n:：,，;；.。的")
    if len(phrase) > 28:
        phrase = phrase[-28:].strip(" \t\r\n:：,，;；.。的")
    return phrase


def _label_signature(value: Any) -> str:
    text = normalize_doc_quote_chars(str(value or "")).casefold()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^\w\u3400-\u9fff]+", "", text)
    return text or "_quoted"


def _target_term_score(text: str, target_terms: Sequence[str] | None) -> float:
    if not target_terms:
        return 0.0
    haystack = normalize_doc_quote_chars(text).casefold()
    best = 0.0
    for term in target_terms:
        needle = normalize_doc_quote_chars(str(term)).casefold().strip()
        if not needle:
            continue
        if needle in haystack:
            best = max(best, 1.0)
            continue
        chunks = _term_chunks(needle)
        if chunks:
            scores = [len(chunk) / max(len(needle), 1) for chunk in chunks if chunk in haystack]
            if scores:
                best = max(best, max(scores))
    return round(best, 4)


def _target_binding_score(left_context: str, right_context: str, target_terms: Sequence[str] | None) -> float:
    if not target_terms:
        return 0.0
    left = normalize_doc_quote_chars(str(left_context or "")).casefold()
    right = normalize_doc_quote_chars(str(right_context or "")).casefold()
    best = 0.0
    for term in target_terms:
        needle = normalize_doc_quote_chars(str(term)).casefold().strip()
        if not needle:
            continue
        best = max(best, _one_side_binding_score(left, needle, from_left=True))
        best = max(best, _one_side_binding_score(right, needle, from_left=False))
    return round(best, 4)


def _one_side_binding_score(context: str, needle: str, *, from_left: bool) -> float:
    index = context.rfind(needle) if from_left else context.find(needle)
    if index < 0:
        return 0.0
    distance = len(context) - (index + len(needle)) if from_left else index
    if distance <= 12:
        return 1.0
    if distance <= 36:
        return 0.8
    if distance <= 80:
        return 0.45
    return 0.2


def _term_chunks(term: str) -> list[str]:
    chunks: list[str] = []
    for size in range(min(4, len(term)), 1, -1):
        for start in range(0, len(term) - size + 1):
            chunk = term[start : start + size]
            if re.search(r"[\w\u3400-\u9fff]", chunk):
                chunks.append(chunk)
    return chunks


def _label_value_confidence(row: pd.Series, *, total_records: int) -> float:
    label_text = str(row.get("label_phrase") or "")
    value = str(row.get("value") or "")
    stability = min(1.0, float(row.get("label_record_count") or 0) / max(total_records, 1))
    target = float(row.get("target_score") or 0.0)
    label_hint = 1.0 if _LABEL_HINT_PATTERN.search(label_text) else 0.0
    shape = 1.0 if _candidate_value_shape_ok(value) else 0.0
    numeric_penalty = 0.25 if re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", value) else 0.0
    confidence = 0.35 * target + 0.25 * label_hint + 0.2 * stability + 0.2 * shape - numeric_penalty
    return round(max(0.0, min(1.0, confidence)), 4)


def _candidate_value_shape_ok(value: str) -> bool:
    text = str(value).strip()
    if not text or len(text) > 80:
        return False
    return not bool(re.search(r"[\n。；;]", text))


def _extract_document_record_key_mentions(
    text: str,
    key_patterns: Sequence[str] | None = None,
) -> list[tuple[int, str]]:
    patterns = key_patterns or _DEFAULT_RECORD_KEY_PATTERNS
    mentions: list[tuple[int, str]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            key = str(match.group(1)).strip()
            if _looks_like_record_key_mention(key):
                mentions.append((match.start(), key))
    return sorted(mentions, key=lambda item: item[0])


def _read_doc_number_mentions(
    doc_path: str,
    relative_db_path: str | Path,
) -> pd.DataFrame:
    db_path = _sqlite_path(relative_db_path)
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        if not _sqlite_has_table(connection, "_doc_numbers"):
            return pd.DataFrame()
        return pd.read_sql_query(
            """
            select
                number_mention_id,
                paragraph_id,
                doc_path,
                source_page,
                section_title,
                raw_value,
                numeric_value,
                unit,
                start_char,
                end_char,
                left_context,
                right_context
            from _doc_numbers
            where doc_path = ?
            order by paragraph_id, start_char, number_mention_id
            """,
            connection,
            params=[doc_path],
        )


def _single_doc_path_for_records(records_or_doc_path: pd.DataFrame | str, records: pd.DataFrame) -> str:
    if isinstance(records_or_doc_path, str):
        return records_or_doc_path
    for column in ["doc_path", "source_doc_path"]:
        if column in records.columns:
            values = [str(value) for value in records[column].dropna().unique().tolist() if str(value).strip()]
            if len(values) == 1:
                return values[0]
    return ""


def _read_doc_paragraph_text(
    doc_path: str,
    relative_db_path: str | Path,
) -> dict[int | None, str]:
    db_path = _sqlite_path(relative_db_path)
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        if not _sqlite_has_table(connection, "_doc_paragraphs"):
            return {}
        rows = pd.read_sql_query(
            """
            select paragraph_id, text
            from _doc_paragraphs
            where doc_path = ?
            order by paragraph_id
            """,
            connection,
            params=[doc_path],
        )
    return {_coerce_int(row.get("paragraph_id")): str(row.get("text") or "") for row in rows.to_dict("records")}


def _paragraph_to_record_index(records: pd.DataFrame) -> dict[int | None, dict[str, Any]]:
    index: dict[int | None, dict[str, Any]] = {}
    if records.empty or "paragraph_ids" not in records.columns:
        return index
    for source_order, record in enumerate(records.to_dict("records"), start=1):
        for paragraph_id in _split_pipe_ints(record.get("paragraph_ids")):
            index[paragraph_id] = {
                "record_key": record.get("record_key"),
                "source_order": record.get("source_order", source_order),
            }
    return index


def _split_pipe_ints(value: Any) -> list[int]:
    values: list[int] = []
    for part in str(value or "").split("|"):
        item = _coerce_int(part.strip())
        if item is not None:
            values.append(item)
    return values


def _number_evidence(row_text: str, number: Mapping[str, Any], *, context_chars: int) -> str:
    text = str(row_text or "")
    start = _coerce_int(number.get("start_char"))
    end = _coerce_int(number.get("end_char"))
    if not text or start is None or end is None:
        return ""
    left = max(0, start - context_chars)
    right = min(len(text), end + context_chars)
    return " ".join(text[left:right].split())


def _finality_score(context: str, evidence: str) -> float:
    text = f"{context} {evidence}".casefold()
    if re.search(r"最终|核实|确认|校准|修正|审计|final|confirmed|verified|revised|corrected|audited", text):
        return 1.0
    if re.search(r"初步|暂定|误记|preliminary|initial|tentative|mistaken", text):
        return 0.0
    return 0.4


def _id_like_number_score(number: Mapping[str, Any], *, record_key: Any, evidence: str) -> float:
    raw_value = str(number.get("raw_value") or "").replace(",", "").strip()
    normalized_key = _normalize_record_key_candidate(record_key)
    normalized_raw = _normalize_record_key_candidate(raw_value)
    text = str(evidence or "").casefold()
    if normalized_key and normalized_raw == normalized_key:
        return 1.0
    if (
        re.search(r"\b(?:id|identifier|code|record|unit)\b|识别码|编号|代码|记录|单元", text)
        and not str(number.get("unit") or "").strip()
    ):
        return 0.8
    return 0.0


def _extract_years(text: str) -> list[str]:
    seen: set[str] = set()
    years: list[str] = []
    for match in re.finditer(r"(?<!\d)((?:19|20)\d{2})(?!\d)", str(text or "")):
        year = match.group(1)
        if year not in seen:
            seen.add(year)
            years.append(year)
    return years


def _record_key_candidates_from_number_mentions(number_mentions: pd.DataFrame) -> pd.DataFrame:
    first_number_candidates = _first_number_record_key_candidates(number_mentions)
    section_seed_candidates = _section_seed_record_key_candidates(number_mentions)
    all_number_candidates = _cross_section_number_record_key_candidates(number_mentions)
    candidate_frames = [
        frame for frame in [first_number_candidates, section_seed_candidates, all_number_candidates] if not frame.empty
    ]
    if not candidate_frames:
        return first_number_candidates
    return (
        pd.concat(candidate_frames, ignore_index=True)
        .drop_duplicates(subset=["record_key"], keep="first")
        .sort_values(["first_paragraph_id", "first_mention_id", "record_key"], kind="stable")
        .reset_index(drop=True)
    )


def _first_number_record_key_candidates(number_mentions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "record_key",
        "mention_count",
        "paragraph_count",
        "section_count",
        "first_paragraph_id",
        "first_mention_id",
        "sample_context",
        "score",
    ]
    if number_mentions.empty:
        return pd.DataFrame(columns=columns)

    mentions = number_mentions.copy()
    mentions["record_key"] = mentions["raw_value"].map(_normalize_record_key_candidate)
    mentions = mentions[mentions["record_key"].notna()].copy()
    mentions = mentions[~mentions.apply(_is_date_like_number_mention, axis=1)].copy()
    if mentions.empty:
        return pd.DataFrame(columns=columns)

    mentions = _first_number_mention_per_paragraph(mentions)
    mentions["_section_text"] = mentions["section_title"].fillna("").astype(str).str.strip()
    mentions["_context"] = (
        mentions["left_context"].fillna("").astype(str).str[-24:]
        + "#"
        + mentions["right_context"].fillna("").astype(str).str[:24]
    )

    grouped_rows: list[dict[str, Any]] = []
    for record_key, group in mentions.groupby("record_key", sort=False):
        paragraph_ids = {value for value in group["paragraph_id"].map(_coerce_int) if value is not None}
        section_titles = {value for value in group["_section_text"] if value}
        first_paragraph_id = min(paragraph_ids) if paragraph_ids else None
        first_mention_id = group["number_mention_id"].map(_coerce_int).dropna()
        sample_context = str(group["_context"].iloc[0]).strip()
        paragraph_count = len(paragraph_ids)
        section_count = len(section_titles)
        mention_count = int(len(group))
        score = paragraph_count * 4 + section_count * 3 + min(mention_count, paragraph_count * 2)
        grouped_rows.append(
            {
                "record_key": str(record_key),
                "mention_count": mention_count,
                "paragraph_count": paragraph_count,
                "section_count": section_count,
                "first_paragraph_id": first_paragraph_id,
                "first_mention_id": int(first_mention_id.min()) if not first_mention_id.empty else None,
                "sample_context": sample_context,
                "score": score,
            }
        )

    candidates = pd.DataFrame(grouped_rows, columns=columns)
    total_paragraphs = max(1, int(mentions["paragraph_id"].nunique()))
    max_key_paragraphs = max(12, int(total_paragraphs * 0.15))
    candidates = candidates[
        (candidates["paragraph_count"] >= 2)
        & (candidates["paragraph_count"] <= max_key_paragraphs)
        & ((candidates["section_count"] >= 2) | (candidates["paragraph_count"] >= 3))
    ].copy()
    if candidates.empty:
        return pd.DataFrame(columns=columns)
    candidates = candidates.sort_values(
        ["first_paragraph_id", "first_mention_id", "record_key"],
        kind="stable",
    ).reset_index(drop=True)
    return candidates


def _section_seed_record_key_candidates(number_mentions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "record_key",
        "mention_count",
        "paragraph_count",
        "section_count",
        "first_paragraph_id",
        "first_mention_id",
        "sample_context",
        "score",
    ]
    if number_mentions.empty:
        return pd.DataFrame(columns=columns)

    mentions = number_mentions.copy()
    mentions["record_key"] = mentions["raw_value"].map(_normalize_record_key_candidate)
    mentions = mentions[mentions["record_key"].notna()].copy()
    mentions = mentions[~mentions.apply(_is_date_like_number_mention, axis=1)].copy()
    if mentions.empty:
        return pd.DataFrame(columns=columns)

    mentions["_section_text"] = mentions["section_title"].fillna("").astype(str).str.strip()
    first_mentions = _first_number_mention_per_paragraph(mentions)
    if first_mentions.empty:
        return pd.DataFrame(columns=columns)

    section_profile = (
        first_mentions.groupby("_section_text", sort=False)
        .agg(row_count=("paragraph_id", "size"), first_paragraph_id=("paragraph_id", "min"))
        .reset_index()
    )
    broad_sections = section_profile[section_profile["row_count"] >= 20].copy()
    if len(broad_sections) < 3:
        return pd.DataFrame(columns=columns)
    broad_sections = broad_sections.sort_values("first_paragraph_id", kind="stable")

    grouped_rows: list[dict[str, Any]] = []
    for section_title in broad_sections["_section_text"].tolist():
        section = first_mentions[first_mentions["_section_text"] == section_title].copy()
        unique_count = int(section["record_key"].nunique())
        if unique_count < 20 or unique_count < int(len(section) * 0.6):
            continue
        for _, row in section.drop_duplicates(subset=["record_key"], keep="first").iterrows():
            key = str(row["record_key"])
            context = (
                str(row.get("left_context") or "")[-24:] + "#" + str(row.get("right_context") or "")[:24]
            ).strip()
            grouped_rows.append(
                {
                    "record_key": key,
                    "mention_count": 1,
                    "paragraph_count": 1,
                    "section_count": 1,
                    "first_paragraph_id": _coerce_int(row.get("paragraph_id")),
                    "first_mention_id": _coerce_int(row.get("number_mention_id")),
                    "sample_context": context,
                    "score": 1,
                }
            )
        break

    if not grouped_rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(grouped_rows, columns=columns)
        .sort_values(
            ["first_paragraph_id", "first_mention_id", "record_key"],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def _cross_section_number_record_key_candidates(number_mentions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "record_key",
        "mention_count",
        "paragraph_count",
        "section_count",
        "first_paragraph_id",
        "first_mention_id",
        "sample_context",
        "score",
    ]
    if number_mentions.empty:
        return pd.DataFrame(columns=columns)

    mentions = number_mentions.copy()
    mentions["record_key"] = mentions["raw_value"].map(_normalize_record_key_candidate)
    mentions = mentions[mentions["record_key"].notna()].copy()
    mentions = mentions[~mentions.apply(_is_date_like_number_mention, axis=1)].copy()
    if "unit" in mentions.columns:
        mentions["_unit_text"] = mentions["unit"].fillna("").astype(str).str.strip()
        mentions = mentions[mentions["_unit_text"] == ""].copy()
    if mentions.empty:
        return pd.DataFrame(columns=columns)

    mentions["_section_text"] = mentions["section_title"].fillna("").astype(str).str.strip()
    mentions["_context"] = (
        mentions["left_context"].fillna("").astype(str).str[-24:]
        + "#"
        + mentions["right_context"].fillna("").astype(str).str[:24]
    )

    grouped_rows: list[dict[str, Any]] = []
    for record_key, group in mentions.groupby("record_key", sort=False):
        paragraph_ids = {value for value in group["paragraph_id"].map(_coerce_int) if value is not None}
        section_titles = {value for value in group["_section_text"] if value}
        paragraph_count = len(paragraph_ids)
        section_count = len(section_titles)
        if paragraph_count < 4 or section_count < 4:
            continue
        first_paragraph_id = min(paragraph_ids) if paragraph_ids else None
        first_mention_id = group["number_mention_id"].map(_coerce_int).dropna()
        sample_context = str(group["_context"].iloc[0]).strip()
        score = paragraph_count * 4 + section_count * 6 + min(int(len(group)), paragraph_count * 2)
        grouped_rows.append(
            {
                "record_key": str(record_key),
                "mention_count": int(len(group)),
                "paragraph_count": paragraph_count,
                "section_count": section_count,
                "first_paragraph_id": first_paragraph_id,
                "first_mention_id": int(first_mention_id.min()) if not first_mention_id.empty else None,
                "sample_context": sample_context,
                "score": score,
            }
        )

    candidates = pd.DataFrame(grouped_rows, columns=columns)
    if candidates.empty:
        return pd.DataFrame(columns=columns)
    total_paragraphs = max(1, int(mentions["paragraph_id"].nunique()))
    max_key_paragraphs = max(12, int(total_paragraphs * 0.15))
    candidates = candidates[candidates["paragraph_count"] <= max_key_paragraphs].copy()
    if candidates.empty:
        return pd.DataFrame(columns=columns)
    return candidates.sort_values(
        ["first_paragraph_id", "first_mention_id", "record_key"],
        kind="stable",
    ).reset_index(drop=True)


def _inferred_record_keys_by_paragraph(
    doc_path: str,
    relative_db_path: str | Path,
) -> dict[int | None, list[str]]:
    number_mentions = _read_doc_number_mentions(doc_path, relative_db_path)
    candidates = _record_key_candidates_from_number_mentions(number_mentions)
    if number_mentions.empty or candidates.empty:
        return {}

    candidate_keys = set(candidates["record_key"].astype(str))
    number_mentions = number_mentions.copy()
    number_mentions["record_key"] = number_mentions["raw_value"].map(_normalize_record_key_candidate)
    number_mentions = number_mentions[number_mentions["record_key"].notna()].copy()
    number_mentions = number_mentions[~number_mentions.apply(_is_date_like_number_mention, axis=1)].copy()
    number_mentions = number_mentions[number_mentions["record_key"].isin(candidate_keys)].copy()
    number_mentions = _first_number_mention_per_paragraph(number_mentions)
    keys_by_paragraph: dict[int | None, list[str]] = {}
    for row in number_mentions.to_dict("records"):
        key = _normalize_record_key_candidate(row.get("raw_value"))
        if key not in candidate_keys:
            continue
        paragraph_id = _coerce_int(row.get("paragraph_id"))
        keys = keys_by_paragraph.setdefault(paragraph_id, [])
        if key not in keys:
            keys.append(key)
    return keys_by_paragraph


def _first_number_mention_per_paragraph(number_mentions: pd.DataFrame) -> pd.DataFrame:
    if number_mentions.empty:
        return number_mentions
    return (
        number_mentions.sort_values(
            ["paragraph_id", "start_char", "number_mention_id"],
            kind="stable",
        )
        .drop_duplicates(subset=["paragraph_id"], keep="first")
        .copy()
    )


def _normalize_record_key_candidate(value: Any) -> str | None:
    if value is None or value is pd.NA:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    if re.fullmatch(r"\d+", text):
        return text
    if re.fullmatch(r"\d+\.0+", text):
        return str(int(float(text)))
    return None


def _looks_like_record_key_mention(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    if text.casefold() in {
        "as",
        "is",
        "of",
        "the",
        "this",
        "that",
        "registered",
        "identified",
        "under",
        "with",
        "keeping",
        "keeping.",
    }:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]*", text))


def _is_date_like_number_mention(row: pd.Series) -> bool:
    key = _normalize_record_key_candidate(row.get("raw_value"))
    if key is None or not re.fullmatch(r"(?:19|20)\d{2}", key):
        return False
    left = str(row.get("left_context") or "")
    right = str(row.get("right_context") or "")
    context = f"{left[-32:]}#{right[:32]}".casefold()
    return bool(
        re.search(
            r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
            r"january|february|march|april|june|july|august|september|october|november|december|"
            r"\d{1,2}(?:st|nd|rd|th)?\s*,?\s*#|#\s*年|年\s*#|月|日)",
            context,
        )
    )


def _is_generated_document_metadata_text(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped.startswith("```"):
        return False
    lowered = stripped.casefold()
    return (
        "source_pdf" in lowered
        or "source_video" in lowered
        or "page_count" in lowered
        or "processed_page_count" in lowered
        or "strategy" in lowered
    )


def _coerce_int(value: Any) -> int | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _sqlite_has_table(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        "select 1 from sqlite_master where type = 'table' and name = ? limit 1",
        (table_name,),
    ).fetchone()
    return row is not None


def _append_unique(values: list[Any], value: Any) -> None:
    if value is None or value is pd.NA:
        return
    if isinstance(value, float) and pd.isna(value):
        return
    if value not in values:
        values.append(value)
