from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import pydantic_core
from pydantic_ai.messages import (
    INVALID_JSON_KEY,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)

from ..config.constants import (
    RUN_PYTHON_HISTORY_KEEP_LATEST,
    RUN_TASK_HISTORY_KEEP_LATEST,
    THINKING_HISTORY_KEEP_LATEST,
)


def sanitize_invalid_tool_call_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Make malformed prior tool calls valid before retry requests are sent to OpenAI-compatible providers."""
    sanitized: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            parts: list[ModelResponsePart] = []
            changed = False
            for part in message.parts:
                if isinstance(part, ToolCallPart) and _tool_args_are_malformed_json(part.args):
                    parts.append(
                        replace(
                            part,
                            args={INVALID_JSON_KEY: _summarize_invalid_tool_args(str(part.args))},
                        )
                    )
                    changed = True
                else:
                    parts.append(part)
            sanitized.append(replace(message, parts=parts) if changed else message)
            continue

        if isinstance(message, ModelRequest):
            request_parts: list[ModelRequestPart] = []
            changed = False
            for part in message.parts:
                if isinstance(part, RetryPromptPart):
                    sanitized_part = _sanitize_retry_prompt(part)
                    request_parts.append(sanitized_part)
                    changed = changed or sanitized_part is not part
                else:
                    request_parts.append(part)
            sanitized.append(replace(message, parts=request_parts) if changed else message)
            continue

        sanitized.append(message)
    return sanitized


def compact_commit_return_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Keep only the latest full commit return while preserving commit tool-call arguments."""
    latest_commit_return_id = _latest_commit_return_id(messages)
    if latest_commit_return_id is None:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            compacted.append(message)
            continue

        request_parts: list[ModelRequestPart] = []
        changed = False
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "commit"
                and part.tool_call_id != latest_commit_return_id
            ):
                request_parts.append(replace(part, content="commit 完了"))
                changed = True
                continue
            request_parts.append(part)
        compacted.append(replace(message, parts=request_parts) if changed else message)
    return compacted


def compact_run_python_return_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Keep recent Python results verbatim and compact older tool returns."""
    keep_ids = _latest_tool_return_ids(messages, tool_name="run_python", keep_latest=RUN_PYTHON_HISTORY_KEEP_LATEST)
    if not keep_ids:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            compacted.append(message)
            continue

        request_parts: list[ModelRequestPart] = []
        changed = False
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "run_python"
                and part.tool_call_id not in keep_ids
            ):
                request_parts.append(
                    replace(
                        part,
                        content=(
                            "Older run_python result compacted. Use committed semantic decisions, recent tool "
                            "results, or execution artifacts under OUTPUT_DIR instead of relying on this old raw dump."
                        ),
                    )
                )
                changed = True
                continue
            request_parts.append(part)
        compacted.append(replace(message, parts=request_parts) if changed else message)
    return compacted


def compact_repeated_run_python_loop_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Remove executable code and raw results from repeated-code warning turns."""
    repeated_ids = _repeated_run_python_warning_ids(messages)
    if not repeated_ids:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            parts: list[ModelResponsePart] = []
            changed = False
            for part in message.parts:
                if (
                    isinstance(part, ToolCallPart)
                    and part.tool_name == "run_python"
                    and part.tool_call_id in repeated_ids
                ):
                    parts.append(replace(part, args=_compact_run_python_tool_args(part.args)))
                    changed = True
                    continue
                parts.append(part)
            compacted.append(replace(message, parts=parts) if changed else message)
            continue

        if isinstance(message, ModelRequest):
            request_parts: list[ModelRequestPart] = []
            changed = False
            for part in message.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.tool_name == "run_python"
                    and part.tool_call_id in repeated_ids
                ):
                    request_parts.append(
                        replace(
                            part,
                            content=(
                                "run_python repeated-code warning compacted. The repeated tool call's executable "
                                "code and raw result were removed from history to prevent replaying the same payload. "
                                "Use committed decisions, saved artifacts, or write substantially different code."
                            ),
                        )
                    )
                    changed = True
                    continue
                request_parts.append(part)
            compacted.append(replace(message, parts=request_parts) if changed else message)
            continue

        compacted.append(message)
    return compacted


def compact_repeated_failed_run_python_source_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Compact the failed source execution that caused a repeated-code warning and add a recovery hint."""
    source_summaries = _repeated_failed_run_python_source_summaries(messages)
    if not source_summaries:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            parts: list[ModelResponsePart] = []
            changed = False
            for part in message.parts:
                if (
                    isinstance(part, ToolCallPart)
                    and part.tool_name == "run_python"
                    and part.tool_call_id in source_summaries
                ):
                    parts.append(replace(part, args=_compact_repeated_failed_source_tool_args(part.args)))
                    changed = True
                    continue
                parts.append(part)
            compacted.append(replace(message, parts=parts) if changed else message)
            continue

        if isinstance(message, ModelRequest):
            request_parts: list[ModelRequestPart] = []
            changed = False
            for part in message.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.tool_name == "run_python"
                    and part.tool_call_id in source_summaries
                ):
                    request_parts.append(replace(part, content=source_summaries[part.tool_call_id]))
                    changed = True
                    continue
                request_parts.append(part)
            compacted.append(replace(message, parts=request_parts) if changed else message)
            continue

        compacted.append(message)
    return compacted


def compact_failed_run_python_return_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Compact failed run_python code/results while preserving a short actionable error summary."""
    failed_ids = _failed_run_python_return_summaries(messages)
    if not failed_ids:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            parts: list[ModelResponsePart] = []
            changed = False
            for part in message.parts:
                if (
                    isinstance(part, ToolCallPart)
                    and part.tool_name == "run_python"
                    and part.tool_call_id in failed_ids
                ):
                    parts.append(replace(part, args=_compact_run_python_tool_args(part.args, reason="failed-result")))
                    changed = True
                    continue
                parts.append(part)
            compacted.append(replace(message, parts=parts) if changed else message)
            continue

        if isinstance(message, ModelRequest):
            request_parts: list[ModelRequestPart] = []
            changed = False
            for part in message.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.tool_name == "run_python"
                    and part.tool_call_id in failed_ids
                ):
                    request_parts.append(replace(part, content=failed_ids[part.tool_call_id]))
                    changed = True
                    continue
                request_parts.append(part)
            compacted.append(replace(message, parts=request_parts) if changed else message)
            continue

        compacted.append(message)
    return compacted


def compact_run_task_return_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Keep recent delegated task results verbatim and compact older tool returns."""
    keep_ids = _latest_tool_return_ids(messages, tool_name="run_task", keep_latest=RUN_TASK_HISTORY_KEEP_LATEST)
    if not keep_ids:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            compacted.append(message)
            continue

        request_parts: list[ModelRequestPart] = []
        changed = False
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name == "run_task" and part.tool_call_id not in keep_ids:
                request_parts.append(
                    replace(
                        part,
                        content=(
                            "Older movie-agent run_task result compacted. Use committed semantic decisions or recent "
                            "movie-agent results instead of relying on this old raw summary."
                        ),
                    )
                )
                changed = True
                continue
            request_parts.append(part)
        compacted.append(replace(message, parts=request_parts) if changed else message)
    return compacted


def compact_failed_run_task_return_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Compact failed delegation returns immediately so one bad delegation does not dominate later prompts."""
    compacted: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            compacted.append(message)
            continue

        request_parts: list[ModelRequestPart] = []
        changed = False
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "run_task"
                and _run_task_return_is_closed_failure(str(part.content))
            ):
                request_parts.append(
                    replace(
                        part,
                        content=(
                            "run_task failed and was compacted. Treat this delegation path as closed for this "
                            "attempt. Use direct grep_task/read_task/run_python if available, or commit/finalize from "
                            "the evidence already present. Do not repeat the same or adjacent delegation."
                        ),
                    )
                )
                changed = True
                continue
            request_parts.append(part)
        compacted.append(replace(message, parts=request_parts) if changed else message)
    return compacted


def compact_thinking_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Keep recent reasoning traces and compact older model thinking parts."""
    keep_positions = _latest_response_part_positions(
        messages,
        part_type=ThinkingPart,
        keep_latest=THINKING_HISTORY_KEEP_LATEST,
    )
    if not keep_positions:
        return list(messages)

    compacted: list[ModelMessage] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, ModelResponse):
            compacted.append(message)
            continue

        parts: list[ModelResponsePart] = []
        changed = False
        for part_index, part in enumerate(message.parts):
            if isinstance(part, ThinkingPart) and (message_index, part_index) not in keep_positions:
                parts.append(
                    CompactionPart(
                        content="Older model thinking compacted. Use committed decisions and recent tool results.",
                        id=part.id,
                        provider_name=part.provider_name,
                        provider_details=part.provider_details,
                    )
                )
                changed = True
                continue
            parts.append(part)
        compacted.append(replace(message, parts=parts) if changed else message)
    return compacted


def _run_task_return_is_closed_failure(content: str) -> bool:
    lower = content.casefold()
    markers = (
        "- status: error",
        "error_type",
        "request-limit",
        "request limit",
        "request_limit",
        "token-limit",
        "token limit",
        "token_limit",
        "timeout",
        "timed out",
        "no useful findings",
        "no-useful-findings",
        "no_useful_findings",
    )
    return any(marker in lower for marker in markers)


def _repeated_run_python_warning_ids(messages: Sequence[ModelMessage]) -> set[str]:
    ids: set[str] = set()
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and part.tool_name == "run_python"
                and _run_python_return_is_repeated_warning(str(part.content))
            ):
                ids.add(part.tool_call_id)
    return ids


def _run_python_return_is_repeated_warning(content: str) -> bool:
    lower = content.casefold()
    return (
        "- status: warning" in lower
        and "consecutive run_python call with identical code" in lower
        and "different code" in lower
    )


def _repeated_failed_run_python_source_summaries(messages: Sequence[ModelMessage]) -> dict[str, str]:
    repeated_ids = _repeated_run_python_warning_ids(messages)
    if not repeated_ids:
        return {}

    calls: list[tuple[str, str, str | dict[str, object] | None]] = []
    returns: dict[str, str] = {}
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name == "run_python":
                    code = _tool_call_run_python_code(part.args)
                    calls.append((part.tool_call_id, _normalize_python_code_for_history(code), part.args))
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart) and part.tool_name == "run_python":
                    returns[part.tool_call_id] = str(part.content)

    summaries: dict[str, str] = {}
    for index, (repeated_id, repeated_code, _) in enumerate(calls):
        if repeated_id not in repeated_ids or not repeated_code:
            continue
        for source_id, source_code, source_args in reversed(calls[:index]):
            if source_code != repeated_code:
                continue
            source_return = returns.get(source_id, "")
            if not _run_python_return_is_failed_execution(source_return):
                break
            summaries[source_id] = _compact_repeated_failed_source_return(
                source_args=source_args,
                source_return=source_return,
            )
            break
    return summaries


def _run_python_return_is_failed_execution(content: str) -> bool:
    lower = content.casefold()
    if "- status: warning" in lower:
        return False
    return "- status: failed" in lower or "- status: error" in lower


def _failed_run_python_return_summaries(messages: Sequence[ModelMessage]) -> dict[str, str]:
    summaries: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart) or part.tool_name != "run_python":
                continue
            content = str(part.content)
            if not _run_python_return_is_compactable_failure(content):
                continue
            summaries[part.tool_call_id] = _compact_failed_run_python_return(content)
    return summaries


def _run_python_return_is_compactable_failure(content: str) -> bool:
    lower = content.casefold()
    if "- status: warning" in lower and (
        "oversizedanalysiscode" in lower or "the submitted analysis script was not executed" in lower
    ):
        return True
    if "- status: error" in lower:
        return True
    if "- status: failed" not in lower:
        return False
    markers = (
        "traceback (most recent call last)",
        "syntaxerror",
        "nameerror",
        "keyerror",
        "indexerror",
        "typeerror",
        "valueerror",
        "attributeerror",
        "sqlite",
        "no such column",
        "no such table",
        "unterminated string",
        "invalid syntax",
    )
    return any(marker in lower for marker in markers)


def _compact_failed_run_python_return(content: str) -> str:
    status = _first_matching_line(content, prefixes=("- status:", "- returncode:", "- error_type:"))
    excerpt = _failure_excerpt(content)
    lines = [
        "run_python failed result compacted. The executable code and raw terminal dump were removed from history.",
    ]
    if status:
        lines.append(status)
    if excerpt:
        lines.append(f"key_error_excerpt: {excerpt}")
    lines.append(
        "next_action: Use this short error summary to change the approach. Do not reconstruct or resend the compacted "
        "payload; run a smaller schema/sample check or fix only the identified identifier/import/syntax issue."
    )
    return "\n".join(lines)


def _compact_repeated_failed_source_return(
    *,
    source_args: str | dict[str, object] | None,
    source_return: str,
) -> str:
    error_summary = _compact_failed_run_python_return(source_return)
    hint = _run_python_failure_recovery_hint(source_args=source_args, source_return=source_return)
    return "\n".join(
        [
            "run_python repeated-failed-source compacted. This was the original failed execution that a later identical run_python call repeated.",
            error_summary,
            "",
            "recovery_hint_agent:",
            hint,
        ]
    )


def _run_python_failure_recovery_hint(
    *,
    source_args: str | dict[str, object] | None,
    source_return: str,
) -> str:
    code = _tool_call_run_python_code(source_args)
    lower = source_return.casefold()
    hints: list[str] = [
        "Do not rerun the compacted code. Start from the error excerpt and change one concrete premise before using run_python again.",
    ]
    if "read_sqlite() missing" in lower or "missing 1 required positional argument" in lower:
        hints.append(
            "For read_sqlite, pass both the database path and SQL string, e.g. `read_sqlite(db_path, query)`. Do not unpack `load_paths()`."
        )
    if "nameerror" in lower and "read_sqlite" in lower:
        hints.append("Import the helper in the new script: `from dataagent_helper import load_paths, read_sqlite`.")
    if "no such table" in lower or "no such column" in lower or "databaseerror" in lower or "operationalerror" in lower:
        hints.append(
            "Run a much smaller schema/source-name check first, then quote exact SQLite identifiers with double quotes or backticks."
        )
    if "syntaxerror" in lower or "unterminated string" in lower or "invalid syntax" in lower:
        hints.append(
            "Replace the parser with a shorter syntax probe. Avoid multiline regex literals until raw delimiters and sample lines are inspected."
        )
    if "keyerror" in lower or "indexerror" in lower:
        hints.append(
            "Print the available keys/columns and a two-row sample before indexing into a column or row position."
        )
    if _code_mentions_document_tables(code):
        hints.append(
            "For document-backed sources, inspect bundled record keys and raw label/value rows before writing a broad extractor."
        )
    hints.append(
        "If the prior output already contains enough rows, counts, or an artifact path, commit that decision or call complete_task instead of checking it again."
    )
    return " ".join(hints)


def _first_matching_line(content: str, *, prefixes: tuple[str, ...]) -> str:
    selected: list[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        if any(stripped.startswith(prefix) for prefix in prefixes):
            selected.append(stripped)
    return "; ".join(selected[:3])


def _failure_excerpt(content: str) -> str:
    interesting = (
        "syntaxerror",
        "nameerror",
        "keyerror",
        "indexerror",
        "typeerror",
        "valueerror",
        "attributeerror",
        "operationalerror",
        "databaseerror",
        "timeout",
        "no such column",
        "no such table",
        "unterminated string",
        "invalid syntax",
        "expected",
    )
    for line in reversed(content.splitlines()):
        stripped = " ".join(line.strip().split())
        if not stripped:
            continue
        lower = stripped.casefold()
        if any(marker in lower for marker in interesting):
            return stripped[:700]
    for line in content.splitlines():
        stripped = " ".join(line.strip().split())
        if stripped and not stripped.startswith(("```", "##", "###")):
            return stripped[:700]
    return ""


def _compact_run_python_tool_args(
    args: str | dict[str, object] | None,
    *,
    reason: str = "repeated-code warning",
) -> str | dict[str, object] | None:
    if not isinstance(args, dict):
        return args
    compacted = dict(args)
    if "code" in compacted:
        compacted["code"] = f"[compacted after {reason}]"
    if "intent" in compacted:
        compacted["intent"] = str(compacted.get("intent") or "")[:500]
    if "title" in compacted:
        compacted["title"] = str(compacted.get("title") or "")[:200]
    return compacted


def _compact_repeated_failed_source_tool_args(args: str | dict[str, object] | None) -> str | dict[str, object] | None:
    if not isinstance(args, dict):
        return args
    compacted = dict(args)
    code = str(compacted.get("code") or "")
    compacted["code"] = _code_preview_for_repeated_failed_source(code)
    if "intent" in compacted:
        compacted["intent"] = str(compacted.get("intent") or "")[:500]
    if "title" in compacted:
        compacted["title"] = str(compacted.get("title") or "")[:200]
    return compacted


def _code_preview_for_repeated_failed_source(code: str, *, max_lines: int = 12, max_chars: int = 1200) -> str:
    lines = code.strip().splitlines()
    preview = "\n".join(lines[:max_lines])
    if len(preview) > max_chars:
        preview = preview[:max_chars].rstrip() + "\n...[truncated]"
    omitted = len(lines) - min(len(lines), max_lines)
    suffix = f"\n...[{omitted} more lines compacted]" if omitted > 0 else ""
    return "[compacted repeated failed source; code preview follows]\n" + preview + suffix


def _tool_call_run_python_code(args: str | dict[str, object] | None) -> str:
    if not isinstance(args, dict):
        return ""
    return str(args.get("code") or "")


def _normalize_python_code_for_history(code: str) -> str:
    return code.strip()


def _code_mentions_document_tables(code: str) -> bool:
    lowered = code.casefold()
    return any(
        name in lowered for name in ("_doc_records", "_doc_key_values", "_doc_paragraphs", "bundle_document_records")
    )


def _latest_commit_return_id(messages: Sequence[ModelMessage]) -> str | None:
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == "commit":
                return part.tool_call_id
    return None


def _latest_tool_return_ids(messages: Sequence[ModelMessage], *, tool_name: str, keep_latest: int) -> set[str]:
    ids: list[str] = []
    if keep_latest <= 0:
        return set()
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if not isinstance(part, ToolReturnPart) or part.tool_name != tool_name:
                continue
            ids.append(part.tool_call_id)
            if len(ids) >= keep_latest:
                return set(ids)
    return set(ids)


def _latest_response_part_positions(
    messages: Sequence[ModelMessage],
    *,
    part_type: type[ModelResponsePart],
    keep_latest: int,
) -> set[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    if keep_latest <= 0:
        return set()
    for message_index in range(len(messages) - 1, -1, -1):
        message = messages[message_index]
        if not isinstance(message, ModelResponse):
            continue
        for part_index in range(len(message.parts) - 1, -1, -1):
            if isinstance(message.parts[part_index], part_type):
                positions.append((message_index, part_index))
                if len(positions) >= keep_latest:
                    return set(positions)
    return set(positions)


def _tool_args_are_malformed_json(args: str | dict[str, object] | None) -> bool:
    if not args or isinstance(args, dict):
        return False
    try:
        pydantic_core.from_json(args)
    except ValueError:
        return True
    return False


def _sanitize_retry_prompt(part: RetryPromptPart) -> RetryPromptPart:
    if isinstance(part.content, str):
        if len(part.content) > 1_000 and "json" in part.content.casefold():
            return replace(part, content=_summarize_invalid_tool_args(part.content))
        return part
    if not isinstance(part.content, list):
        return part

    changed = False
    sanitized_content: list[object] = []
    for error in part.content:
        if not isinstance(error, dict):
            sanitized_content.append(error)
            continue
        input_value = error.get("input")
        if isinstance(input_value, str):
            sanitized_error = {**error, "input": _summarize_invalid_tool_args(input_value)}
            if _retry_error_is_json_parse_failure(error):
                sanitized_error["type"] = "tool_call_json_invalid"
                sanitized_error["msg"] = (
                    "The run_python tool-call JSON was malformed, so Python did not run. Do not retry with another "
                    "large parser. Use a much shorter run_python call: no large parser block, no long literal text, no "
                    "broad parser. First write candidate rows to a JSONL/CSV artifact, then reload a small sample and "
                    "parse only fields needed for the answer."
                )
            sanitized_content.append(sanitized_error)
            changed = True
        else:
            sanitized_content.append(error)
    return replace(part, content=sanitized_content) if changed else part


def _retry_error_is_json_parse_failure(error: object) -> bool:
    if not isinstance(error, dict):
        return False
    error_dict = cast("dict[str, object]", error)
    error_type = str(error_dict.get("type") or "").lower()
    message = str(error_dict.get("msg") or "").lower()
    return "json" in error_type or "json" in message or "eof while parsing" in message


def _summarize_invalid_tool_args(value: str) -> str:
    size = len(value)
    return (
        "Malformed tool-call JSON omitted from history. "
        f"The failed payload was {size} chars and was not executed. "
        "Do not reconstruct or retry that long content; issue a much shorter single-purpose tool call instead."
    )
