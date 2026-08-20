from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition

from ..memory.execution_history import ExecutionHistoryStore
from .deps import AgentDeps

_INTERNAL_REPEAT_GUARDED_TOOLS = {"run_python"}
_RUN_PYTHON_BLOCKED_ALLOWED_TOOLS = {"complete_task", "commit", "grep_task", "read_task"}
_RUN_TASK_BLOCKED_ALLOWED_TOOLS = {"complete_task", "commit", "grep_task", "read_task", "run_python"}
_GREP_TASK_BLOCKED_ALLOWED_TOOLS = {"complete_task", "commit", "read_task", "run_python"}
_READ_TASK_BLOCKED_ALLOWED_TOOLS = {"complete_task", "commit", "grep_task", "run_python"}
_COMMIT_BLOCKED_ALLOWED_TOOLS = {"complete_task", "grep_task", "read_task", "run_python"}


class RepeatedToolCallGate(AbstractCapability[AgentDeps]):
    """Block exact repeated tool calls while allowing changed recovery attempts."""

    async def prepare_tools(
        self,
        ctx: RunContext[AgentDeps],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        restriction = _latest_blocked_retry_tool_restriction(ctx.messages)
        if restriction == "run_python":
            return [tool_def for tool_def in tool_defs if tool_def.name in _RUN_PYTHON_BLOCKED_ALLOWED_TOOLS]
        if restriction == "run_task":
            return [tool_def for tool_def in tool_defs if tool_def.name in _RUN_TASK_BLOCKED_ALLOWED_TOOLS]
        if restriction == "grep_task":
            return [tool_def for tool_def in tool_defs if tool_def.name in _GREP_TASK_BLOCKED_ALLOWED_TOOLS]
        if restriction == "read_task":
            return [tool_def for tool_def in tool_defs if tool_def.name in _READ_TASK_BLOCKED_ALLOWED_TOOLS]
        if restriction == "commit":
            return [tool_def for tool_def in tool_defs if tool_def.name in _COMMIT_BLOCKED_ALLOWED_TOOLS]
        return tool_defs

    async def after_model_request(
        self,
        ctx: RunContext[AgentDeps],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        del request_context
        tool_calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
        blocked_run_python_codes = blocked_run_python_code_hashes(ctx.messages)
        deps = getattr(ctx, "deps", None)
        if deps is not None:
            blocked_run_python_codes |= _blocked_run_python_code_hashes_from_deps(deps)
        blocked_commit_signatures = blocked_commit_call_signatures(ctx.messages)
        blocked_run_task_signatures = blocked_run_task_call_signatures(ctx.messages)
        blocked_grep_task_signatures = blocked_grep_task_call_signatures(ctx.messages)
        blocked_read_task_signatures = blocked_read_task_call_signatures(ctx.messages)
        blocked_calls = [
            part
            for part in tool_calls
            if _tool_call_is_blocked(
                part,
                blocked_run_python_codes=blocked_run_python_codes,
                blocked_commit_signatures=blocked_commit_signatures,
                blocked_run_task_signatures=blocked_run_task_signatures,
                blocked_grep_task_signatures=blocked_grep_task_signatures,
                blocked_read_task_signatures=blocked_read_task_signatures,
            )
        ]
        if blocked_calls:
            return _block_or_keep_alternative(
                response,
                tool_calls=tool_calls,
                blocked_calls=blocked_calls,
                retry_message=_blocked_tool_retry_message(blocked_calls),
            )

        repeated_calls = _repeated_prior_attempt_tool_calls(ctx.messages, tool_calls)
        if repeated_calls:
            return _block_or_keep_alternative(
                response,
                tool_calls=tool_calls,
                blocked_calls=repeated_calls,
                retry_message=_repeated_tool_call_retry_message(repeated_calls),
            )
        return response


RepeatedRunPythonToolGate = RepeatedToolCallGate


class SingleToolCallPerResponse(AbstractCapability[AgentDeps]):
    """Keep tool calls focused and cap simultaneous delegated tasks."""

    def __init__(self, max_tool_calls_per_response: int = 1) -> None:
        self.max_tool_calls_per_response = max(1, max_tool_calls_per_response)

    async def after_model_request(
        self,
        ctx: RunContext[AgentDeps],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        del ctx, request_context
        tool_calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
        if len(tool_calls) <= 1:
            return response
        if all(part.tool_name == "run_task" for part in tool_calls):
            return _retain_tool_calls(response, tool_calls[: self.max_tool_calls_per_response])

        retained_tool_call = _single_tool_call_to_keep(tool_calls)
        return _retain_tool_calls(response, [retained_tool_call])


def _retain_tool_calls(response: ModelResponse, retained_tool_calls: Sequence[ToolCallPart]) -> ModelResponse:
    retained_ids = {id(part) for part in retained_tool_calls}
    retained_counts: dict[int, int] = {}
    parts: list[ModelResponsePart] = []
    for part in response.parts:
        if isinstance(part, ToolCallPart):
            part_id = id(part)
            if part_id in retained_ids and retained_counts.get(part_id, 0) == 0:
                parts.append(part)
                retained_counts[part_id] = 1
            continue
        parts.append(part)
    return replace(response, parts=parts)


def _block_or_keep_alternative(
    response: ModelResponse,
    *,
    tool_calls: Sequence[ToolCallPart],
    blocked_calls: Sequence[ToolCallPart],
    retry_message: str,
) -> ModelResponse:
    blocked_call_ids = {id(part) for part in blocked_calls}
    alternative_calls = [part for part in tool_calls if id(part) not in blocked_call_ids]
    if alternative_calls:
        return _retain_tool_calls(response, [alternative_calls[0]])
    raise ModelRetry(retry_message)


def _single_tool_call_to_keep(tool_calls: Sequence[ToolCallPart]) -> ToolCallPart:
    for part in tool_calls:
        if part.tool_name == "run_python":
            return part
    for part in tool_calls:
        if part.tool_name == "run_task":
            return part
    return tool_calls[0]


def _repeated_prior_attempt_tool_calls(
    messages: Sequence[ModelMessage],
    tool_calls: Sequence[ToolCallPart],
) -> list[ToolCallPart]:
    prior_signatures = _prior_attempt_tool_call_signatures(messages)
    if not prior_signatures:
        return []
    repeated: list[ToolCallPart] = []
    for part in tool_calls:
        if part.tool_name in _INTERNAL_REPEAT_GUARDED_TOOLS:
            continue
        signature = _exact_tool_call_signature(part)
        if signature in prior_signatures:
            repeated.append(part)
    return repeated


def _prior_attempt_tool_call_signatures(messages: Sequence[ModelMessage]) -> set[str]:
    signatures: set[str] = set()
    for message in messages:
        if not isinstance(message, ModelResponse):
            continue
        for part in message.parts:
            if isinstance(part, ToolCallPart) and part.tool_name not in _INTERNAL_REPEAT_GUARDED_TOOLS:
                signatures.add(_exact_tool_call_signature(part))
    return signatures


def _exact_tool_call_signature(part: ToolCallPart) -> str:
    payload = {
        "tool_name": part.tool_name,
        "args": _canonical_tool_args(part.args),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _canonical_tool_args(args: object) -> object:
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {"__raw_args__": args.strip()}
        return _canonical_json_value(parsed)
    return _canonical_json_value(args)


def _canonical_json_value(value: object) -> object:
    if isinstance(value, dict):
        return {
            str(key): _canonical_json_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_canonical_json_value(item) for item in value]
    return value


def should_gate_run_python(messages: Sequence[ModelMessage]) -> bool:
    return bool(blocked_run_python_code_hashes(messages))


def blocked_run_python_code_hashes(messages: Sequence[ModelMessage]) -> set[str]:
    calls_by_id: dict[str, str] = {}
    blocked: set[str] = set()
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name == "run_python":
                    code = _tool_call_string_arg(part, "code")
                    if code:
                        calls_by_id[part.tool_call_id] = _normalize_tool_text(code)
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.tool_name == "run_python"
                    and _run_python_return_is_repeated_warning(str(part.content))
                ):
                    code = calls_by_id.get(part.tool_call_id)
                    if code:
                        blocked.add(_stable_hash(code))
    return blocked


def blocked_commit_call_signatures(messages: Sequence[ModelMessage]) -> set[str]:
    calls_by_id: dict[str, str] = {}
    blocked: set[str] = set()
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name == "commit":
                    signature = _tool_call_args_signature(part)
                    if signature:
                        calls_by_id[part.tool_call_id] = signature
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (RetryPromptPart, ToolReturnPart))
                    and part.tool_name == "commit"
                    and _commit_return_is_blocking_rejection(str(part.content))
                ):
                    signature = calls_by_id.get(part.tool_call_id)
                    if signature:
                        blocked.add(signature)
    return blocked


def blocked_run_task_call_signatures(messages: Sequence[ModelMessage]) -> set[str]:
    calls_by_id: dict[str, str] = {}
    blocked: set[str] = set()
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name == "run_task":
                    signature = _tool_call_args_signature(part)
                    if signature:
                        calls_by_id[part.tool_call_id] = signature
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (RetryPromptPart, ToolReturnPart))
                    and part.tool_name == "run_task"
                    and _run_task_return_is_closed_purpose(str(part.content))
                ):
                    signature = calls_by_id.get(part.tool_call_id)
                    if signature:
                        blocked.add(signature)
    return blocked


def blocked_grep_task_call_signatures(messages: Sequence[ModelMessage]) -> set[str]:
    return _blocked_lookup_call_signatures(
        messages,
        tool_name="grep_task",
        warning_predicate=_grep_task_return_is_repeated_warning,
    )


def blocked_read_task_call_signatures(messages: Sequence[ModelMessage]) -> set[str]:
    return _blocked_lookup_call_signatures(
        messages,
        tool_name="read_task",
        warning_predicate=_read_task_return_is_repeated_warning,
    )


def _tool_call_is_blocked(
    part: ToolCallPart,
    *,
    blocked_run_python_codes: set[str],
    blocked_commit_signatures: set[str],
    blocked_run_task_signatures: set[str],
    blocked_grep_task_signatures: set[str],
    blocked_read_task_signatures: set[str],
) -> bool:
    if part.tool_name == "run_python":
        code = _normalize_tool_text(_tool_call_string_arg(part, "code"))
        return bool(code) and _stable_hash(code) in blocked_run_python_codes
    if part.tool_name == "commit":
        signature = _tool_call_args_signature(part)
        return bool(signature) and signature in blocked_commit_signatures
    if part.tool_name == "run_task":
        signature = _tool_call_args_signature(part)
        return bool(signature) and signature in blocked_run_task_signatures
    if part.tool_name == "grep_task":
        signature = _tool_call_args_signature(part)
        return bool(signature) and signature in blocked_grep_task_signatures
    if part.tool_name == "read_task":
        signature = _tool_call_args_signature(part)
        return bool(signature) and signature in blocked_read_task_signatures
    return False


def _blocked_run_python_code_hashes_from_deps(deps: AgentDeps) -> set[str]:
    try:
        store = ExecutionHistoryStore.from_deps(deps)
        index = store.read_index()
    except Exception:
        return set()

    blocked: set[str] = set()
    for entry in index:
        execution_id = str(entry.get("id") or "")
        if not execution_id.startswith("analysis-code"):
            continue
        try:
            record = store.load_record(execution_id, keys=["code", "warning_type"])
        except Exception:
            continue
        if record.get("warning_type") != "RepeatedIdenticalCode":
            continue
        code = _normalize_tool_text(str(record.get("code") or ""))
        if code:
            blocked.add(_stable_hash(code))
    return blocked


def _blocked_tool_retry_message(blocked_calls: Sequence[ToolCallPart]) -> str:
    blocked_tool_names = {part.tool_name for part in blocked_calls}
    messages: list[str] = []
    if "run_python" in blocked_tool_names:
        messages.append(
            "The exact run_python code in this response already triggered a repeated-identical-code warning in this "
            "attempt and is now blocked. Use the prior result as evidence. You may call run_python only with visibly "
            "changed code that uses a different source, field, candidate set, parser, or error fix."
        )
    if "commit" in blocked_tool_names:
        messages.append(
            "The exact commit arguments in this response already failed with Invalid commit task_id in this attempt "
            "or repeated the same unresolved semantic decision in this attempt and are now blocked. Use one exact id "
            "from the current pending tasks list only for a new evidence-backed decision, or call complete_task if the "
            "final table is already known."
        )
    if "run_task" in blocked_tool_names:
        messages.append(
            "The exact run_task arguments in this response already hit a closed delegation path in this attempt and "
            "are now blocked. Use the prior delegation result, inspect directly with grep_task/read_task/run_python, "
            "or call complete_task if the final table is already known."
        )
    if "grep_task" in blocked_tool_names:
        messages.append(
            "The exact grep_task query/scope/type combination in this response already triggered a repeated-query "
            "warning in this attempt and is now blocked. Use the earlier search hits, read a returned ref, run a "
            "focused Python source/schema query, commit the unresolved source conflict, or finalize."
        )
    if "read_task" in blocked_tool_names:
        messages.append(
            "The exact read_task ref/around/max_chars combination in this response already triggered a repeated-ref "
            "warning in this attempt and is now blocked. Use the earlier returned text, search a genuinely different "
            "query, run a focused Python source/schema query, commit the unresolved evidence gap, or finalize."
        )
    messages.append("Do not retry the same blocked tool call unchanged.")
    return " ".join(messages)


def _repeated_tool_call_retry_message(blocked_calls: Sequence[ToolCallPart]) -> str:
    tool_names = sorted({part.tool_name for part in blocked_calls})
    joined_names = ", ".join(tool_names)
    messages = [
        f"The exact {joined_names} tool arguments in this response already appeared earlier in this attempt, so the "
        "tool call was blocked before execution.",
        "Use the previous tool result already in history as evidence.",
        "Your next action should change a substantive argument, switch to a different evidence tool, commit the "
        "unresolved risk, or call complete_task if the final table is known.",
    ]
    if "complete_task" in tool_names:
        messages.append(
            "For complete_task, do not resubmit the exact same finalization payload. Correct the code, source files, "
            "column justifications, or warning_resolution before trying finalization again."
        )
    return " ".join(messages)


def _latest_blocked_retry_tool_restriction(messages: Sequence[ModelMessage]) -> str:
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if not isinstance(part, RetryPromptPart):
                continue
            content = str(part.content).casefold()
            if "exact run_python code" in content and "now blocked" in content:
                return "run_python"
            if (
                ("exact run_task arguments" in content and "now blocked" in content)
                or "run_task purpose is already closed" in content
                or "failed run_task path is already closed" in content
            ):
                return "run_task"
            if "exact grep_task query/scope/type combination" in content and "now blocked" in content:
                return "grep_task"
            if "exact read_task ref/around/max_chars combination" in content and "now blocked" in content:
                return "read_task"
            if "exact commit arguments" in content and "now blocked" in content:
                return "commit"
            if "repeated semantic commit loop" in content and "commit is now blocked" in content:
                return "commit"
            return ""
    return ""


def _blocked_lookup_call_signatures(
    messages: Sequence[ModelMessage],
    *,
    tool_name: str,
    warning_predicate: Callable[[str], bool],
) -> set[str]:
    calls_by_id: dict[str, str] = {}
    blocked: set[str] = set()
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name == tool_name:
                    signature = _tool_call_args_signature(part)
                    if signature:
                        calls_by_id[part.tool_call_id] = signature
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (RetryPromptPart, ToolReturnPart))
                    and part.tool_name == tool_name
                    and warning_predicate(str(part.content))
                ):
                    signature = calls_by_id.get(part.tool_call_id)
                    if signature:
                        blocked.add(signature)
    return blocked


def _tool_call_string_arg(part: ToolCallPart, key: str) -> str:
    args = _tool_call_args_dict(part)
    value = args.get(key)
    return value if isinstance(value, str) else ""


def _tool_call_args_dict(part: ToolCallPart) -> dict[str, object]:
    args = part.args
    if isinstance(args, dict):
        return dict(args)
    if isinstance(args, str):
        try:
            payload = json.loads(args)
        except json.JSONDecodeError:
            return {}
        return dict(payload) if isinstance(payload, dict) else {}
    return {}


def _tool_call_args_signature(part: ToolCallPart) -> str:
    args = _tool_call_args_dict(part)
    if not args:
        return ""
    return json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize_tool_text(text: str) -> str:
    return text.strip()


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_python_return_is_repeated_warning(content: str) -> bool:
    lower = content.casefold()
    return (
        "- status: warning" in lower
        and "consecutive run_python call with identical code" in lower
        and "do not call this exact code again" in lower
    )


def _grep_task_return_is_repeated_warning(content: str) -> bool:
    lower = content.casefold()
    return "repeated_grep_task_query" in lower and "do not call grep_task with it again" in lower


def _read_task_return_is_repeated_warning(content: str) -> bool:
    lower = content.casefold()
    return "repeated_read_task_ref" in lower and "do not call read_task with it again" in lower


def _commit_return_is_blocking_rejection(content: str) -> bool:
    lower = content.casefold()
    return (
        "invalid commit task_id" in lower
        or "malformed tool-call json omitted from history" in lower
        or "repeated semantic commit loop" in lower
    )


def _run_task_return_is_closed_purpose(content: str) -> bool:
    lower = content.casefold()
    return (
        "run_task purpose is already closed" in lower
        or "failed run_task path is already closed" in lower
        or ("exact run_task arguments" in lower and "now blocked" in lower)
    )
