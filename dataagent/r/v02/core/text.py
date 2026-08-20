from __future__ import annotations

from typing import Any

import pydantic_core


def compact_one_line(text: str, *, limit: int) -> str:
    """Collapse whitespace into one line and append an ellipsis past the limit."""
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return f"{one_line[:limit]}..."


def truncate_middle(text: str, *, limit: int) -> str:
    """Keep the head and tail of long text with an explicit truncation marker."""
    compact = text.strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit // 2] + "\n...[truncated]...\n" + compact[-limit // 2 :]


def fenced_text(text: str) -> str:
    return "```text\n" + text.replace("```", "'''") + "\n```"


def to_jsonable(value: Any) -> Any:
    try:
        return pydantic_core.to_jsonable_python(value)
    except Exception:
        return repr(value)
