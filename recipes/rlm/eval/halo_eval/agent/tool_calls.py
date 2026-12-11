"""Parse the root model's console actions, native tool calls or fenced code, and the Gemini text-mode replay."""

import json
import re

from .console import InvalidAction
from .prompts import TEXT_INSTRUCTION


def code_from_text(content):
    if not isinstance(content, str):
        return ""
    m = re.search(r"```(?:python|py)?\s*\n(.+?)```", content, re.S | re.I)
    return m.group(1).strip() if m else content.strip()


def normalize_tool_calls(calls):
    """Normalize native calls to JSON strings that both the chat template and provider can replay."""
    if calls is None:
        return []
    if not isinstance(calls, list) or len(calls) > 32:
        raise InvalidAction("invalid_tool_envelope")
    result = []
    seen = set()
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise InvalidAction("invalid_tool_envelope")
        identifier = call.get("id")
        fn = call.get("function")
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in seen
            or not isinstance(fn, dict)
        ):
            raise InvalidAction("invalid_tool_envelope")
        seen.add(identifier)
        if not isinstance(fn.get("name"), str) or not fn["name"]:
            raise InvalidAction("invalid_tool_envelope")
        raw = fn.get("arguments")
        try:
            values = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(values, dict):
                raise InvalidAction("invalid_tool_envelope")
            encoded = json.dumps(values, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise InvalidAction("invalid_tool_envelope") from exc
        normalized = {
            "id": identifier,
            "type": "function",
            "function": {
                "name": fn["name"],
                "arguments": raw if isinstance(raw, str) else encoded,
            },
        }
        if "extra_content" in call:
            normalized["extra_content"] = call["extra_content"]
        result.append(normalized)
    return result


GEMINI_CONSOLE = "native_first_text_followups_v1"


def gemini_text_continuation(history, steps):
    """Replay the first native action and its results as an ordered text exchange."""
    first = history[2]
    content = first.get("content") or ""
    if first.get("tool_calls"):
        blocks = [
            "```python\n" + step["code"] + "\n```"
            for step in steps
            if isinstance(step["code"], str)
        ]
        content = "\n".join(([content] if content else []) + blocks)
    out = [
        {**history[0], "content": history[0]["content"] + TEXT_INSTRUCTION},
        history[1],
        {"role": "assistant", "content": content},
        {
            "role": "user",
            "content": "Console output:\n"
            + "\n".join(m["content"] for m in history[3:]),
        },
    ]
    return out
