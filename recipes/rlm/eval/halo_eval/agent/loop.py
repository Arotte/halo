"""The RLM root loop: up to MAX_TURNS root turns acting through the console until FINAL."""

import json

from ..chat import chat_tokens, coverage_fraction, messages, reply_text
from ..limits import reader_input_limit, window_of
from .console import Console, InvalidAction
from .prompts import GUIDE, TOOLS
from .tool_calls import (
    GEMINI_CONSOLE,
    code_from_text,
    gemini_text_continuation,
    normalize_tool_calls,
)

MAX_TURNS = 10
# With this many root turns left, the feedback asks for FINAL now.
LAST_CALL_TURNS = 2


def run_rlm(item, ask, tok, text_followups):
    console = Console(item, ask, tok)
    context = item["context"]
    width = min(320, len(context))
    reserve = item.get("root_tokens", item.get("max_tokens", 1024))
    history = messages(
        item["system"]
        + "\n\n"
        + GUIDE.replace("8192 tokens", f"{reader_input_limit(item)} tokens"),
        item["question"]
        + f"\nDocument length: {len(context)} characters.\nPrefix [0:{width}]:\n"
        + context[:width],
    )
    console.observed.append([0, width])
    turns = []
    peak = 0
    status = "turn_limit"
    for turn in range(1, MAX_TURNS + 1):
        if text_followups and turn == 2:
            history = gemini_text_continuation(history, turns[0]["actions"])
        tools = None if text_followups and turn > 1 else TOOLS
        prompt_size = chat_tokens(tok, history, tools)
        if prompt_size + reserve > window_of(item):
            status = "root_context_limit"
            break
        peak = max(peak, prompt_size)
        reply = ask(history, role="rlm_root", tools=tools, max_tokens=reserve)
        if reply.get("_response_status") in (
            "invalid_tool_envelope",
            "provider_content_block",
        ):
            status = reply["_response_status"]
            turns.append(
                {
                    "turn": turn,
                    "prompt_tokens": prompt_size,
                    "actions": [],
                    "error": status,
                    "native_finish_reason": reply.get("_native_finish_reason"),
                }
            )
            break
        try:
            calls = normalize_tool_calls(reply.get("tool_calls"))
        except InvalidAction:
            turns.append(
                {
                    "turn": turn,
                    "prompt_tokens": prompt_size,
                    "actions": [],
                    "error": "invalid_tool_envelope",
                }
            )
            status = "invalid_tool_envelope"
            break
        assistant = {"role": "assistant", "content": reply_text(reply)}
        if "reasoning_details" in reply:
            assistant["reasoning_details"] = reply["reasoning_details"]
        if calls:
            assistant["tool_calls"] = calls
        history = history + [assistant]
        steps = []
        for action in calls or [None]:
            code = ""
            error = None
            console.out = ""
            try:
                if action is None:
                    code = code_from_text(assistant["content"])
                else:
                    fn = action.get("function", {})
                    if not isinstance(fn, dict) or fn.get("name") != "python_console":
                        raise InvalidAction("Call python_console.")
                    try:
                        values = (
                            json.loads(fn["arguments"])
                            if isinstance(fn["arguments"], str)
                            else fn["arguments"]
                        )
                    except (KeyError, ValueError, TypeError, RecursionError) as e:
                        raise InvalidAction("Invalid tool arguments.") from e
                    if not isinstance(values, dict) or set(values) != {"code"}:
                        raise InvalidAction("Send a code string.")
                    code = values["code"]
                console.execute(code)
            except InvalidAction as e:
                error = str(e)
            feedback = (console.out.strip() or "(no output)") + (
                "\nConsole error: " + error if error else ""
            )
            steps.append({"code": code, "output": console.out, "error": error})
            if console.final is not None:
                break
            left = MAX_TURNS - turn
            feedback += f"\n{left} root turns remain. " + (
                "Submit FINAL now with the best answer the evidence supports."
                if left <= LAST_CALL_TURNS
                else "Submit FINAL when the evidence answers the question."
            )
            history.append(
                {"role": "tool", "tool_call_id": action["id"], "content": feedback}
                if action
                else {"role": "user", "content": feedback}
            )
        turns.append({"turn": turn, "prompt_tokens": prompt_size, "actions": steps})
        if console.final is not None:
            status = "final"
            break
    return console.final or "", {
        "route": "rlm",
        "console_protocol": GEMINI_CONSOLE if text_followups else "native",
        "status": status,
        "turns": turns,
        "root_calls": len(turns),
        "reader_calls": console.readers,
        "events": console.events,
        "peak_root_prompt_tokens": peak,
        "observed_ranges": console.observed,
        "coverage": coverage_fraction(console.observed, len(context)),
    }
