"""Reading methods: how a model gets a long input. `run_method` is the single entry point.

direct     (M0)  whole input in one call                     methods/direct.py
truncated  (M0c) start of the input that fits the window     methods/direct.py
fixed      (B1)  8k-token chunk readers, then one reduce     methods/fixed.py
rlm        (M1)  the RLM agent; direct when the input fits   halo_eval/agent/
"""

import json
import re

from ..agent import run_rlm
from ..agent.conform import conform
from ..chat import chat_tokens, direct_messages, reply_text
from ..limits import window_of
from .direct import truncate_to_window
from .fixed import run_fixed

METHODS = ("direct", "truncated", "fixed", "rlm")


def run_method(method, item, ask, tokenizer, *, text_followups=False):
    """Run one text-context question; only public input is accepted by the reader console."""
    answer, trace = _run_method(
        method, item, ask, tokenizer, text_followups=text_followups
    )
    if item.get("schema") is not None and trace.get("route") != "rlm":
        answer = _conform_text(answer, item["schema"], trace)
    return answer, trace


_FENCE = re.compile(r"\A\s*```(?:json)?\s*\n(.*?)\n?```\s*\Z", re.S | re.I)


def _conform_text(answer, schema, trace):
    """Apply the RLM's FINAL conform step to a plain JSON answer, so --conform-final
    treats every method alike. Text that is not a JSON object or list is kept."""
    if not isinstance(answer, str):
        return answer
    m = _FENCE.match(answer)
    try:
        value = json.loads(m.group(1) if m else answer)
    except ValueError:
        return answer
    if not isinstance(value, (list, dict)):
        return answer
    events = []
    value = conform(value, schema, events)
    if not events:
        return answer
    trace["conform_events"] = events
    return json.dumps(value, ensure_ascii=False)


def _run_method(method, item, ask, tokenizer, *, text_followups=False):
    if method == "fixed":
        return run_fixed(item, ask, tokenizer)
    if method not in ("direct", "rlm", "truncated"):
        raise ValueError("Unknown method: " + str(method))
    reserve = item.get("max_tokens", 1024)
    if method == "truncated":
        convo, size, coverage, cut = truncate_to_window(item, tokenizer)
        result = ask(convo, role="direct", max_tokens=reserve)
        ans = reply_text(result)
        return ans, {
            "route": "truncated" if cut else "direct",
            "status": result.get("_response_status")
            or ("final" if ans else "empty_answer"),
            **(
                {"native_finish_reason": result["_native_finish_reason"]}
                if "_native_finish_reason" in result
                else {}
            ),
            "root_calls": 1,
            "reader_calls": 0,
            "peak_root_prompt_tokens": size,
            "coverage": coverage,
        }
    convo = direct_messages(item)
    size = chat_tokens(tokenizer, convo)
    if method == "rlm" and (item.get("force_rlm") or size + reserve > window_of(item)):
        return run_rlm(item, ask, tokenizer, text_followups)
    result = ask(convo, role="direct", max_tokens=reserve)
    ans = reply_text(result)
    return ans, {
        "route": "direct",
        "status": result.get("_response_status")
        or ("final" if ans else "empty_answer"),
        **(
            {"native_finish_reason": result["_native_finish_reason"]}
            if "_native_finish_reason" in result
            else {}
        ),
        "root_calls": 1,
        "reader_calls": 0,
        "peak_root_prompt_tokens": size,
        "coverage": 1.0,
    }
