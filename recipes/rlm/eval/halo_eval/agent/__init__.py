"""The RLM agent (method `rlm`, M1).

A root model reads only the question and a 320-character prefix, then acts on
the full document through a restricted Python console until it calls FINAL.

    loop.py        run_rlm: the root-turn loop, limits and trace
    console.py     Console: the sandbox the root acts through (search, slices, llm_query, FINAL)
    prompts.py     TOOLS and GUIDE: what the root model is told
    tool_calls.py  parsing native tool calls / fenced code, Gemini text-mode replay
    conform.py     optional --conform-final answer repair
"""

from .console import Console, InvalidAction
from .loop import run_rlm
from .tool_calls import GEMINI_CONSOLE

__all__ = ["Console", "GEMINI_CONSOLE", "InvalidAction", "run_rlm"]
