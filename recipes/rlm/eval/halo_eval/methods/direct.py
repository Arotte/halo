"""Single-call baselines: direct (M0) reads everything, truncated (M0c) keeps the start that fits the window."""

from ..chat import chat_tokens, direct_messages
from ..limits import window_of

TRUNCATION_NOTE = "\n\n[Package truncated here to fit the 32768-token window.]"


def truncate_to_window(item, tok):
    """Keep the start of the package so the prompt and reserved output fit WINDOW."""
    reserve = item.get("max_tokens", 1024)
    convo = direct_messages(item)
    size = chat_tokens(tok, convo)
    window = window_of(item)
    if size + reserve <= window:
        return convo, size, 1.0, False
    context = item["context"]
    empty = chat_tokens(tok, direct_messages({**item, "context": TRUNCATION_NOTE}))
    budget = window - reserve - empty
    while budget > 0:
        kept = (tok.chunks(context, budget) or [""])[0]
        convo = direct_messages({**item, "context": kept + TRUNCATION_NOTE})
        size = chat_tokens(tok, convo)
        if size + reserve <= window:
            return convo, size, len(kept) / len(context), True
        budget -= size + reserve - window + 16
    raise ValueError("Question and reserved output exceed the window.")
