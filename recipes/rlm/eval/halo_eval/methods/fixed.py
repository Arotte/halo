"""Fixed chunking baseline (B1): map readers over 8,192-token chunks, then one reduce call."""

import bisect
import re

from ..chat import chat_tokens, messages, reply_text
from ..limits import CHUNK, MAP_TOKENS, WINDOW


def run_fixed(item, ask, tok):
    parts = tok.chunks(item["context"], CHUNK)
    if not parts:
        parts = [""]
    notes = []
    start = 0
    source = item["context"]
    headers = [
        (m.start(), m.group(1))
        for m in re.finditer(r"^\[Document ([^\]\n]{1,100})\]", source, re.M)
    ]
    positions = [p for p, _ in headers]
    note_sizes = []
    for i, part in enumerate(parts):
        prior = bisect.bisect_right(positions, start) - 1
        carry = (
            f"Document open at chunk start: {headers[prior][1]}.\n"
            if prior >= 0
            else ""
        )
        prompt = messages(
            "Extract concise evidence for the question. Keep document IDs, dates, numbers and exact supporting clauses. Preserve applicability. If no evidence occurs here, say so.",
            item["question"] + f"\nChunk {i + 1} of {len(parts)}.\n" + carry + part,
        )
        note = reply_text(
            ask(prompt, role="map", max_tokens=item.get("map_tokens", MAP_TOKENS))
        )
        notes.append(note)
        start += len(part)
        note_sizes.append(tok.count(note))

    def synth(ns):
        return messages(
            item["system"]
            + "\nUse the ordered notes from the readers to answer the question.",
            item["question"]
            + "\n\n"
            + "\n\n".join(f"Chunk {i + 1}: {s}" for i, s in enumerate(ns)),
        )

    reserve = item.get("max_tokens", 1024)
    reducer = synth(notes)
    truncated = False
    if chat_tokens(tok, reducer) + reserve > WINDOW:
        budget = (
            WINDOW - reserve - chat_tokens(tok, synth([""] * len(notes))) - 128
        ) // len(notes)
        if budget <= 0:
            return "", {
                "route": "fixed",
                "status": "reduce_context_limit",
                "map_calls": len(parts),
            }
        notes = [(tok.chunks(n, budget) or [""])[0] for n in notes]
        reducer = synth(notes)
        truncated = True
        if chat_tokens(tok, reducer) + reserve > WINDOW:
            return "", {
                "route": "fixed",
                "status": "reduce_context_limit",
                "map_calls": len(parts),
            }
    ans = reply_text(ask(reducer, role="reduce", max_tokens=reserve))
    return ans, {
        "route": "fixed",
        "status": "final" if ans else "empty_answer",
        "map_calls": len(parts),
        "notes_truncated": truncated,
        "map_note_tokens": note_sizes,
        "reducer_prompt_tokens": chat_tokens(tok, reducer),
    }
