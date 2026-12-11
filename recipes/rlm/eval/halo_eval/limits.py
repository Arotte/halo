"""Token limits shared by every reading method.

The hard ceiling is the 32,768-token Mini context window. --window may lower it
for the truncated and RLM methods, never raise it.
"""

CHUNK = 8192
WINDOW = 32768
# Output limits include hidden reasoning. The 2026-12-08 base run used 384 and 512.
MAP_TOKENS = 384
READER_TOKENS = 512


def window_of(item):
    return item.get("window", WINDOW)


def reader_input_limit(item):
    """A reader's input and output together stay inside the window."""
    return min(CHUNK, window_of(item) - item.get("reader_tokens", READER_TOKENS))
