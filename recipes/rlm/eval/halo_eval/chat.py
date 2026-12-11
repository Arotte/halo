"""Chat message helpers shared by the RLM agent and the baseline methods."""


def messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def direct_messages(item):
    return messages(item["system"], item["context"] + "\n\n" + item["question"])


def reply_text(reply):
    text = reply.get("content")
    return text if isinstance(text, str) else ""


def chat_tokens(tokenizer, msgs, tools=None):
    return (
        tokenizer.chat_count(msgs, tools=tools) if tools else tokenizer.chat_count(msgs)
    )


def coverage_fraction(ranges, length):
    end = size = 0
    for a, b in sorted(ranges):
        size += max(0, b - max(a, end))
        end = max(end, b)
    return size / length if length else 0.0
