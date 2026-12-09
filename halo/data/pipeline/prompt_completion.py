"""One prompt and its completions, rendered and tokenized the same way wherever a trainer stores them as text."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import lacks_emitted_bos
from halo.data.turn_markers import lacks_terminator
from halo.models.introspection.context_window import is_bounded_length


def render_prompt_completions(
    render: Callable[[list[dict[str, Any]]], str],
    prompt_messages: list[dict[str, Any]],
    completions: Iterable[tuple[str, list[dict[str, Any]]]],
) -> tuple[str, list[str]]:
    """``render(prompt_messages)``, and each completion as ``render(prompt + completion)`` minus that prefix. A
    completion never renders alone: strict templates (Qwen3.5) refuse assistant-only lists, and a BOS-emitting template
    would put a BOS mid-sequence."""
    prompt_text = render(prompt_messages)
    completion_texts = []
    for field, messages in completions:
        full_text = render(prompt_messages + messages)
        if not full_text.startswith(prompt_text):
            raise ValueError(
                f"Chat template broke the prefix invariant: template(prompt + {field}) does not start "
                "with template(prompt), so the completion cannot be split off. "
                f"prompt head: {prompt_text[:120]!r} / full head: {full_text[:120]!r}"
            )
        completion_texts.append(full_text[len(prompt_text) :])
    return prompt_text, completion_texts


def render_assistant_spans(
    render: Callable[[list[dict[str, Any]]], str],
    prompt_messages: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    prompt_text: str,
    completion_text: str,
) -> list[tuple[int, int]]:
    """Character spans of the assistant turns of ``messages`` within ``completion_text``, the text
    :func:`render_prompt_completions` split off ``prompt_text``, found by rendering ``prompt + messages`` one message
    longer at a time. A completion of assistant turns alone is one span over its whole text. Raises where a later turn
    rewrites an earlier one's text (a template that drops past reasoning), which leaves no turn to cut out."""
    if all(message["role"] == "assistant" for message in messages):
        return [(0, len(completion_text))]
    spans: list[tuple[int, int]] = []
    rendered = prompt_text
    for count, message in enumerate(messages, start=1):
        longer = render(prompt_messages + messages[:count])
        if not longer.startswith(rendered):
            raise ValueError(
                f"Chat template broke the prefix invariant at completion turn {count} ({message['role']}): the "
                "conversation rendered through it does not start with the one rendered through the turn before, so "
                "the assistant turns cannot be cut out for the loss mask."
            )
        start, end = len(rendered) - len(prompt_text), len(longer) - len(prompt_text)
        if message["role"] == "assistant" and end > start:
            # Adjacent assistant turns form one span, so no token can sit across their seam.
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        rendered = longer
    if rendered != prompt_text + completion_text:
        raise ValueError("The completion rendered turn by turn differs from the completion rendered whole")
    return spans


def _split_jointly(
    prompt: str, completions: Sequence[str], tokenizer: PreTrainedTokenizerBase
) -> tuple[list[int], int, list[list[int]]]:
    """Each ``prompt + completion`` tokenized whole and split at one prompt length, one token earlier when a token
    merged across the boundary, so a pair conditions on one prompt. Returns prompt ids, moved count, completion ids."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = [tokenizer(prompt + text, add_special_tokens=False)["input_ids"] for text in completions]
    split = len(prompt_ids)
    if any(ids[:split] != prompt_ids for ids in full_ids):
        split -= 1  # a non-merging side still matches the prompt up to here
    return prompt_ids[:split], len(prompt_ids) - split, [ids[split:] for ids in full_ids]


def _close_completions(
    completion_ids: list[list[int]],
    tokenizer: PreTrainedTokenizerBase,
    eos_token_ids: frozenset[int],
    max_completion_length: int | None,
) -> list[list[int]]:
    """EOS closes a terminator-less completion before the cut: an EOS where the text went on would teach a stop."""
    eos = [tokenizer.eos_token_id]
    closed = [ids + eos if lacks_terminator(ids, tokenizer, eos_token_ids) else ids for ids in completion_ids]
    if not is_bounded_length(max_completion_length):
        return closed
    return [ids[:max_completion_length] for ids in closed]


def tokenize_prompt_completions(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    joint_boundary: bool,
    eos_token_ids: frozenset[int],
) -> tuple[list[int], list[list[int]]]:
    """Token ids under the two budgets (unset or non-positive = no cap). ``joint_boundary`` splits at one prompt
    length; otherwise each completion tokenizes alone, as a stored rollout was sampled. BOS goes where the
    post-processor would emit one, before the prompt is cut by ``truncation_mode``."""
    if joint_boundary:
        prompt_ids, _, completion_ids = _split_jointly(prompt, completions, tokenizer)
        completion_ids = _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)
    else:
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tokenize_completions_alone(
            completions, tokenizer, max_completion_length=max_completion_length, eos_token_ids=eos_token_ids
        )

    if lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    if is_bounded_length(max_prompt_length):
        keep_start = truncation_mode == "keep_start"
        prompt_ids = prompt_ids[:max_prompt_length] if keep_start else prompt_ids[-max_prompt_length:]
    return prompt_ids, completion_ids


def tokenize_completions_alone(
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> list[list[int]]:
    """Each completion tokenized on its own, as a stored rollout was sampled, then closed and cut to the budget."""
    completion_ids = [_encode_completion(text, tokenizer, max_completion_length)["input_ids"] for text in completions]
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)


def _encode_completion(text: str, tokenizer: PreTrainedTokenizerBase, max_completion_length: int | None, **kwargs):
    # Tokenizer-side, so truncation_side holds, and only under a real cap: HF cuts `max_length=None` at its max.
    cap = max_completion_length if is_bounded_length(max_completion_length) else None
    return tokenizer(text, truncation=cap is not None, max_length=cap, add_special_tokens=False, **kwargs)


def completion_loss_masks(
    completions: Sequence[str],
    assistant_spans: Sequence[Sequence[Sequence[int]]],
    completion_ids: Sequence[list[int]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
) -> list[list[int]]:
    """One 0/1 per token of each ``completion_ids`` row, the ids :func:`tokenize_completions_alone` made from the
    same text: 1 on a token inside one of the text's ``assistant_spans`` (:func:`render_assistant_spans`), 0 on a tool
    or user turn's. A closing token that function appended takes the mask of the token before it. A text that is one
    whole span trains every token, as an unmasked completion does. Raises on a slow tokenizer, which has no offsets,
    and on a token that crosses a span's edge, since it would belong to two turns."""
    masks = []
    for text, spans, ids in zip(completions, assistant_spans, completion_ids, strict=True):
        spans = [tuple(span) for span in spans]
        if spans == [(0, len(text))]:
            masks.append([1] * len(ids))
            continue
        if not tokenizer.is_fast:
            raise ValueError(
                "Masking a multi-turn completion's tool and user turns out of the loss needs a fast tokenizer's "
                "offset mapping; load the tokenizer with use_fast=True."
            )
        encoded = _encode_completion(text, tokenizer, max_completion_length, return_offsets_mapping=True)
        if encoded["input_ids"] != ids[: len(encoded["input_ids"])]:
            raise ValueError("A completion re-tokenized for its loss mask gave other ids than the stored ones")
        mask = []
        for start, end in encoded["offset_mapping"]:
            if any(start < edge < end for span in spans for edge in span):
                raise ValueError(
                    f"Token at characters {start}:{end} of a completion crosses an assistant turn's edge, so it "
                    "belongs to two turns and has no loss mask."
                )
            mask.append(int(any(low <= start and end <= high for low, high in spans)))
        mask += [mask[-1] if mask else 1] * (len(ids) - len(mask))
        masks.append(mask[: len(ids)])
    return masks


def tokenize_completions_jointly(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> tuple[list[list[int]], int]:
    """For a prompt tokenized elsewhere (a VLM processor expands images at collation): the completion ids and how many
    of the prompt's last tokens moved into them, which that prompt must end without or the sequence repeats them."""
    _, overlap, completion_ids = _split_jointly(prompt, completions, tokenizer)
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length), overlap
