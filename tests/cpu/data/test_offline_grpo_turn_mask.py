#!/usr/bin/env python3
"""Offline GRPO's multi-turn completions on the Inkling-2-Mini template: only the assistant turns train, their tokens
are the conversation's own ids, and a completion of assistant turns alone keeps its every-token mask."""

import pytest
import torch
from accelerate import PartialState

PartialState()

import scripts.training.grpo.offline as offline_script
from halo.data.collators.offline_grpo import (
    COMPLETION_ASSISTANT_SPANS_COLUMN,
    COMPLETION_LOSS_MASK_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from tests.common.models import INKLING_2_MINI
from tests.common.tokenizers import load_cached_tokenizer

PROMPT = [{"role": "user", "content": "What is 17 * 23? Use the REPL."}]
TOOL_OUTPUT = "stdout: 391 (printed by the sandbox)"
MULTI_TURN = [
    {
        "role": "assistant",
        "content": "Let me compute it.",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "repl", "arguments": {"code": "17*23"}}}],
    },
    {"role": "tool", "tool_call_id": "c1", "content": TOOL_OUTPUT},
    {"role": "assistant", "content": "FINAL(391)"},
]
ASSISTANT_ONLY = [{"role": "assistant", "content": "FINAL(391)"}]


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(INKLING_2_MINI)


def _render(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=False)


def _ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _tokenize(tokenizer, row, max_completion_length=None):
    """The trainer's tokenize map over one rendered row."""
    return tokenize_offline_grpo_rows(
        {name: [value] for name, value in row.items()},
        [0],
        processing_class=tokenizer,
        max_prompt_length=None,
        max_completion_length=max_completion_length,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=resolve_eos_token_ids(tokenizer),
    )


def _rendered_row(tokenizer, completions):
    row = {"prompt": PROMPT, "completions": completions, "rewards": [float(i) for i in range(len(completions))]}
    return offline_script.render_offline_grpo_row(row, tokenizer, None, None)


def _turn_texts(tokenizer, messages):
    """Each completion turn's text, as the conversation rendered one message longer adds it."""
    rendered = [_render(tokenizer, PROMPT + messages[:count]) for count in range(len(messages) + 1)]
    return [
        (message["role"], longer[len(shorter) :])
        for message, shorter, longer in zip(messages, rendered[:-1], rendered[1:], strict=True)
    ]


def test_multi_turn_completion_trains_only_its_assistant_turns(tokenizer):
    out = _tokenize(tokenizer, _rendered_row(tokenizer, [MULTI_TURN, ASSISTANT_ONLY]))
    ids, mask = out["completion_input_ids"][0], out[COMPLETION_LOSS_MASK_COLUMN][0]
    assistant_tokens = sum(
        len(_ids(tokenizer, text)) for role, text in _turn_texts(tokenizer, MULTI_TURN) if role == "assistant"
    )

    assert len(mask) == len(ids)
    assert sum(mask) == assistant_tokens
    trained = tokenizer.decode([token for token, kept in zip(ids, mask, strict=True) if kept])
    assert TOOL_OUTPUT not in trained and "sandbox" not in trained
    assert "Let me compute it." in trained and "FINAL(391)" in trained and '"code":"17*23"' in trained
    assert TOOL_OUTPUT in tokenizer.decode([token for token, kept in zip(ids, mask, strict=True) if not kept])


def test_turn_tokens_concatenate_to_the_whole_conversation(tokenizer):
    """No template or tokenizer drift at a turn boundary: the turns tokenized alone are the completion's ids, and the
    prompt's and completion's ids are the whole conversation's."""
    out = _tokenize(tokenizer, _rendered_row(tokenizer, [MULTI_TURN, ASSISTANT_ONLY]))
    prompt_ids, completion_ids = out["prompt_input_ids"][0], out["completion_input_ids"][0]
    turns = [token for _, text in _turn_texts(tokenizer, MULTI_TURN) for token in _ids(tokenizer, text)]

    assert completion_ids == turns
    assert prompt_ids + completion_ids == _ids(tokenizer, _render(tokenizer, PROMPT + MULTI_TURN))


def test_assistant_only_completion_keeps_the_every_token_mask(tokenizer):
    row = _rendered_row(tokenizer, [ASSISTANT_ONLY, MULTI_TURN])
    out = _tokenize(tokenizer, row)
    assert out[COMPLETION_LOSS_MASK_COLUMN][0] == [1] * len(out["completion_input_ids"][0])

    # A row rendered to text without spans, as before the mask: no mask column, and the same ids.
    plain = _tokenize(tokenizer, {k: v for k, v in row.items() if k != COMPLETION_ASSISTANT_SPANS_COLUMN})
    assert COMPLETION_LOSS_MASK_COLUMN not in plain
    assert plain["completion_input_ids"] == out["completion_input_ids"]
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)([{k: v[i] for k, v in plain.items()} for i in range(2)])
    assert torch.equal(batch[COMPLETION_LOSS_MASK_COLUMN], batch["completion_attention_mask"])


def test_capped_completion_mask_follows_the_cut(tokenizer):
    cap = 12
    out = _tokenize(tokenizer, _rendered_row(tokenizer, [MULTI_TURN, ASSISTANT_ONLY]), max_completion_length=cap)
    full = _tokenize(tokenizer, _rendered_row(tokenizer, [MULTI_TURN, ASSISTANT_ONLY]))
    assert len(out["completion_input_ids"][0]) == cap
    assert out[COMPLETION_LOSS_MASK_COLUMN][0] == full[COMPLETION_LOSS_MASK_COLUMN][0][:cap]


def test_collators_keep_tool_tokens_attended_but_out_of_the_loss(tokenizer):
    out = _tokenize(tokenizer, _rendered_row(tokenizer, [MULTI_TURN, ASSISTANT_ONLY]))
    rows = [{k: v[i] for k, v in out.items()} for i in range(2)]
    mask = torch.tensor(out[COMPLETION_LOSS_MASK_COLUMN][0])
    width = len(out["completion_input_ids"][0])
    assert 0 < mask.sum() < width

    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(rows)
    assert batch["completion_attention_mask"][0, :width].all()
    assert torch.equal(batch[COMPLETION_LOSS_MASK_COLUMN][0, :width], mask)

    cp = OfflineGRPOCPDataCollatorWithPadding(pad_token_id=0, cp_size=1)(rows)
    prompt_width = len(out["prompt_input_ids"][0])
    labels = cp["labels"][0, prompt_width : prompt_width + width]
    assert torch.equal(labels != LABEL_IGNORE_INDEX, mask.bool())
    assert cp["attention_mask"][0, : prompt_width + width].all()


class RewritingTemplateTokenizer:
    """Drops an earlier assistant turn's reasoning once a later turn follows, as some templates do."""

    bos_token = None

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        last = len(messages) - 1
        return "".join(
            f"<|{m['role']}|>{m.get('reasoning_content', '') if i == last else ''}{m['content']}<|end|>"
            for i, m in enumerate(messages)
        )


def test_template_that_rewrites_an_earlier_turn_is_refused():
    completion = [
        {"role": "assistant", "reasoning_content": "think", "content": "call"},
        {"role": "tool", "content": "out"},
        {"role": "assistant", "content": "done"},
    ]
    with pytest.raises(ValueError, match="prefix invariant"):
        offline_script.render_offline_grpo_row(
            {"prompt": PROMPT, "completions": [completion], "rewards": [1.0]}, RewritingTemplateTokenizer(), None, None
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
