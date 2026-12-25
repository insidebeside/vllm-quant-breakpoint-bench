"""Tests for chat-template-aware hybrid fp8 KV prefix alignment."""

from __future__ import annotations

import pytest

from bench.prefix_alignment import pad_prefix_for_hybrid_fp8_kv, rendered_prefix_tokens


class _WordTokenizer:
    """Whitespace tokenizer with a ChatML-like template (header tokens count toward the shared prefix)."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        parts = [f"<|im_start|>{m['role']} {m['content']} <|im_end|>" for m in messages]
        return " ".join(parts) + " <|im_start|>assistant"

    def encode(self, text, add_special_tokens=False):
        return text.split()


class _MergingTokenizer(_WordTokenizer):
    """Tokenizer where ' ok ok' merges into a single token, forcing the verified fallback path."""

    def encode(self, text, add_special_tokens=False):
        return text.replace("ok ok", "okok").split()


@pytest.mark.parametrize("tok_cls", [_WordTokenizer, _MergingTokenizer])
@pytest.mark.parametrize("n_words", [1, 15, 16, 37])
def test_pad_prefix_aligns_rendered_prefix_exactly(tok_cls, n_words):
    tok = tok_cls()
    base = " ".join(f"w{i}" for i in range(n_words))
    out = pad_prefix_for_hybrid_fp8_kv(tok, base, block_size=16)
    assert out.startswith(base)
    assert rendered_prefix_tokens(tok, out) % 16 == 0
    # Never pads more than one block
    assert rendered_prefix_tokens(tok, out) - rendered_prefix_tokens(tok, base) < 16


def test_pad_prefix_rejects_bad_block_size():
    with pytest.raises(ValueError):
        pad_prefix_for_hybrid_fp8_kv(_WordTokenizer(), "x", block_size=0)
