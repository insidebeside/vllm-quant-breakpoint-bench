"""Chat-template-aware shared-prefix alignment for hybrid Mamba/Attention models under `kv_cache_dtype="fp8"`.

vLLM's automatic prefix caching only reuses *full* KV blocks. On hybrid models (e.g. Qwen3.8-27B) the hybrid
page-size aligner raises the attention block size from 832 to 1,600 tokens when `kv_cache_dtype="fp8"`, so an
unaligned shared system prefix leaves up to 1,599 tokens to be recomputed for every request. Padding the
*rendered* shared prefix (everything before the per-request user content, after the chat template is applied)
to an exact multiple of the block size restores full reuse (see the C1 causal ablation).

This mirrors the exact-prefix construction used in `scripts/modal_v3_runner.py` for the C1 ablation.
"""

from __future__ import annotations

from typing import Any

QUERY_BOUNDARY_MARKER = "QUERY_BOUNDARY_MARKER"
DEFAULT_PAD_UNITS: tuple[str, ...] = (" ok", " .", " a", "\n")


def rendered_prefix_tokens(tokenizer: Any, system_prefix: str, *, marker: str = QUERY_BOUNDARY_MARKER) -> int:
    """Token count of the shared prefix exactly as the server sees it (chat template applied, thinking disabled)."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prefix}, {"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if marker not in rendered:
        raise ValueError("chat template did not render the user boundary marker")
    head = rendered.split(marker, 1)[0]
    return len(tokenizer.encode(head, add_special_tokens=False))


def pad_prefix_for_hybrid_fp8_kv(
    tokenizer: Any,
    system_prefix: str,
    block_size: int = 1600,
    pad_units: tuple[str, ...] = DEFAULT_PAD_UNITS,
) -> str:
    """Return `system_prefix` padded so the rendered shared prefix is an exact multiple of `block_size` tokens.

    Padding is appended as short filler units that are verified token-by-token against the real tokenizer
    (a unit is only accepted if it grows the rendered prefix without overshooting, so BPE merges cannot
    silently break alignment). Raises `ValueError` if exact alignment cannot be reached.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    cur = rendered_prefix_tokens(tokenizer, system_prefix)
    target = -(-cur // block_size) * block_size
    if cur == target:
        return system_prefix

    text = system_prefix
    # Fast path: bulk-append the primary unit once and accept only if it lands exactly on the target.
    bulk = text + pad_units[0] * (target - cur)
    if rendered_prefix_tokens(tokenizer, bulk) == target:
        text, cur = bulk, target

    # Exact path: grow one verified unit at a time.
    while cur < target:
        for unit in pad_units:
            nxt = text + unit
            nxt_len = rendered_prefix_tokens(tokenizer, nxt)
            if cur < nxt_len <= target:
                text, cur = nxt, nxt_len
                break
        else:
            raise ValueError(f"cannot reach exact alignment: stuck at {cur} tokens (target {target})")

    final_len = rendered_prefix_tokens(tokenizer, text)
    assert final_len % block_size == 0, (final_len, block_size)
    return text
