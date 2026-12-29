"""Compare independent BF16 Qwen projections in the decoder, one request at a time."""
from contextlib import contextmanager
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "15_qkv"))
from fast15 import (GraphBase, KV14, TESTS, audio, capture, changed, check, checked,
                    digest, load15, sha, sync_time, torch, write)
import decode12
from qwen12 import trace

MODES = "CGQX"


@contextmanager
def branch_build(mode, side_k, side_v):
    """Change only graph capture and warmup. Use the owner stream to fork and join."""
    orig_before = decode12._before_attention
    orig_after = decode12._after_attention

    def before(block, hidden, position):
        a = block.self_attn
        h = block.input_layernorm(hidden)
        shape = (*h.shape[:-1], -1, a.head_dim)
        main = torch.cuda.current_stream()
        # All three projections consume h. Join both child streams before
        # returning, including during capture. V needs no normalization.
        side_k.wait_stream(main)
        side_v.wait_stream(main)
        with torch.cuda.stream(side_k):
            k = a.k_norm(a.k_proj(h).view(shape)).transpose(1, 2)
        with torch.cuda.stream(side_v):
            v = a.v_proj(h).view(shape).transpose(1, 2)
        q = a.q_norm(a.q_proj(h).view(shape)).transpose(1, 2)
        main.wait_stream(side_k)
        q, k = decode12.apply_rotary_pos_emb(q, k, *position)
        main.wait_stream(side_v)
        return q, k, v

    def after(block, residual, attention):
        y = block.self_attn.o_proj(attention.reshape(1, 1, -1).contiguous())
        h = residual + y
        z = block.post_attention_layernorm(h)
        mlp = block.mlp
        main = torch.cuda.current_stream()
        side_k.wait_stream(main)
        with torch.cuda.stream(side_k):
            up = mlp.up_proj(z)
        gate = mlp.act_fn(mlp.gate_proj(z))
        main.wait_stream(side_k)
        return h + mlp.down_proj(gate * up)

    try:
        if mode in "QX":
            decode12._before_attention = before
        if mode in "GX":
            decode12._after_attention = after
        yield
    finally:
        decode12._before_attention = orig_before
        decode12._after_attention = orig_after


def build(r, mode):
    if mode not in {"G", "Q", "X"}:
        raise ValueError(mode)
    # KV14 inherits the 29-piece builder from Decoder12. Keep the same
    # autocast, weights, attention, residual additions and unmodified prefill.
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    with branch_build(mode, *streams):
        dec = KV14(r.core, input_dtype=r.embedding.dtype)
    dec.fork_streams = streams
    assert len(dec.graphs) == 29
    return dec


def timed(dec, seq):
    with dec.installed():
        start = sync_time()
        _, cache = dec._step(seq[0])
        split = sync_time()
        for x in seq[1:]:
            _, cache = dec._step(x, cache)
        end = sync_time()
    return dict(prefill_ms=1000*(split-start), decode_ms=1000*(end-split),
                total_ms=1000*(end-start))
