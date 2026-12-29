"""Check single-token RMSNorm and RoPE during CUDA graph capture."""
from contextlib import ExitStack
from unittest.mock import patch
import sys

from qwen23 import (HERE, TESTS, KV14, branch_build, capture, check, checked, collect,
                    decode12, digest, load21, replay, sync_time, timed, torch, write)
import triton
import triton.language as tl

MODES = dict(B="Reference", R="RoPE", N="RMSNorm", X="R+N",
             C="X with shared BF16 inputs to QKV and gate/up")


@triton.jit
def _rms(X, V, W, Y, EPS:tl.constexpr, K:tl.constexpr, BF:tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, 128)
    a = i * 128 + j
    x = tl.load(X + a).to(tl.float32)
    v = tl.load(V + i // (K // 128)).to(tl.float32)
    z = x * tl.rsqrt(v + EPS)
    if BF:
        z = z.to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + a % K).to(tl.float32)
    tl.store(Y + a, w * z)


def norm(mod, x, cast):
    k = x.size(-1)
    w = mod.weight
    assert k in (128, 2048) and x.numel() in (1024, 2048)
    assert x.is_contiguous() and w.is_contiguous() and w.numel() == k
    assert all(t.dtype in (torch.float32, torch.bfloat16) for t in (x, w))
    # Use exactly the same PyTorch mean reduction and its original shape.
    v = x.float().pow(2).mean(-1, keepdim=True)
    dtype = torch.bfloat16 if cast else torch.promote_types(x.dtype, w.dtype)
    y = torch.empty_like(x, dtype=dtype)
    _rms[(x.numel()//128,)](x, v, w, y, mod.variance_epsilon, k, x.dtype == torch.bfloat16,
                            num_warps=1, enable_fp_fusion=False)
    return y


@triton.jit
def _rotate(Q, K, C, S, U, V, BF:tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, 128)
    p = j ^ 64
    c = tl.load(C + j).to(tl.float32)
    s = tl.load(S + j).to(tl.float32)
    if i < 16:
        x = tl.load(Q + i*128 + j).to(tl.float32)
        y = tl.load(Q + i*128 + p).to(tl.float32)
    else:
        x = tl.load(K + (i-16)*128 + j).to(tl.float32)
        y = tl.load(K + (i-16)*128 + p).to(tl.float32)
    a = x * c
    b = tl.where(j < 64, -y, y) * s
    if BF:
        a = a.to(tl.bfloat16).to(tl.float32)
        b = b.to(tl.bfloat16).to(tl.float32)
    z = a + b
    if i < 16:
        tl.store(U + i*128 + j, z)
    else:
        tl.store(V + (i-16)*128 + j, z)


def rotate(q, k, c, s):
    assert q.shape == (1,16,1,128) and k.shape == (1,8,1,128)
    assert c.numel() == s.numel() == 128 and q.dtype == k.dtype and c.dtype == s.dtype
    assert all(t.is_contiguous() and t.dtype in (torch.float32, torch.bfloat16) for t in (q,k,c,s))
    dtype = torch.promote_types(q.dtype, c.dtype)
    u, v = torch.empty_like(q, dtype=dtype), torch.empty_like(k, dtype=dtype)
    _rotate[(24,)](q, k, c, s, u, v, dtype == torch.bfloat16,
                   num_warps=1, enable_fp_fusion=False)
    return u, v


@torch.inference_mode()
def build_norm(r, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "B":
        return r.decoder12
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    with branch_build("X", *streams), ExitStack() as stack:
        def replace(m, cast=False):
            stack.enter_context(patch.object(m, "forward", lambda x: norm(m, x, cast)))
        if mode in "RXC":
            stack.enter_context(patch.object(decode12, "apply_rotary_pos_emb", rotate))
        if mode in "NXC":
            for b in r.core.backbone_llm.layers:
                # Only branch inputs are autocast to BF16. Never cast the residual path.
                replace(b.input_layernorm, mode == "C")
                replace(b.post_attention_layernorm, mode == "C")
                replace(b.self_attn.q_norm)
                replace(b.self_attn.k_norm)
            replace(r.core.backbone_llm.norm)
        dec = KV14(r.core, input_dtype=r.embedding.dtype)
    dec.fork_streams = streams
    assert len(dec.graphs) == 29
    return dec
