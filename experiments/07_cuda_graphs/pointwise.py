"""Optional T variant. Combine pointwise CUDA work while keeping separate FP32 rounding."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from fast import Constants


@triton.jit
def _rope_pair(Q, K, Cos, Sin, OutQ, OutK, N: tl.constexpr):
    # Linear projections are [batch, 12, 16, 64]. Write [batch, 16, 12, 64].
    i = tl.program_id(0) * N + tl.arange(0, N)
    channel = i % 64
    time = i // 64 % 12
    head = i // 768 % 16
    row = i // 12288
    j = row * 12288 + time * 1024 + head * 64 + channel
    c = tl.load(Cos + i % 768)
    s = tl.load(Sin + i % 768)
    q = tl.load(Q + j)
    k = tl.load(K + j)
    q2 = tl.load(Q + (j ^ 1))
    k2 = tl.load(K + (j ^ 1))
    rotated_q = tl.where(channel % 2 == 0, -q2, q2)
    rotated_k = tl.where(channel % 2 == 0, -k2, k2)
    tl.store(OutQ + i, (q * c) + (rotated_q * s))
    tl.store(OutK + i, (k * c) + (rotated_k * s))


@triton.jit
def _affine(X, M, A, Out, ms: tl.constexpr, a0: tl.constexpr, a1: tl.constexpr,
            x1: tl.constexpr, x2: tl.constexpr, residual: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0) * N + tl.arange(0, N)
    b = i // 12288
    t = i // 1024 % 12
    d = i % 1024
    x = tl.load(X + b * 12288 + t * x1 + d * x2)
    m = tl.load(M + b * ms + d)
    a = tl.load(A + b * a0 + t * a1 + d)
    if residual:
        result = a + (m * x)
    else:
        result = (x * m) + a
    tl.store(Out + i, result)


def affine(x, m, a, residual=False):
    if (x.shape != (2, 12, 1024) or x.stride(0) != 12288 or m.shape != (2, 1, 1024)
            or a.shape != (2, 12 if residual else 1, 1024)
            or any(t.dtype != torch.float32 for t in (x, m, a))
            or a.stride(2) != 1 or m.stride(2) != 1):
        raise ValueError("Unsupported DiT affine layout")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _affine[(96,)](x, m, a, out, m.stride(0), a.stride(0), a.stride(1) if residual else 0,
                   x.stride(1), x.stride(2), residual, 256, enable_fp_fusion=False)
    return out


class Fused(Constants):
    def attend(self, a, x, compact):
        q, k, v = a.to_q(x), a.to_k(x), a.to_v(x)
        if (a.heads != 16 or any(t.shape != (2, 12, 1024) or not t.is_contiguous()
                or t.dtype != torch.float32 for t in (q, k)) or not self.cos.is_contiguous()
                or not self.sin.is_contiguous()):
            raise ValueError("Unsupported RoPE layout")
        qr = torch.empty((2, 16, 12, 64), device=x.device, dtype=q.dtype)
        kr = torch.empty_like(qr)
        _rope_pair[(96,)](q, k, self.cos, self.sin, qr, kr, 256, enable_fp_fusion=False)
        v = v.view(2, 12, 16, 64).transpose(1, 2)
        y = F.scaled_dot_product_attention(qr, kr, v, attn_mask=None, dropout_p=0., is_causal=False)
        y = y.transpose(1, 2).reshape(2, 12, 1024).to(q.dtype)
        return a.to_out[1](a.to_out[0](y))

    def predict(self, pair, step, compact):
        d = self.dit
        x = d.in_proj(pair)
        blocks, shift, gain = self.params[step]
        for b, (sa, ma, ga, sm, mm, gm, sc, mc, gc) in zip(d.blocks, blocks, strict=True):
            attn = self.attend(b.attn, affine(b.norm1(x), ma, sa), compact)
            x = affine(attn, ga, x, True)
            conv = b.conv(affine(b.norm2(x), mc, sc), mask=None)
            x = affine(conv, gc, x, True)
            x = affine(b.mlp(affine(b.norm3(x), mm, sm)), gm, x, True)
        final = d.final_layer
        return final.linear(affine(final.norm_final(x), gain, shift))
