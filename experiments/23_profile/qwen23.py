"""Check single-token Qwen projections for bitwise equivalence."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "21_conv_prefetch"))
from fast21 import load21, torch
from fork16 import (branch_build, KV14, TESTS, capture, changed, check, checked,
                    digest, sync_time, timed, write)
from kv14 import Prefix
from qwen12 import trace
import decode12
import torch.nn.functional as F


MODES = dict(B="Reference", Q="joint QKV", M="joint gate/up", X="Q+M",
             D="direct SDPA with GQA", F="X+D")


class Direct(KV14):
    """Full attention, one query, only valid K/V. Keep the original variable-length prefill."""
    def _step(self, input_embeds, cache=None):
        if cache is None:
            return super()._step(input_embeds)
        if (cache is not self.cache or not isinstance(cache, Prefix) or self.net.training
                or input_embeds.shape != self.input.shape or input_embeds.dtype != self.input.dtype
                or input_embeds.device != self.input.device or torch.cuda.current_stream() != self.owner
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")):
            raise ValueError("Incompatible Qwen cache or stream")
        n = cache.length
        cache.ensure(n + 1)
        self.position.fill_(n)
        self.input.copy_(input_embeds)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for i, block in enumerate(self.layers):
                self.graphs[i].replay()
                q, k, v = self.projected[i]
                keys, values = cache.views[i]
                keys.narrow(2, n, 1).copy_(k)
                values.narrow(2, n, 1).copy_(v)
                out = F.scaled_dot_product_attention(
                    q, keys.narrow(2, 0, n+1), values.narrow(2, 0, n+1),
                    dropout_p=0.0, is_causal=False, scale=block.self_attn.scaling,
                    enable_gqa=True).transpose(1, 2)
                if out.dtype != self.buffers[i].dtype or out.shape != self.buffers[i].shape:
                    raise ValueError("GQA layout changed")
                self.buffers[i].copy_(out)
            self.graphs[-1].replay()
        self.calls += 1
        cache.length += 1
        return self.output.clone(), cache


def pack(layers):
    if not all(isinstance(l, torch.nn.Linear) and l.weight.dtype == torch.bfloat16
               and l.bias is None and l.weight.is_contiguous() for l in layers):
        raise ValueError("Only bias-free contiguous BF16 projections supported")
    return torch.cat([l.weight for l in layers]), tuple(l.out_features for l in layers)


@torch.inference_mode()
def build23(r, mode, packed=None):
    """Build on an idle runner. Only the captured graphs use the joint projections."""
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "B":
        return r.decoder12
    if packed is None:
        packed = {}
    for b in r.core.backbone_llm.layers:
        a, m = b.self_attn, b.mlp
        if mode in "QXF" and (b, "Q") not in packed:
            packed[b, "Q"] = pack((a.q_proj, a.k_proj, a.v_proj))
        if mode in "MXF" and (b, "M") not in packed:
            packed[b, "M"] = pack((m.gate_proj, m.up_proj))

    def before(b, hidden, position):
        a = b.self_attn
        w, sizes = packed[b, "Q"]
        q, k, v = F.linear(b.input_layernorm(hidden), w).split(sizes, dim=-1)
        shape = (1, 1, -1, a.head_dim)
        q = a.q_norm(q.view(shape)).transpose(1, 2)
        k = a.k_norm(k.view(shape)).transpose(1, 2)
        q, k = decode12.apply_rotary_pos_emb(q, k, *position)
        return q, k, v.view(shape).transpose(1, 2)

    def after(b, residual, attention):
        h = residual + b.self_attn.o_proj(attention.reshape(1, 1, -1).contiguous())
        w, sizes = packed[b, "M"]
        gate, up = F.linear(b.post_attention_layernorm(h), w).split(sizes, dim=-1)
        return h + b.mlp.down_proj(b.mlp.act_fn(gate) * up)

    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    # Preserve the parallel branches for unfused projections.
    # branch_build restores both module functions even on failed capture.
    with branch_build("X", *streams):
        if mode in "QXF":
            decode12._before_attention = before
        if mode in "MXF":
            decode12._after_attention = after
        cls = Direct if mode in "DF" else KV14
        dec = cls(r.core, input_dtype=r.embedding.dtype)
    dec.fork_streams = streams
    dec.packed23 = {k: p for k, p in packed.items()
                    if (k[1] == "Q" and mode in "QXF") or (k[1] == "M" and mode in "MXF")}
    dec.extra_bytes23 = sum(p[0].nbytes for p in dec.packed23.values())
    return dec


def load23q(mode):
    r = load21("B")
    r.decoder12 = build23(r, mode)
    return r


def collect(r, voice, text):
    seq = []
    # r.speak normally installs decoder12 itself. Record the inputs *inside* its context.
    from fast15 import GraphBase
    with r.decoder12.installed(), trace(r.core) as hidden:
        original = r.core._backbone_one_step
        def save(input_embeds, cache=None):
            seq.append(input_embeds.clone(memory_format=torch.preserve_format))
            return original(input_embeds, cache=cache)
        r.core._backbone_one_step = save
        y, sr = GraphBase.speak(r, voice, text)
    assert sr == 24000 and len(seq) == len(hidden) == 1 + y.numel() // 3840
    return seq, hidden, y


def replay(dec, seq, hidden):
    with dec.installed():
        cache, errors = None, []
        for x, (ref, length) in zip(seq, hidden, strict=True):
            out, cache = dec._step(x, cache)
            assert cache.length == length and out.shape == ref.shape and out.dtype == ref.dtype
            errors.append((out.contiguous().view(torch.int32) != ref.contiguous().view(torch.int32)).sum())
        return dict(errors=torch.stack(errors).tolist(), kv=digest(cache.kv[..., :cache.length, :]))
