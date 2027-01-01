"""Single-stream inference for the trained four-frame preset."""
from pathlib import Path
import sys
from threading import Lock
from contextlib import contextmanager

HERE7 = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE7.parent / "05_lookup"))
from baseline import load_baseline, VOICES
from fireredtts3.llm.rotary_embedding import rotate_half
import torch
import torch.nn.functional as F


def grid(device):
    t = torch.linspace(0, 1, 11).to(device)
    return 1 - torch.cos(t * .5 * torch.pi)


class Constants:
    """Immutable CUDA tensors retained for the lifetime of the captured graph."""
    def __init__(self, c):
        self.dit = d = c.dit
        angles, scale = d.rotary_embed.forward_from_seq_len(12)
        if (scale != 1. or angles.shape != (1, 12, 64) or angles.dtype != torch.float32
                or len(d.blocks) != 11 or any(b.attn.inner_dim != b.attn.heads * 64 for b in d.blocks)):
            raise ValueError("Expected full 64-dimensional RoPE without XPos")
        angles = angles.unsqueeze(1)
        self.cos, self.sin = angles.cos(), angles.sin()
        ts = grid(angles.device)
        self.deltas = (ts[1:] - ts[:-1]).view(10, 1, 1, 1).unbind()
        self.params = []
        for row in c.schedule:
            blocks = []
            for values in row[:-1]:
                chunks = values.chunk(9, -1)
                blocks.append(tuple(1 + v if i in (1, 4, 7) else v for i, v in enumerate(chunks)))
            shift, scale = row[-1].chunk(2, -1)
            self.params.append((blocks, shift, 1 + scale))

    def rotate(self, x, compact):
        left = x * self.cos
        right = rotate_half(x) * self.sin
        if compact:
            # Original cat with an empty suffix materializes a contiguous tensor.
            return (left + right).contiguous()
        return torch.cat((left * 1. + right * 1., x[..., 64:]), -1)

    def attend(self, a, x, compact):
        q, k, v = (p(x).view(2, 12, a.heads, 64).transpose(1, 2)
                   for p in (a.to_q, a.to_k, a.to_v))
        q, k = self.rotate(q, compact), self.rotate(k, compact)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0., is_causal=False)
        y = y.transpose(1, 2).reshape(2, 12, a.inner_dim).to(q.dtype)
        return a.to_out[1](a.to_out[0](y))

    def predict(self, pair, step, compact):
        d = self.dit
        x = d.in_proj(pair)
        blocks, shift, gain = self.params[step]
        for b, (sa, ma, ga, sm, mm, gm, sc, mc, gc) in zip(d.blocks, blocks, strict=True):
            x = x + ga * self.attend(b.attn, b.norm1(x) * ma + sa, compact)
            x = x + gc * b.conv(b.norm2(x) * mc + sc, mask=None)
            x = x + gm * b.mlp(b.norm3(x) * mm + sm)
        final = d.final_layer
        return final.linear(final.norm_final(x) * gain + shift)


class GraphBase:
    """Own the model, work buffers and graph. Only speak() is the public synthesis API."""
    @torch.inference_mode()
    def __init__(self, model, mode="F", *, inspect_nodes=False):
        c = model.tts_core
        if (mode not in ("G", "C", "F", "T") or c.training or len(c.schedule) != 10
                or (c.history_length, c.patch_size, c.redae_dim) != (8, 4, 64)
                or torch.is_autocast_enabled("cuda") or torch.get_default_dtype() != torch.float32):
            raise ValueError("Expected evaluation mode, CUDA FP32 and 10 steps")
        self.model, self.mode = model, mode
        self.lock = Lock()
        self.core = c
        self.schedule = c.schedule
        self.origin = c._flow_one_step
        self.encoder = c.patch_encoder.forward
        self.owner = torch.cuda.current_stream()
        self.device = self.owner.device
        self.inputs = tuple(torch.zeros(shape, device=self.device) for shape in
                            ((1, 8, 64), (1, 3, 1024), (1, 512)))
        self.noise = torch.zeros((1, 4, 64), device=self.device)
        self.ts = grid(self.device)
        if mode == "T":
            from pointwise import Fused
            self.fixed = Fused(c)
        else:
            self.fixed = Constants(c) if mode != "G" else None
        self.grid_checked = False
        self.in_generate = False
        self.pending = None
        self.calls = 0
        # Warm up libraries on a side stream before capture. No random draws here.
        side = torch.cuda.Stream()
        side.wait_stream(self.owner)
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body()
        self.owner.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph(keep_graph=inspect_nodes)
        with torch.cuda.graph(self.graph, stream=side):
            self.output, self.embedding = self._body()
        if inspect_nodes:
            self.graph.instantiate()

    def _body(self):
        c = self.core
        hist, backbone, speaker = self.inputs
        xt = torch.cat([hist, self.noise], dim=1)
        cond = torch.cat([backbone.repeat_interleave(4, dim=1),
                          speaker.unsqueeze(1).repeat(1, 12, 1)], dim=-1)
        compact = self.mode in ("F", "T")
        if compact:
            pair = torch.cat([torch.cat([xt, cond], 2), torch.cat([xt, cond * 0], 2)], 0)
        for i in range(10):
            if not compact:
                pair = torch.cat([torch.cat([xt, cond], 2), torch.cat([xt, cond * 0], 2)], 0)
            if self.fixed is None:
                dt = self.ts[i + 1] - self.ts[i]
                pred = c._predict(pair, self.schedule[i])
            else:
                dt = self.fixed.deltas[i]
                pred = self.fixed.predict(pair, i, compact)
            pos, neg = pred.chunk(2, dim=0)
            if compact:
                pos, neg = pos[:, -4:], neg[:, -4:]
            v = 3. * pos - 2. * neg
            xt[:, -4:] = xt[:, -4:] + dt.view(-1, 1, 1) * v[:, -4:]
            if compact and i != 9:
                pair[:, -4:, :64].copy_(xt[:, -4:])
        patch = xt[:, -4:]
        return patch, self.encoder(patch)

    def _flow(self, hist_latents, backbone_cond, spk_cond, t_span, inference_cfg):
        # Only installed around the unmodified Base.generate, which builds the same grid.
        if (self.pending is not None or inference_cfg != 2. or t_span.shape != (11,)
                or self.core.schedule is not self.schedule or self.core.training
                or torch.is_autocast_enabled("cuda") or torch.cuda.current_stream() != self.owner
                or torch.get_default_dtype() != torch.float32):
            raise RuntimeError("Graph preset, stream or schedule changed")
        for dst, src in zip(self.inputs, (hist_latents, backbone_cond, spk_cond), strict=True):
            if src.shape != dst.shape or src.device != dst.device or src.dtype != dst.dtype:
                raise ValueError((src.shape, src.device, src.dtype, dst.shape, dst.device, dst.dtype))
            dst.copy_(src)
        if self.mode == "G":
            self.ts.copy_(t_span)
        elif self.in_generate and not self.grid_checked:
            # Verify the grid from the real Base.generate once, during warmup.
            if t_span.dtype != self.ts.dtype or not torch.equal(t_span, self.ts):
                raise ValueError("Time grid differs from captured preset")
            self.grid_checked = True
        # One fresh draw per patch on the caller's CUDA stream, outside capture.
        torch.randn(1, 4, 64, out=self.noise)
        self.graph.replay()
        self.calls += 1
        self.pending = self.output.clone()
        return self.pending

    def _encode(self, x):
        # The reference prompt always takes the normal encoder path.
        if self.pending is None:
            return self.encoder(x)
        if x is not self.pending:
            raise RuntimeError("Unexpected patch order")
        self.pending = None
        return self.embedding.clone()

    @contextmanager
    def _installed(self):
        with self.lock:
            c = self.core
            if c._flow_one_step != self.origin or c.patch_encoder.forward != self.encoder:
                raise RuntimeError("Model already wrapped")
            try:
                c._flow_one_step = self._flow
                c.patch_encoder.forward = self._encode
                self.in_generate = True
                yield
                if self.pending is not None:
                    raise RuntimeError("Missing patch encoding")
            finally:
                c._flow_one_step = self.origin
                c.patch_encoder.forward = self.encoder
                self.in_generate = False
                self.pending = None

    @torch.inference_mode()
    def speak(self, voice, text, *, steps=10, cfg=2., seed=1234, language="Ukrainian"):
        if steps != 10 or cfg != 2. or torch.cuda.current_stream() != self.owner:
            raise ValueError("Graph preset requires 10 steps, CFG 2 and its original stream")
        with self._installed():
            return self.model.speak(voice, text, steps=10, cfg=2., seed=seed, language=language)


def load_fast(voices=VOICES, mode="F"):
    return GraphBase(load_baseline(voices), mode)
