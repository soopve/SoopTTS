"""Capture Qwen3's fixed one-token computations, preserving native variable-length SDPA."""
from contextlib import contextmanager
from threading import Lock

from common12 import torch
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def _before_attention(block, hidden, position):
    a = block.self_attn
    h = block.input_layernorm(hidden)
    shape = (*h.shape[:-1], -1, a.head_dim)
    q = a.q_norm(a.q_proj(h).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(h).view(shape)).transpose(1, 2)
    v = a.v_proj(h).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position)
    return q, k, v


def _after_attention(block, residual, attention):
    y = block.self_attn.o_proj(attention.reshape(1, 1, -1).contiguous())
    h = residual + y
    return h + block.mlp(block.post_attention_layernorm(h))


class Decoder12:
    """Use only with the sequential X runner. The caller still owns the per-request cache."""

    @torch.inference_mode()
    def __init__(self, core, input_dtype=torch.float32):
        self.core = core
        self.net = n = core.backbone_llm
        self.layers = tuple(n.layers)
        self.owner = torch.cuda.current_stream()
        self.lock = Lock()
        self.calls = self.prefills = self.fallbacks = 0
        self.graphs = []
        self.projected = []
        self.buffers = []
        if (core.training or n.training or getattr(n.config, "_attn_implementation", None) != "sdpa"
                or len(self.layers) != n.config.num_hidden_layers or len(self.layers) != 28
                or n.has_sliding_layers or input_dtype not in (torch.float32, torch.bfloat16)
                or torch.is_autocast_enabled("cuda")
                or any(b.self_attn.layer_idx != i or b.training or b.self_attn.training
                       or b.self_attn.head_dim != 128 or b.self_attn.q_proj.weight.dtype != torch.bfloat16
                       for i,b in enumerate(self.layers))):
            raise ValueError("Expected a frozen 28-layer Qwen3 model with SDPA")
        self.input = torch.zeros((1, 1, 2048), dtype=input_dtype, device=self.owner.device)
        self.position = torch.zeros((1, 1), dtype=torch.long, device=self.input.device)
        side = torch.cuda.Stream(device=self.input.device)
        side.wait_stream(self.owner)
        with torch.cuda.stream(side), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self._build()
        self.owner.wait_stream(side)

    def _piece(self, body):
        # Keep each graph and all inter-graph outputs alive. No allocator pool aliasing.
        for _ in range(2):
            body()
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        try:
            value = body()
        finally:
            g.capture_end()
        g.replay()
        self.graphs.append(g)
        return value

    def _build(self):
        # First graph: RoPE and projections of layer zero.
        def start():
            pos = self.net.rotary_emb(self.input, self.position)
            return pos, _before_attention(self.layers[0], self.input, pos)
        self.rope, projected = self._piece(start)
        hidden = self.input
        self.residuals = []
        for i, block in enumerate(self.layers):
            self.residuals.append(hidden)
            self.projected.append(projected)
            q, k, v = projected
            if q.shape != (1, 16, 1, 128) or k.shape != v.shape or k.shape != (1, 8, 1, 128):
                raise ValueError("Unexpected Qwen3 grouped query attention layout")
            # Autocast SDPA returns BF16 like V, even when RoPE promotes Q/K to FP32.
            buf = torch.zeros((1, 1, 16, 128), device=q.device, dtype=v.dtype)
            self.buffers.append(buf)
            if i + 1 < len(self.layers):
                # Post-attention operations of layer i, plus layer i+1 up to its SDPA.
                def middle():
                    h = _after_attention(block, hidden, buf)
                    return h, _before_attention(self.layers[i+1], h, self.rope)
                hidden, projected = self._piece(middle)
            else:
                self.output = self._piece(
                    lambda: self.net.norm(_after_attention(block, hidden, buf)))
        if len(self.graphs) != 29:
            raise ValueError("Expected one more CUDA graph than attention layers")

    def _step(self, input_embeds, cache=None):
        # Always use Qwen's own prefill and resulting new DynamicCache.
        if cache is None:
            self.prefills += 1
            result, self.cache = self.original(input_embeds, cache=None)
            return result, self.cache
        if (cache is not self.cache or not isinstance(cache, DynamicCache)
                or input_embeds.shape != self.input.shape or input_embeds.device != self.input.device
                or input_embeds.dtype != self.input.dtype or not torch.is_inference_mode_enabled()
                or self.net.training or torch.cuda.current_stream() != self.owner
                or torch.is_autocast_enabled("cuda")):
            self.fallbacks += 1
            return self.original(input_embeds, cache=cache)
        length = cache.get_seq_length()
        if not isinstance(length, int) or length < 1:
            self.fallbacks += 1
            return self.original(input_embeds, cache=cache)
        self.position.fill_(length)
        self.input.copy_(input_embeds)
        # Same cache.update and Transformers SDPA as the original Qwen3Attention.
        # All actual keys, no padding, no mask for a single token in full attention.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for i, block in enumerate(self.layers):
                self.graphs[i].replay()
                q, k, v = self.projected[i]
                k, v = cache.update(k, v, i)
                a = block.self_attn
                y, _ = sdpa_attention_forward(a, q, k, v, None, dropout=0.0,
                                               scaling=a.scaling, sliding_window=a.sliding_window)
                if y.shape != self.buffers[i].shape or y.dtype != self.buffers[i].dtype:
                    raise ValueError("SDPA output layout differs from captured Qwen3")
                self.buffers[i].copy_(y)
            self.graphs[-1].replay()
        self.calls += 1
        return self.output.clone(), cache

    @contextmanager
    def installed(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("The Qwen decoder is already installed")
        c = self.core
        shadowed = "_backbone_one_step" in vars(c)
        self.original = c._backbone_one_step
        self.cache = None
        try:
            c._backbone_one_step = self._step
            yield self
        finally:
            if shadowed:
                c._backbone_one_step = self.original
            else:
                del c._backbone_one_step
            self.cache = self.original = None
            self.lock.release()
