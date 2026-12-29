"""One RoPE launch per PatchEncoder layer during graph capture."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from statistics import median
import sys
from patch23 import (torch, load21, graph, measure, compare, observe, real_examples,
                     TESTS, replay_check, HERE23, checked, write)
from fireredtts3.llm.rotary_embedding import rotate_half
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _joint23(Q,K,C,S,U,V):
    # Input [1,5,16,64] in storage. Return contiguous [1,16,5,64] like cat.
    i = tl.program_id(0)
    j = tl.arange(0,64)
    pos = i % 5
    head = i // 5
    start = pos*1024 + head*64
    c = tl.load(C + pos*64 + j)
    s = tl.load(S + pos*64 + j)
    q = tl.load(Q + start + j)
    k = tl.load(K + start + j)
    q2 = tl.load(Q + start + (j ^ 1))
    k2 = tl.load(K + start + (j ^ 1))
    u = q*c + tl.where(j % 2 == 0, -q2, q2)*s
    v = k*c + tl.where(j % 2 == 0, -k2, k2)*s
    tl.store(U + i*64 + j, u)
    tl.store(V + i*64 + j, v)


def joint(q,k,c,s):
    assert q.shape == k.shape == (1,16,5,64) and c.numel()==s.numel()==320
    assert q.stride()[1:]==k.stride()[1:]==(64,1024,1)
    assert c.is_contiguous() and s.is_contiguous()
    assert all(x.device==q.device and x.dtype==torch.float32 for x in (q,k,c,s))
    u,v = q.new_empty(q.shape), k.new_empty(k.shape)
    _joint23[(80,)](q,k,c,s,u,v,num_warps=1,enable_fp_fusion=False)
    return u,v


@contextmanager
def rope_patch(enc):
    """Construct a single frozen runner under this context, keep angles alive after exit."""
    assert len(enc.blocks)==8 and not enc.training and not hasattr(enc,"angles23")
    cache = []
    def wrap(attn):
        assert attn.heads==16 and attn.inner_dim==1024
        def forward(x,mask=None,rope=None):
            assert x.shape==(1,5,1024) and x.dtype==torch.float32 and mask is None
            f,scale = rope
            assert f.shape==(1,5,64) and isinstance(scale,(int,float)) and scale==1.
            f = f.unsqueeze(1)
            if not cache:
                assert not torch.cuda.is_current_stream_capturing()
                cache.extend((f.cos().contiguous(),f.sin().contiguous()))
            q,k,v = [mod(x).view(1,5,16,64).transpose(1,2)
                     for mod in (attn.to_q,attn.to_k,attn.to_v)]
            q,k = joint(q,k,*cache)
            y = F.scaled_dot_product_attention(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False)
            y = y.transpose(1,2).reshape(1,5,1024).to(q.dtype)
            return attn.to_out[1](attn.to_out[0](y))
        return forward
    with ExitStack() as stack:
        for b in enc.blocks:
            stack.enter_context(patch.object(b.attn,"forward",wrap(b.attn)))
        yield
        assert len(cache)==2
        enc.angles23 = tuple(cache)
