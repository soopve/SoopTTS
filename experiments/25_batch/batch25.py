"""Batch uses one thread, six independent streams and one frozen model."""
from contextlib import ExitStack
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"24_norm"))
from fast24 import CFG, Runner24, predict
from common24 import (GraphBase, torch, install, build_x, rope_patch, _single_decode,
                      VOICES, TESTS, compare, checked, write)
from norm23 import KV14, norm, rotate, decode12
from half15 import Batch512
from lt12 import workspace
from pipe16 import Lane
from modes16 import Synthesizer, WIDTH


class First(Runner24):
    cfg24=CFG


class Replica(GraphBase):
    """Capture a separate graph on the shared read-only weights."""
    cfg24=CFG

    def __init__(self,source):
        self.fast13=source.fast13
        self.fast14=source.fast14
        self.qkv=copy(source.qkv)
        assert self.qkv.plan is None
        self.qkv.work=workspace()
        self.qkv.plan=Batch512(self.qkv.work,"direct")
        try:
            assert self.qkv.plan.valid(self.qkv.algo)
            super().__init__(source.model,"T")
            torch.cuda.synchronize()
        finally:
            self.qkv.close()

    def _body(self):
        self.fixed.predict=lambda pair,i,compact:predict(self,pair,i,compact)
        return super()._body()


def decoder(r):
    # Keep fused RMSNorm and RoPE. Never create fork16 child
    # streams in the concurrent one-token decode graphs.
    with ExitStack() as stack:
        def replace(m,cast=False):
            stack.enter_context(patch.object(m,"forward",lambda x:norm(m,x,cast)))
        stack.enter_context(patch.object(decode12,"apply_rotary_pos_emb",rotate))
        for b in r.core.backbone_llm.layers:
            replace(b.input_layernorm,True)
            replace(b.post_attention_layernorm,True)
            replace(b.self_attn.q_norm)
            replace(b.self_attn.k_norm)
        replace(r.core.backbone_llm.norm)
        dec=KV14(r.core,input_dtype=r.embedding.dtype)
    assert len(dec.graphs)==29 and not hasattr(dec,"fork_streams")
    return dec


def with_profiles(r,profiles):
    original=r.encoder
    r.prompt_hits=0
    def cached(z):
        for key,value in profiles:
            if z is key:
                r.prompt_hits+=1
                return value
        return original(z)
    return cached


def isolated(lanes):
    assert len(lanes)==WIDTH==6
    assert len({lane.stream.cuda_stream for lane in lanes})==WIDTH
    runners=[l.r for l in lanes]
    for get in (lambda r:r.qkv.work,lambda r:r.output,lambda r:r.embedding,
                lambda r:r.decoder12.input,lambda r:r.decoder12.position,lambda r:r.noise,
                *(lambda r,i=i:r.inputs[i] for i in range(3))):
        assert len({get(r).data_ptr() for r in runners})==WIDTH
    for get in (lambda r:r.model,lambda r:r.fast13,lambda r:r.fast14,lambda r:r.qkv.fused):
        assert len({id(get(r)) for r in runners})==1
    assert len({id(l.gen) for l in lanes})==WIDTH
    assert len({id(l.r.graph) for l in lanes})==WIDTH
    assert len({id(l.r.decoder12) for l in lanes})==WIDTH


def init_batch25(self):
    if not __debug__ or torch.cuda.get_device_capability()!=(8,6):
        raise RuntimeError("Use the tested GPU with assertions enabled")
    from soop_languages import DEFAULT_LANGUAGE
    self._known={(v,t,1234,DEFAULT_LANGUAGE):tag for tag,v,t in TESTS}
    assert len(self._known)==WIDTH
    self._lanes=[]
    model=install(build_x())
    self.redae_hook=model.redae.decoder.qwen3.register_forward_pre_hook(_single_decode,with_kwargs=True)
    # Capture in order. Keep angles on the shared encoder, but the
    # optimization must never touch the variable-length voice profiles.
    with rope_patch(model.tts_core.patch_encoder):
        for i in range(WIDTH):
            stream=torch.cuda.Stream()
            stream.wait_stream(self._stream)
            with torch.cuda.stream(stream):
                r=Replica(self._lanes[0].r) if i else First(model,"C")
                r.decoder12=decoder(r)
                self._lanes.append(Lane(r))
            torch.cuda.synchronize()
    isolated(self._lanes)
    profiles=[]
    encode=self._lanes[0].r.encoder
    for v in VOICES:
        _,z,_=model.profile(v)
        emb=encode(z)
        compare(emb,encode(z))
        profiles.append((z,emb))
    for lane in self._lanes:
        lane.r.encoder=with_profiles(lane.r,profiles)
    self._batch_group(list(self._known))
    assert all(l.r.prompt_hits==1 and not l.r.decoder12.fallbacks for l in self._lanes)


def load_batch():
    return Synthesizer("batch")
