"""Bounded X vs. segmented-Qwen smoke test. Run with the GPU lock from trial.sh."""
from contextlib import contextmanager, nullcontext
from common12 import *
from decode12 import Decoder12


@contextmanager
def trace(core):
    saved=[]
    shadowed="_backbone_one_step" in vars(core)
    fn=core._backbone_one_step
    def record(input_embeds,cache=None):
        out,kv=fn(input_embeds,cache=cache)
        saved.append((out.clone(),kv.get_seq_length()))
        return out,kv
    try:
        core._backbone_one_step=record
        yield saved
    finally:
        if shadowed:core._backbone_one_step=fn
        else:del core._backbone_one_step
