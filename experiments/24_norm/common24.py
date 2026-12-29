"""Preserve the reference inference path outside the DiT blocks."""
from pathlib import Path
import sys
from statistics import median
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"23_profile"))
from fast23 import (torch, load23, install, build_x, Runner20, prepare_prompts,
                    VOICES, rope_patch, build_norm, _single_decode)
from core21 import (TESTS, checked, write, graph, measure, trajectory, real_examples,
                    group15, replay_check, compare, changed)
from fast15 import affine, sdpa, linear_input, GraphBase, digest, sync_time
from bench7 import count_nodes


def prepare(r):
    assert hasattr(r,"prefetch19") and hasattr(r,"attrs20")
    r.decoder12=build_norm(r,"C")
    r._encode=prepare_prompts(r,VOICES)
    r.no_kv23=r.model.redae.decoder.qwen3.register_forward_pre_hook(_single_decode,with_kwargs=True)
    return r
