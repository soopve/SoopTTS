"""Single-request inference with parallel CUDA streams. Build while the model is idle."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"15_qkv"))
from fast15 import load15, torch, VOICES, changed
from fork16 import build


@torch.inference_mode()
def prepare_prompts(r, voices):
    # Fixed, unmodified voice profiles only. A reloaded profile falls back to its own encoder.
    values=[]
    for v in voices:
        _,x,_=r.model.profile(v)
        encoded=r.encoder(x)
        assert changed(encoded,r.encoder(x))==0
        values.append((x,encoded))
    orig=r._encode
    def reuse(x):
        if r.pending is None:
            for key,y in values:
                if key is x:
                    r.prompt_hits+=1
                    return y
        return orig(x)
    r.prompt_hits=0
    r.prompt_bytes=sum(y.nbytes for _,y in values)
    return reuse


@torch.inference_mode()
def load16(mode="H",voices=VOICES):
    if mode not in ("C","G","Q","X","H"):raise ValueError(mode)
    voices=(voices,) if isinstance(voices,str) else tuple(voices)
    r=load15("C",voices)
    if mode!="C":
        r.decoder12=build(r,"X" if mode=="H" else mode)
    if mode=="H":
        r._encode=prepare_prompts(r,voices)
    return r
