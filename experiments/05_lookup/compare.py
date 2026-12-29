"""Clean full-synthesis timings with no stage timers. Additional probes run separately."""
from cpu_vocab import CpuVocabBase,MixedBase,HERE5,torch
from bench import ROOT,read,write,checked,sha,digest,mem
import time,gc,sys
import soundfile as sf
import numpy as np
VOICES=('voice_a','voice_b')
# Each installation uses its own authorized voice profiles and locally
# computed stock-model hashes. No reference audio is packaged here.
_path = ROOT / "runtime_inputs" / "checks.json"
if not _path.is_file():
    raise FileNotFoundError("Run the local setup and reference check generator before synthesis.")
_rows = read(_path)
TESTS = [(r["tag"], r["voice"], r["text"]) for r in _rows]
REF = {r["tag"]: r for r in _rows}
if (len(TESTS) != 6 or len(REF) != 6 or len({(v,t) for _,v,t in TESTS}) != 6
        or any(r["voice"] not in VOICES or r["seed"] != 1234 or r["samples"] <= 0
               or not all(r["hashes"].get(k) for k in ("wave","latent","decoder"))
               for r in _rows)):
    raise ValueError("Expected six distinct local control utterances from the reference generator.")
ORIG = REF

def audio(y,p):
    t=time.perf_counter()
    x=y.detach().contiguous().cpu().numpy().reshape(-1)
    t1=time.perf_counter()
    x=x*min(1.,.985/float(np.max(abs(x))))
    t2=time.perf_counter()
    sf.write(p,x,24000,subtype='PCM_16')
    return dict(to_cpu_s=t1-t,normalize_s=t2-t1,write_s=time.perf_counter()-t2)

def capture(m):
    dec=m.redae.decode
    store={}
    def tap(x,*a,**kw):
        y,sr=dec(x,*a,**kw)
        store['latent']=x
        store['decoder']=y
        return y,sr
    m.redae.decode=tap
    return store

def check(tag,y,store):
    assert y.dtype==torch.float32
    hashes={k:digest(x) for k,x in dict(store,wave=y).items()}
    assert set(hashes)=={'latent','decoder','wave'}
    for k,h in hashes.items():
        assert h==REF[tag]['hashes'][k],(tag,k)
    store.clear()
    return hashes
