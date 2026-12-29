"""Build a separate compact core while preserving the reference model."""
import json
from pathlib import Path
import sys, tempfile, shutil
import torch
from safetensors.torch import load_file, save_file
from codec8 import encode, decode, to_tf32
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"02_prepare"))
from common import read, write, sha, filesizes, SIGNATURE, PKG
TARGET=HERE/"compact_core"
SOURCE=HERE.parent/"03_precision/mixed_core"
FILE="model.safetensors"
KEYS={f"dit.blocks.{i}.conv.block.{j}.weight" for i in range(11) for j in (0,2)}
CONTROL="1f3112b2fa08a7f9dc5276ec1a52d26c4bb5244835c0152b74f28a22cae812b6"


@torch.inference_mode()
def build():
    torch.set_num_threads(4)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    if not __debug__ or sha(SOURCE/FILE)!=CONTROL:
        raise ValueError("Unexpected source checkpoint")
    before=read(SOURCE/"mixed.json")
    assert before["signature"]==SIGNATURE and before["sha256"]==CONTROL
    src=load_file(str(SOURCE/FILE))
    out=dict(src)
    offsets={}
    reports=[]
    for key in sorted(KEYS):
        w=src[key]
        out[key],offsets[key]=encode(w)
        raw=w.view(torch.int32)
        reports.append(dict(key=key, values=w.numel(), ties=int(((raw&8191)==4096).sum()),
                            negative_ties=int((((raw&8191)==4096)&(raw<0)).sum()),
                            different_even=int(((raw&16383)==4096).sum()),
                            different_trunc=int(((raw&8191)>=4096).sum()),
                            original_changed=int(((raw&8191)!=0).sum()),
                            offset=offsets[key],span=int((out[key].int()&32767).max())))
    assert sum(r["values"] for r in reports)==69206016
    with tempfile.TemporaryDirectory(dir=HERE,prefix="packing-") as tmp:
        dst=Path(tmp)/"compact_core"
        dst.mkdir()
        shutil.copyfile(SOURCE/"config.json",dst/"config.json")
        save_file(out,str(dst/FILE),metadata={"format":"pt","codec":"tf32-offset-v1"})
        tensors=load_file(str(dst/FILE))
        assert set(tensors)==set(src)
        for k,v in tensors.items():
            if k in KEYS:
                expected=to_tf32(src[k])
                data=decode(v,offsets[k])
            else:
                data,expected=v,src[k]
            assert data.dtype==expected.dtype and data.shape==expected.shape
            assert torch.equal(data.view(torch.uint8),expected.view(torch.uint8)),k
        meta=dict(codec="tf32-offset-v1",offsets=offsets,signature=SIGNATURE,source_sha256=CONTROL,
                  sha256=sha(dst/FILE),config_sha256=sha(dst/"config.json"),file_bytes=(dst/FILE).stat().st_size)
        write(dst/"codec.json",meta)
        dst.rename(TARGET)
    s=read(SOURCE.parent/"pack.json")
    shared=s["shared"]
    total=filesizes(TARGET)+shared
    report=dict(source_total=s["mixed"],shared=shared,compact=total,difference=s["mixed"]-total,
                source_file_bytes=(SOURCE/FILE).stat().st_size,meta=meta,tensors=len(tensors),
                stats=reports,source_equivalent="effective TF32 for conv filters only, raw for all other tensors")
    write(HERE/"pack.json",report)
    print("Verified",len(tensors),"keys",len(KEYS),"encoded filters. Bytes",s["mixed"],"->",total)


if __name__=="__main__":
    build()
