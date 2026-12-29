"""Precision audit of the actual synthesis package from experiment 02."""
import os,sys,json,hashlib,time,collections
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'02_prepare'
sys.path.insert(0,str(PREV))
from common import PKG,ROOT,write,read,sha,filesizes,SIGNATURE,checked
PARTS=('fireredtts3_base','redae')
def area(key):
    if key.startswith('backbone_llm.'):
        if key.startswith('backbone_llm.embed_tokens.'):return 'text_embedding'
        if key.endswith(('_proj.weight','_proj.bias')):return 'llm_linear'
        return 'llm_other'
    return key.split('.')[0]

def audit():
    import torch
    from safetensors import safe_open
    report={}
    totals=collections.defaultdict(collections.Counter)
    for part in PARTS:
        path=PKG/part/'model.safetensors'
        assert sha(path)==read(PKG/'model.json')['parts'][part]['sha256']
        with safe_open(str(path),framework='pt',device='cpu') as f:
            for k in f.keys():
                x=f.get_tensor(k)
                assert x.dtype==torch.float32 and x.is_contiguous()
                n=x.numel()
                cnt=collections.Counter(values=n,tensors=1,bf16_changed=0,fp16_changed=0)
                for chunk in x.view(-1).split(2**21):
                    for name,dtype in (('bf16',torch.bfloat16),('fp16',torch.float16)):
                        recon=chunk.to(dtype).float()
                        cnt[name+'_changed']+=torch.count_nonzero(recon.view(torch.int32)!=chunk.view(torch.int32)).item()
                for name in ('bf16','fp16'):
                    cnt[name+'_lossless_values']=n if cnt[name+'_changed']==0 else 0
                assert k not in report
                report[k]=dict(area=area(k),part=part,**cnt)
                totals[area(k)].update(cnt)
                totals['all'].update(cnt)
        print(part,'checked',flush=True)
    write(HERE/'weights.json',dict(signature=SIGNATURE,totals=totals,weights=report))
    for name,c in sorted(totals.items()):print(name,dict(c))
if __name__=='__main__':audit()
