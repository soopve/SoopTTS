"""Bounded search for bitwise-equivalent FP32 matrix products in the MLP."""
from gpu13 import *


def name(k,c,pre,u):
    return f"m{k}_{c}_{int(pre)}_{u}"


def make(configs):
    src=(HERE13/"matrix13.cu").read_text()
    for k,c,pre,u in configs:
        src+=f'\nextern "C" __global__ void {name(k,c,pre,u)}(const float*x,const float*w,float*s){{multiply<{k},{c},{u},{int(pre)}>(x,w,s);}}\n'
    return compile_code(src)


def pack_weights(w,pre):
    if not pre:return w.t().contiguous()
    n,k=w.shape
    n,s,l=mat_cfg(k)
    pad=(l+31)//32*32
    indices=torch.arange(s*pad,device=w.device)
    local=(indices%pad)//(pad//4)*8+(indices%(pad//4))//8*32+indices%8
    ix=indices//pad*l+local
    x=w.t().index_select(0,ix.clamp_max(k-1))
    return x.masked_fill(((ix>=k)|(local>=l)).unsqueeze(1),0.).contiguous()


def launch(p,x,w,b,config):
    k,c,pre,u=config
    n,s,l=mat_cfg(k)
    if pre:
        a=torch.empty((s*((l+31)//32)*32,24),device=x.device)
        p.launch(f"pack{k}",(a.numel()//768,1,1),256,x,a)
    else:
        a=x.view(24,k).t().contiguous()
    sums=torch.empty((s,24,n),device=x.device)
    out=torch.empty(2,12,n,device=x.device)
    p.launch(name(*config),(n//32,s,1),128,a,w,sums)
    p.launch(f"final{k}",(n*24//256,1,1),256,sums,b,out)
    return out


def bench(base,run,refs):
    z=run()
    errs=[changed(a,b) for a,b in zip(refs,z,strict=True)]
    row=dict(errors=errs)
    if not any(errs):
        g,ys=graph(run)
        logs=[[],[]]
        for i in range(8):
            for j in ((0,1) if i%2==0 else (1,0)):
                logs[j].append(10*measure((base,g)[j],9,1)[0])
        row.update(post=[changed(a,b) for a,b in zip(refs,ys,strict=True)],times=logs[1],ref=logs[0],
                   ms=median(logs[1]),ref_ms=median(logs[0]))
    return row
