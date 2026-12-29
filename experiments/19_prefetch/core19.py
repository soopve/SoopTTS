"""Shared MLP kernels with weight prefetching."""
from pathlib import Path
import sys,ctypes
from statistics import median
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16_bandwidth"))
from fast16 import build,prepare_prompts,load16,VOICES
from fast15 import (torch,make15,build_x,group15,TESTS,real_examples,graph,measure,checked,
                    write,changed,digest,read)
from fast13 import HERE13,FastMLP,Stage,build_program,gsrc
from gpu13 import compile_code,drv
from dit16 import trajectory,compare


def name(k,c):
    return f"pref{k}_"+"_".join(str(i) for i in c)


def source(pairs):
    s=(HERE13/"matrix13.cu").read_text()+(HERE13/"tune13.cu").read_text()+gsrc+(HERE13/"fused13.cu").read_text()
    s+=(HERE/"pipeline19.cu").read_text()
    if any(c[0]==5 for k,c in pairs):s+=(HERE/"async19.cu").read_text()
    for k,c in pairs:
        m,*args=c
        if m==5:fn="async19"
        elif m==6:
            fn="tuned"
            args=[32,4,8,0]
        else:
            fn="ahead19"
            d,u=args
            assert m in (0,1,2,3,4) and d>0 and u>0
            assert (88 if k==1024 else 80)%(u if m in (0,4) else d)==0
            args=[m,d,u]
        par=",".join(map(str,[k]+args))
        s+=f'\nextern "C" __global__ void {name(k,c)}(const float*x,const float*w,float*s){{{fn}<{par}>(x,w,s);}}\n'
    return s


def props(p,key):
    attrs={}
    for n,idx in [("regs",4),("local",3),("shared",1)]:
        v=ctypes.c_int()
        assert drv.cuFuncGetAttribute(ctypes.byref(v),idx,p.get(key))==0
        attrs[n]=v.value
    return attrs


class Proxy:
    """Change only the mm1024 and mm3072 launches; no effect on graph replay dispatch."""
    def __init__(self,p,base,c1,c2):
        self.p,self.base=p,base
        self.map={"mm1024":name(1024,c1),"mm3072":name(3072,c2)}
    def launch(self,key,grid,threads,*args):
        if key in self.map:return self.p.launch(self.map[key],grid,threads,*args)
        return self.base.launch(key,grid,threads,*args)


def wrap(stage,proxy):
    import copy
    alt=copy.copy(stage)
    alt.p=proxy
    return alt


@torch.inference_mode()
def make_h(model,shared=True):
    r=make15(model,"C",shared=shared)
    r.decoder12=build(r,"X")
    r._encode=prepare_prompts(r,VOICES)
    return r
