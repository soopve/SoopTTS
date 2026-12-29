"""Isolate the DiT output projection from the validated Live graph."""
from pathlib import Path
import sys
from statistics import median,fmean
HERE20=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE20.parent/"19_prefetch"))
from fast19 import Runner19,load19,build_x,build,prepare_prompts,VOICES
from core19 import (torch,TESTS,checked,write,read,changed,compile_code,props,graph,measure,
                    trajectory,compare,real_examples,group15,HERE13)
from fast15 import linear_input,replay_check
from kernel14 import pack14,HERE14


def key(c):
    return "proj20_"+"_".join(map(str,c))


def program(configs):
    src=(HERE13/"matrix13.cu").read_text()+(HERE14/"output14.cu").read_text()
    src+="\n"+(HERE20/"async20.cu").read_text()+"\n"
    for cfg in configs:
        mode,t,c,p,k,d,m=cfg
        direct={"async":0,"direct":1,"pad":5}[mode]
        assert 24%m==0 and 1024%t==0 and 8%p==0 and (m*t)%(32*c)==0
        par=",".join(map(str,cfg[1:]))
        if p==8:
            for res in (0,1):
                sym=key(cfg) if res else key(cfg)+"_raw"
                src+=f'\nextern "C" __global__ void {sym}(const float*x,const float*w,float*s,const float*b,const float*g,const float*y,int st){{async20<{par},{res},{direct}>(x,w,s,b,g,y,st);}}\n'
        else:
            src+=f'\nextern "C" __global__ void {key(cfg)}(const float*x,const float*w,float*s){{async20<{par},false,{direct}>(x,w,s);}}\n'
    for p in {c[3] for c in configs if c[3]!=8}:
        for res in (0,1):
            src+=f'\nextern "C" __global__ void end20_{p}_{res}(const float*s,const float*b,const float*g,const float*x,float*y,int stride){{finish_out<{p},{res}>(s,b,g,x,y,stride);}}\n'
    return compile_code(src)


class Layer:
    def __init__(self,base,p,cfg):
        self.cfg=cfg
        self.p=p
        mode,t,c,warps,k,d,m=cfg
        self.b=base.b
        self.w=base.w.transpose(0,1).reshape(1024,1024).view(1024,1024//t,t).transpose(0,1).contiguous() if t!=base.w.shape[2] else base.w

    def run(self,y,gate,x,trace=None):
        mode,t,c,warps,k,d,m=self.cfg
        if (y.shape!=(2,12,1024) or x.shape!=y.shape or gate.shape!=(2,1,1024) or gate.stride(-1)!=1
                or not x.is_contiguous() or not y.is_contiguous() or torch.is_autocast_enabled("cuda")
                or any(v.device!=self.w.device or v.dtype!=torch.float32 for v in (y,gate,x))):
            raise ValueError("Unsupported attention input")
        z=torch.empty_like(y)
        if mode=="async":
            a=y.new_empty((1024,24))
            self.p.launch("permute_out",(32,1,1),256,y,a)
        else:a=y
        if warps==8:
            def fused(dst,suffix=""):
                self.p.launch(key(self.cfg)+suffix,(1024//t,1,24//m),256,a,self.w,dst,self.b,gate,x,gate.stride(0))
            fused(z)
            if trace is not None:
                v=torch.empty_like(z)
                fused(v,"_raw")
                trace.extend([v,z,None])
            return z
        s=y.new_empty((8//warps,24,1024))
        self.p.launch(key(self.cfg),(1024//t,8//warps,24//m),32*warps,a,self.w,s)
        self.p.launch(f"end20_{warps}_1",(96,1,1),256,s,self.b,gate,x,z,gate.stride(0))
        if trace is not None:
            v=torch.empty_like(z)
            self.p.launch(f"end20_{warps}_0",(96,1,1),256,s,self.b,gate,x,v,gate.stride(0))
            trace.extend([v,z,s])
        return z
