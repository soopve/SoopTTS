"""Vary the two TF32 convolutions while preserving Mish and the FP32 sum order."""
from pathlib import Path
import sys,copy,re
from statistics import median,fmean
HERE21=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE21.parent/"20_projection"))
from fast20 import Runner20, load20
from core20 import (torch,TESTS,checked,write,read,changed,compile_code,props,graph,measure,
                    trajectory,compare,real_examples,group15,replay_check,build_x,build,prepare_prompts,VOICES)
from split11 import _mat,_finish
from fast15 import affine
import triton
import triton.language as tl

BASE=("base",16,32,64,2,4)


@triton.jit
def _pipeline(A,W,Y,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,PACK:tl.constexpr,
              ORDER:tl.constexpr,CACHE:tl.constexpr):
    # The two groups use independent accumulators and mask their own boundaries.
    pid=tl.program_id(0)
    nt:tl.constexpr=1024//BN
    mt:tl.constexpr=32//BM
    if ORDER==1:
        tile=pid//mt%nt
        start=pid%mt
        s=pid//(nt*mt)
    elif ORDER==2:
        tile=pid//(2*mt)
        start=pid%mt
        s=pid//mt%2
    else:
        tile=pid%nt
        start=pid//nt%mt
        s=pid//(nt*mt)
    i=start*BM+tl.arange(0,BM)
    n=tl.arange(0,BN)
    j=tile*BN+n
    acc=tl.full((BM,BN),0.,tl.float32)
    for t in range(0,1536,BK):
        k=t+tl.arange(0,BK)
        pos=t//64%3
        ch=t//192*128+s*64+t%64+tl.arange(0,BK)
        f=i%12+pos-1
        x=tl.load(A+(i[:,None]+pos-1)*1024+ch[None,:],((i<24)&(f>=0)&(f<12))[:,None],0.)
        if PACK:
            ptr=W+(s*nt+tile)*1536*BN+k[:,None]*BN+n[None,:]
        else:
            ptr=W+s*1536*1024+k[:,None]*1024+j[None,:]
        if CACHE:
            w=tl.load(ptr,cache_modifier=".cg")
        else:
            w=tl.load(ptr)
        x=((x.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
        acc=tl.dot(x,w,acc,input_precision="tf32")
    tl.store(Y+s*24576+i[:,None]*1024+j[None,:],acc,i[:,None]<24)


def symbol(cfg):
    return "conv21_"+"_".join(map(str,cfg))


def program(configs):
    text=""
    for group in sorted({cfg[0] for cfg in configs}):
        text+="\n"+(HERE21/f"{group}21.cu").read_text()+"\n"
    for cfg in configs:
        args=",".join(map(str,cfg[1:]))
        text+=f'\nextern "C" __global__ void {symbol(cfg)}(const float*x,const float*w,float*y){{{cfg[0]}21<{args}>(x,w,y);}}\n'
    return compile_code(text)


def pack(w,cfg):
    assert w.shape==(2,1536,1024) and w.dtype==torch.float32 and w.is_contiguous()
    if cfg[0]=="warp":
        return w.view(2,192,2,4,64,2,8).permute(0,4,1,6,3,2,5).contiguous()
    if cfg[0]=="half":
        from compact21 import narrow
        return narrow(w,cfg[6])
    if cfg[0]=="tile" and cfg[6]:
        n=cfg[2]
        return w.view(2,1536,1024//n,n).transpose(1,2).contiguous()
    return w


def details(k):
    ptx=k.asm["ptx"]
    cp=[s.strip() for s in ptx.splitlines() if "cp.async" in s]
    return dict(regs=k.n_regs,spills=k.n_spills,shared=k.metadata.shared,mma=ptx.count("mma.sync"),
                cp=sum(".shared.global" in l for l in cp),commits=ptx.count("cp.async.commit_group"),
                waits=sorted(set(re.findall(r"cp\.async\.wait_group\s+(\d+)",ptx))))


def mat(x,w,b,cfg,p=None,trace=None,info=None):
    if cfg[0]=="half" and torch.is_tensor(w) and w.dtype==torch.float32:cfg=BASE
    out=torch.empty_like(x)
    if cfg[0]=="fused":
        from fused21 import _pair
        _,bm,bn,bk,nw,depth,kind,order=cfg
        y=x.new_empty((2,24,1024)) if trace is not None else out
        kernel=_pair[((1024//bn)*(32//bm),)](x,w,b,y,out,bm,bn,bk,kind,trace is not None,order,
                                              num_warps=nw,num_stages=depth,enable_fp_fusion=False)
        if trace is not None:trace.extend([y,out])
        if info is not None:info.update(details(kernel))
        return out
    y=x.new_empty((2,24,1024))
    if cfg[0]=="warp":
        p.launch(symbol(cfg),(64,2,1),32,x,w,y)
        if info is not None:info.update(props(p,symbol(cfg)))
    else:
        typ,bm,bn,bk,nw,depth,*opt=cfg
        opts=dict(num_warps=nw,num_stages=depth,enable_fp_fusion=False)
        if typ=="base":
            kernel=_mat[(1024//bn,32//bm,2)](x,w,y,0,bm,bn,bk,False,True,True,**opts)
        elif typ=="tile":
            kernel=_pipeline[(2*(1024//bn)*(32//bm),)](x,w,y,bm,bn,bk,*opt,**opts)
        elif typ=="half":
            from compact21 import _stream
            z,lo=w if isinstance(w,tuple) else (w,0)
            if opt[0]==10 and lo==0:opt=[7]
            kernel=_stream[(1024//bn,32//bm,2)](x,z,y,lo,bm,bn,bk,*opt,**opts)
        else:raise ValueError(typ)
        if info is not None:info.update(details(kernel))
    _finish[(96,)](y,b,out,enable_fp_fusion=False)
    if trace is not None:trace.extend([y,out])
    return out


class Conv21(torch.nn.Module):
    def __init__(self,conv,cfg,p):
        super().__init__()
        self.act=conv.act
        self.cfg,self.p=cfg,p
        for i in ("1","2"):
            packed=pack(getattr(conv,"w"+i),cfg)
            if isinstance(packed,tuple):
                packed,offset=packed
                setattr(self,"offset"+i,offset)
            self.register_buffer("w"+i,packed)
            setattr(self,"b"+i,getattr(conv,"b"+i))
        self.eval()

    def first(self,x,trace=None):
        w=(self.w1,self.offset1) if hasattr(self,"offset1") else self.w1
        return mat(x,w,self.b1,self.cfg,self.p,trace)

    def second(self,x,trace=None):
        w=(self.w2,self.offset2) if hasattr(self,"offset2") else self.w2
        return mat(x,w,self.b2,self.cfg,self.p,trace)

    def forward(self,x,mask=None):
        if (mask is not None or x.shape!=(2,12,1024) or x.dtype!=torch.float32 or not x.is_contiguous()
                or x.device!=self.w1.device or torch.is_autocast_enabled("cuda") or self.training):
            raise ValueError("Unsupported convolution input")
        return self.second(self.act(self.first(x)))
