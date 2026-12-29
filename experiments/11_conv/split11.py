"""Reorder the filters at load time for two independent FP32 accumulators."""
from common11 import *
from convprobe import rounded
import triton
import triton.language as tl


def split64(rows):
    # Input [...,3,1024] in kernel-position,channel order.
    n=rows.numel()//3072
    return rows.reshape(n,3,8,2,64).permute(3,0,2,1,4).contiguous().view(2,n,1536)


def pack(w,kind):
    v=split64(nhwc(w))
    if kind in ("F","T"):
        return (v if kind=="F" else v.transpose(1,2).contiguous()),0
    if kind not in ("I","J"):raise ValueError(kind)
    bits=v.view(torch.int32)
    mag=(bits>>13)&0x3ffff
    lo=int(mag.min())
    assert (bits&8191).count_nonzero()==0 and int(mag.max())-lo<=32767
    code=((mag-lo)|((bits>>16)&32768)).to(torch.int16)
    assert changed((((code.int()&32767)+lo)<<13|((code.int()&32768)<<16)).view(torch.float32),v)==0
    return (code if kind=="I" else code.transpose(1,2).contiguous()),lo


@triton.jit
def _mat(A,W,Y,lo, BM:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr, packed:tl.constexpr,
         trans:tl.constexpr, direct:tl.constexpr):
    tile=tl.program_id(0)
    start=tl.program_id(1)
    s=tl.program_id(2)
    i=start*BM+tl.arange(0,BM)
    j=tile*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for t in range(0,1536,BK):
        k=t+tl.arange(0,BK)
        if direct:
            pos=t//64%3
            ch=t//192*128+s*64+t%64+tl.arange(0,BK)
            frame=i%12+pos-1
            x=tl.load(A+(i[:,None]+pos-1)*1024+ch[None,:],
                      ((i<24)&(frame>=0)&(frame<12))[:,None],0.)
        else:
            x=tl.load(A+s*24*1536+i[:,None]*1536+k[None,:],i[:,None]<24,0.)
        if trans:
            w=tl.load(W+s*1024*1536+k[:,None]*1024+j[None,:])
        else:
            w=tl.trans(tl.load(W+s*1024*1536+j[:,None]*1536+k[None,:]))
        if packed:
            q=w.to(tl.int32)
            y=(((q&32767)+lo)<<13)|((q&32768)<<16)
            w1=y.to(tl.float32,bitcast=True)
        else:
            w1=w
        if direct:
            x=((x.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
        acc=tl.dot(x,w1,acc,input_precision="tf32")
    tl.store(Y+s*24*1024+i[:,None]*1024+j[None,:],acc,i[:,None]<24)


@triton.jit
def _finish(Y,B,Out):
    i=tl.program_id(0)*256+tl.arange(0,256)
    a=tl.load(Y+i)
    b=tl.load(Y+24576+i)
    c=tl.load(B+i%1024)
    tl.store(Out+i,(a+b)+c)


def mat(x,weights,bias,kind,params,direct=True):
    w,lo=weights
    bm,bn,bk,warps,stages=params
    y=torch.empty(2,24,1024,dtype=torch.float32,device=x.device)
    out=torch.empty(2,12,1024,dtype=torch.float32,device=x.device)
    _mat[(1024//bn,triton.cdiv(24,bm),2)](x,w,y,lo,bm,bn,bk,kind in ("I","J"),kind in ("T","J"),
             direct,num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    _finish[(96,)](y,bias,out,enable_fp_fusion=False)
    return out


def unfold(x):
    return split64(rounded(F.pad(x,(0,0,1,1)).unfold(1,3,1).transpose(-1,-2),"away"))
