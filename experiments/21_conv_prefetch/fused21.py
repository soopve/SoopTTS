"""Overlap the independent 64-channel groups, then add their two accumulators in one CTA."""
import triton
import triton.language as tl


@triton.jit
def _pair(X,W,B,Y,OUT,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,KIND:tl.constexpr,
          TRACE:tl.constexpr,ORDER:tl.constexpr):
    pid=tl.program_id(0)
    if ORDER:
        i=pid%(32//BM)*BM+tl.arange(0,BM)
        j=pid//(32//BM)*BN+tl.arange(0,BN)
    else:
        i=pid//(1024//BN)*BM+tl.arange(0,BM)
        j=pid%(1024//BN)*BN+tl.arange(0,BN)
    s=tl.arange(0,2)
    a=tl.full((BM,BN),0.,tl.float32)
    b=tl.full((BM,BN),0.,tl.float32)
    acc=tl.full((2,BM,BN),0.,tl.float32)
    for t in range(0,1536,BK):
        k=t+tl.arange(0,BK)
        pos=t//64%3
        ch=t//192*128+t%64+tl.arange(0,BK)
        f=i%12+pos-1
        if KIND==0:
            ptr=X+(i[:,None]+pos-1)*1024+ch[None,:]
            mask=((i<24)&(f>=0)&(f<12))[:,None]
            x0=tl.load(ptr,mask,0.)
            x1=tl.load(ptr+64,mask,0.)
            p=W+k[:,None]*1024+j[None,:]
            w0=tl.load(p)
            w1=tl.load(p+1536*1024)
            x0=((x0.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
            x1=((x1.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
            a=tl.dot(x0,w0,a,input_precision="tf32")
            b=tl.dot(x1,w1,b,input_precision="tf32")
        else:
            ptr=X+(i[None,:,None]+pos-1)*1024+ch[None,None,:]+s[:,None,None]*64
            mask=((i<24)&(f>=0)&(f<12))[None,:,None]
            x=tl.load(ptr,mask,0.)
            w=tl.load(W+s[:,None,None]*1572864+k[None,:,None]*1024+j[None,None,:])
            x=((x.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
            acc=tl.dot(x,w,acc,input_precision="tf32")
    y=i[:,None]*1024+j[None,:]
    bias=tl.load(B+j)
    if KIND==0:
        if TRACE:
            tl.store(Y+y,a,i[:,None]<24)
            tl.store(Y+y+24576,b,i[:,None]<24)
        z=a+b
    else:
        if TRACE:tl.store(Y+s[:,None,None]*24576+y[None,:,:],acc,i[None,:,None]<24)
        if KIND==1:z=tl.sum(acc,axis=0)
        else:
            u,v=tl.split(tl.permute(acc,(1,2,0)))
            z=u+v
    tl.store(OUT+y,z+bias[None,:],i[:,None]<24)
