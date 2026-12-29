"""Reorder CTAs sharing one filter. Keep reduction order and exact unpacking from compact21."""
import contextlib, compact21
from unittest.mock import patch
from compact21 import triton,tl,_restore

@triton.jit
def _near(A,W,Y,lo,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,KIND:tl.constexpr,
          NEAR:tl.constexpr, CACHE:tl.constexpr):
    s=tl.program_id(2)
    a=tl.program_id(1)
    b=tl.program_id(0)
    if NEAR:
        pid=a*(1024//BN)+b
        a=pid%2
        b=pid//2
    i=a*BM+tl.arange(0,BM)
    j=b*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for t in range(0,1536,BK):
        pos=t//64%3
        ch=t//192*128+s*64+t%64+tl.arange(0,BK)
        f=i%12+pos-1
        x=tl.load(A+(i[:,None]+pos-1)*1024+ch[None,:],((i<24)&(f>=0)&(f<12))[:,None],0.)
        x=((x.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
        k=t//2+tl.arange(0,32)
        q=tl.load(W+s*768*1024+k[:,None]*1024+j[None,:],cache_modifier=CACHE)
        u,v=_restore(q,lo,KIND==10)
        x0,x1=tl.split(tl.permute(tl.reshape(x,(BM,2,32)),(0,2,1)))
        acc=tl.dot(x0,u,acc,input_precision="tf32")
        acc=tl.dot(x1,v,acc,input_precision="tf32")
    tl.store(Y+s*24576+i[:,None]*1024+j[None,:],acc,i[:,None]<24)

class Wrap:
    def __init__(self,opts):self.opts=opts
    def __getitem__(self,grid):
        return lambda *a,**kw:_near[grid](*a,*self.opts,**kw)

@contextlib.contextmanager
def setup(convs,opt):
    bm,bn,w,dep,near,cg=opt
    assert bm==16 or not near
    kernel=Wrap((near,".cg" if cg else "")) if near or cg else compact21._stream
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(compact21,"_stream",kernel))
        for c in convs:
            stack.enter_context(patch.object(c,"cfg",("half",bm,bn,64,w,dep,10)))
        yield
