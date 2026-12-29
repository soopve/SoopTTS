"""Reduced resident MLP layout derived from the original CUDA prefetch kernels."""
import contextlib
from unittest.mock import patch
import torch
from fast19 import source,PAIRS,Proxy,compile_code,C1,C2,name,props

def shrink(w):
    N,P,T=w.shape
    assert (N,P,T) in [(96,1056,32),(32,3200,32)]
    s=3 if P==1056 else 10
    step=P//(s*4)
    keep=[step,step,step if s==3 else step-4,step-8]
    src=w.view(N,s,4,step,T)
    pieces=[]
    for i,count in enumerate(keep):
        assert not src[:,:,i,count:].contiguous().view(torch.int32).count_nonzero().item()
        pieces.append(src[:,:,i,:count])
    packed=torch.cat(pieces,2).view(-1,T)
    result=torch.cat([packed,w.new_zeros((8,T))])
    assert result.data_ptr()%128==0 and result.is_contiguous()
    # Exact inverse, including the sign of every zero.
    tiles=result[:-8].view(N,s,sum(keep),T)
    offset=0
    for j,n in enumerate(keep):
        restored=torch.cat([tiles[:,:,offset:offset+n],result[-8:][:step-n].expand(N,s,-1,T)],dim=2)
        assert torch.equal(restored.contiguous().view(torch.int32),src[:,:,j].contiguous().view(torch.int32))
        offset+=n
    return result

def src28(strategy):
    src=source(PAIRS)
    pos=src.index("void async19(")
    before,body=src[:pos],src[pos:]
    old="const float *w=W+(blockIdx.x*PARTS*4*STEP+start)*32;"
    assert body.count(old)==1 and body.count("w+j*TILE*32,lane")==2
    new="""static_assert(TILE==4);
    constexpr int LENGTH=(K==1024?344:308);
    const int loc=warp*STEP-((K==3072 && warp==3)?4:0);
    const int valid=TILES-(warp==3?2:((K==3072 && warp==2)?1:0));
    const float *w=W+((blockIdx.x*PARTS+blockIdx.y)*LENGTH+loc)*32;
    const float *zero=W+N*PARTS*LENGTH;"""
    body=body.replace(old,new)
    if strategy in ("share","split"):
        expr="(j<valid?w+j*TILE*32:zero)"
        if strategy=="split":
            # Only the last two issued loads need a predicate.
            a=body.index("    #pragma unroll 1")
            b=body.index("    // Drain",a)
            loop=body[a:b]
            tail=loop.replace("#pragma unroll 1","#pragma unroll").replace("int i=0;","int i=TILES-DEPTH-1;")
            tail=tail.replace("w+j*TILE*32,lane",expr+",lane")
            body=body[:a]+loop.replace("i<=TILES-DEPTH","i<=TILES-DEPTH-2")+tail+body[b:]
        else:
            body=body.replace("w+j*TILE*32,lane",expr+",lane")
    elif strategy=="skip":
        a=body.index("    #pragma unroll 1")
        b=body.index("    // Preserve",a)
        # Remove only trailing +0 times +0. Explicit +0 also handles a negative-zero accumulator.
        body=body[:a]+body[a:b].replace("TILES","valid")+"""
    if (valid<TILES) {
        #pragma unroll
        for(int i=0;i<6;++i){
            #pragma unroll
            for(int j=0;j<4;++j) acc[i][j]=__fadd_rn(acc[i][j],0.f);
        }
    }
""" + body[b:]
    else:raise ValueError(strategy)
    return before+body

@contextlib.contextmanager
def use28(layers,ws,p):
    with contextlib.ExitStack() as stk:
        for layer,(w1,w2) in zip(layers,ws,strict=True):
            for k,v in dict(w1=w1,w2=w2,p=p).items():stk.enter_context(patch.object(layer,k,v))
        yield
