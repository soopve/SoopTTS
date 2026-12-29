"""Stage either losslessly scaled half storage or two 16-bit words from consecutive K groups."""
import torch
import triton
import triton.language as tl


def narrow(w,kind):
    if kind<4 or kind>=7:
        # Exact powers of two. Fall back to full width for any unrepresentable tensor.
        z=(w*32768.).half()
        extra=0
        if not torch.equal((z.float()/32768.).view(torch.int32),w.view(torch.int32)):
            if kind!=10:return w
            # A zero word can mark a single exception in a nonzero filter.
            miss=(z.float()/32768.).view(torch.int32)!=w.view(torch.int32)
            if miss.count_nonzero().item()!=1 or (w==0.).any().item():raise ValueError("Retest filter")
            extra=w[miss].item()
            z[miss]=0.
            restored=torch.where(z==0.,extra,z.float()/32768.)
            if not torch.equal(restored.view(torch.int32),w.view(torch.int32)):
                raise ValueError("Filter reconstruction failed")
        if kind<4:return z
        pair=z.view(2,24,2,32,1024).permute(0,1,3,4,2).contiguous()
        return pair.view(torch.int32).view(2,768,1024),extra
    # For arbitrary offsets keep a fixed point per tensor. Pair consecutive 32-element K halves.
    u=w.view(torch.int32)
    mag=(u>>13)&262143
    lo=int(mag.min())
    assert int(mag.max())-lo<=32767
    code=((mag-lo)|((u>>16)&32768)).to(torch.int16)
    restored=(((code.int()&32767)+lo)<<13)|((code.int()&32768)<<16)
    assert torch.equal(restored,u)
    if kind==4:return code,lo
    pair=code.view(2,24,2,32,1024).permute(0,1,3,4,2).contiguous()
    return pair.view(torch.int32).view(2,768,1024),lo


@triton.jit
def _restore(q,extra,SPECIAL:tl.constexpr):
    a=q.to(tl.int16).to(tl.float16,bitcast=True).to(tl.float32)
    b=(q>>16).to(tl.int16).to(tl.float16,bitcast=True).to(tl.float32)
    u=a*0.000030517578125
    v=b*0.000030517578125
    if SPECIAL:
        u=tl.where(a==0.,extra,u)
        v=tl.where(b==0.,extra,v)
    return u,v


@triton.jit
def _unpack(Q,OUT,extra,SPECIAL:tl.constexpr):
    i=tl.program_id(0)*256+tl.arange(0,256)
    u,v=_restore(tl.load(Q+i),extra,SPECIAL)
    j=i//32768*65536+i%32768
    tl.store(OUT+j,u)
    tl.store(OUT+j+32768,v)


def unpack(z,extra):
    x=torch.empty((2,1536,1024),device=z.device,dtype=torch.float32)
    _unpack[(6144,)](z,x,extra,extra!=0,enable_fp_fusion=False)
    return x


@triton.jit
def _stream(A,W,Y,lo,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,KIND:tl.constexpr):
    s=tl.program_id(2)
    i=tl.program_id(1)*BM+tl.arange(0,BM)
    j=tl.program_id(0)*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for t in range(0,1536,BK):
        pos=t//64%3
        ch=t//192*128+s*64+t%64+tl.arange(0,BK)
        f=i%12+pos-1
        x=tl.load(A+(i[:,None]+pos-1)*1024+ch[None,:],((i<24)&(f>=0)&(f<12))[:,None],0.)
        x=((x.to(tl.int32,bitcast=True)+4096)&-8192).to(tl.float32,bitcast=True)
        if KIND<=4:
            k=t+tl.arange(0,BK)
            q=tl.load(W+s*1536*1024+k[:,None]*1024+j[None,:])
            if KIND==0:
                v=q.to(tl.float32)*0.000030517578125
            elif KIND==1:
                v=(q.to(tl.float32).to(tl.int32,bitcast=True)-(15<<23)).to(tl.float32,bitcast=True)
            elif KIND==2:
                v=tl.inline_asm_elementwise("cvt.f32.f16 $0,$1;",constraints="=f,h",args=[q],dtype=tl.float32,is_pure=True,pack=1)*0.000030517578125
            elif KIND==3:
                v=q.to(tl.float32)
            else:
                c=q.to(tl.int32)
                v=((((c&32767)+lo)<<13)|((c&32768)<<16)).to(tl.float32,bitcast=True)
            acc=tl.dot(x,v,acc,input_precision="tf32")
        else:
            k=t//2+tl.arange(0,32)
            q=tl.load(W+s*768*1024+k[:,None]*1024+j[None,:])
            if KIND==7 or KIND==10:
                u,v=_restore(q,lo,KIND==10)
            elif KIND>=8:
                u=q.to(tl.int16).to(tl.float16,bitcast=True).to(tl.float32)
                v=(q>>16).to(tl.int16).to(tl.float16,bitcast=True).to(tl.float32)
            else:
                u=((((q&32767)+lo)<<13)|((q&32768)<<16)).to(tl.float32,bitcast=True)
                v=(((((q>>16)&32767)+lo)<<13)|(q&-2147483648)).to(tl.float32,bitcast=True)
            if KIND==5 or KIND>=7:
                x0,x1=tl.split(tl.permute(tl.reshape(x,(BM,2,32)),(0,2,1)))
                if KIND==9:
                    x0=x0*0.000030517578125
                    x1=x1*0.000030517578125
                acc=tl.dot(x0,u,acc,input_precision="tf32")
                acc=tl.dot(x1,v,acc,input_precision="tf32")
            else:
                w=tl.reshape(tl.permute(tl.join(u,v),(2,0,1)),(64,BN))
                acc=tl.dot(x,w,acc,input_precision="tf32")
    if KIND==3 or KIND==8:acc=acc*0.000030517578125
    tl.store(Y+s*24576+i[:,None]*1024+j[None,:],acc,i[:,None]<24)
