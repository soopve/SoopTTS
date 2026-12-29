"""S = one exact CUDA kernel, C = two kernels with cuBLASLt and one fused epilogue."""
from common15 import *
from kernel15 import One15,program,layout
from half15 import Half15

SINGLE=(8,32,2,16)
DOUBLE=("direct",1,"joint",128)


def group15(core,mode,reference=None):
    if mode=="C":return Half15(core,*DOUBLE,group=reference)
    if mode!="S":raise ValueError(mode)
    own=reference is None
    if own:reference=QKV(core)
    try:
        result=One15(reference,SINGLE,program([SINGLE],grouped=True),grouped=True)
        if own:
            fx=Fused(core)
            h=torch.arange(24576,device="cuda",dtype=torch.float32).sin().view(2,12,1024)
            for b,p in zip(core.dit.blocks,fx.params[0][0],strict=True):
                a=b.attn
                x=affine(h,p[1],p[0])
                original=reference.project(a,x)
                raw=[]
                got=result.run(fx,a,layout(result.p,h,p[1],p[0]),raw)
                if changed(raw[0],original) or any(changed(v,z) for v,z in zip(got,rotate(fx,original),strict=True)):
                    raise ValueError("The fused QKV kernel failed bitwise verification.")
        return result
    finally:
        if own:reference.close()


def projection(group,fx,a,h,m,s,trace=None):
    u=layout(group.p,h,m,s) if isinstance(group,One15) else affine(h,m,s)
    return group.run(fx,a,u,trace)


def predict15(fx,group,out,mlp,pair,step,audit=None):
    d=fx.dit
    x=d.in_proj(pair)
    blocks,shift,gain=fx.params[step]
    for layer,ff,b,(sa,ma,ga,sm,mm,gm,sc,mc,gc) in zip(out.layers,mlp.layers,d.blocks,blocks,strict=True):
        h=b.norm1(x)
        if audit is None:
            y=sdpa(*projection(group,fx,b.attn,h,ma,sa))
        else:
            ref,choices,errors=audit
            linear=ref.project(b.attn,affine(h,ma,sa))
            native=rotate(fx,linear)
            y=sdpa(*native)
            for key,candidate in choices.items():
                raw=[]
                actual=projection(candidate,fx,b.attn,h,ma,sa,raw)
                for u,v in zip((linear,*native,y),(raw[0],*actual,sdpa(*actual)),strict=True):
                    assert u.shape==v.shape and u.stride()==v.stride() and u.dtype==v.dtype==torch.float32
                    errors[key].append((u.view(torch.int32)!=v.view(torch.int32)).sum())
        x=layer.run(linear_input(y),ga,x)
        conv=b.conv(affine(b.norm2(x),mc,sc),mask=None)
        x=affine(conv,gc,x,True)
        x=ff.run(b.norm3(x),mm,sm,gm,x)
    final=d.final_layer
    return final.linear(affine(final.norm_final(x),gain,shift))


class Runner15(Combined):
    @torch.inference_mode()
    def __init__(self,m,mode,*,inspect_nodes=False,keep_original=False):
        c=m.tts_core
        self.fast13=FastMLP(c)
        self.fast14=Output14(c)
        self.qkv=group15(c,mode)
        try:
            GraphBase.__init__(self,m,"T",inspect_nodes=inspect_nodes)
            torch.cuda.synchronize()
        finally:
            self.qkv.close()
        self.decoder12=KV14(self.core,input_dtype=self.embedding.dtype)
        if not keep_original:
            self.qkv.drop_unpacked()
            for b in c.dit.blocks:
                b.mlp=None
                b.attn.to_out[0]=None

    def _body(self):
        self.fixed.predict=lambda pair,i,compact:predict15(self.fixed,self.qkv,self.fast14,self.fast13,pair,i)
        return GraphBase._body(self)


@torch.inference_mode()
def make15(m,mode,*,inspect_nodes=False,shared=False):
    if mode=="B":return make14(m,"B",inspect_nodes=inspect_nodes,shared=shared)
    return Runner15(m,mode,inspect_nodes=inspect_nodes,keep_original=shared)


@torch.inference_mode()
def load15(mode="C",voices=VOICES):
    return make15(prepare11(build_model("P",voices),"X"),mode)
