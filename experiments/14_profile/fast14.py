"""Candidate B. Keep A's MLP, QKV, SDPA and convolution. Change output projection and dynamic KV storage."""
from kv14 import *
from tune14 import Tile,tiles
from probe14 import rotate,sdpa,linear_input

CONFIG=(1024,16,2,32,2,8)


class Output14:
    def __init__(self,core):
        self.p=tiles([CONFIG])
        self.layers=[]
        for b in core.dit.blocks:
            if b.attn.to_out[1].training or not isinstance(b.attn.to_out[1],(torch.nn.Dropout,torch.nn.Identity)):
                raise ValueError("Unexpected post-projection layer")
            self.layers.append(Tile(b.attn.to_out[0],self.p,CONFIG))
        # No random draws, compare two stages before using the replacement.
        x=torch.arange(24576,device="cuda",dtype=torch.float32).sin().view(2,12,1024)
        gate=x[:,:1,:]
        for layer,b in zip(self.layers,core.dit.blocks,strict=True):
            trace=[]
            y=b.attn.to_out[0](x)
            layer.run(x,gate,x,trace)
            if changed(trace[0],y) or changed(trace[1],affine(y,gate,x,True)):
                raise ValueError("Attention output projection failed bitwise verification.")

    def predict(self,fixed,group,mlp,pair,step,trace=None):
        d=fixed.dit
        x=d.in_proj(pair)
        blocks,shift,gain=fixed.params[step]
        for layer,ff,b,(sa,ma,ga,sm,mm,gm,sc,mc,gc) in zip(self.layers,mlp.layers,d.blocks,blocks,strict=True):
            u=affine(b.norm1(x),ma,sa)
            qkv=group.project(b.attn,u)
            w=linear_input(sdpa(*rotate(fixed,qkv)))
            if trace is not None:
                outputs=[]
                layer.run(w,ga,x,outputs)
                ref=b.attn.to_out[0](w)
                ref2=affine(ref,ga,x,True)
                for left,right in zip(outputs,(ref,ref2),strict=True):
                    trace.append((left.view(torch.int32)!=right.view(torch.int32)).sum())
                x=ref2
            else:
                x=layer.run(w,ga,x)
            conv=b.conv(affine(b.norm2(x),mc,sc),mask=None)
            x=affine(conv,gc,x,True)
            x=ff.run(b.norm3(x),mm,sm,gm,x)
        final=d.final_layer
        return final.linear(affine(final.norm_final(x),gain,shift))


class B14(Combined):

    @torch.inference_mode()
    def __init__(self,m,*,inspect_nodes=False,keep_original=False):
        core=m.tts_core
        self.fast13=FastMLP(core)
        self.fast14=Output14(core)
        # Build the packed graph as in Combined, installing only the new decoder.
        PackedRunner.__init__(self,m,inspect_nodes=inspect_nodes,keep_original=keep_original)
        self.decoder12=KV14(self.core,input_dtype=self.embedding.dtype)
        if not keep_original:
            for b in core.dit.blocks:
                b.mlp=None
                b.attn.to_out[0]=None

    def _body(self):
        self.fixed.predict=lambda pair,i,compact:self.fast14.predict(self.fixed,self.qkv,self.fast13,pair,i)
        return GraphBase._body(self)


@torch.inference_mode()
def make14(m,mode,*,inspect_nodes=False,shared=False):
    if mode=="A":return make13(m,"A",inspect_nodes=inspect_nodes,shared=shared)
    if mode=="B":return B14(m,inspect_nodes=inspect_nodes,keep_original=shared)
    raise ValueError(mode)


@torch.inference_mode()
def load14(mode="B",voices=VOICES):
    return make14(prepare11(build_model("P",voices),"X"),mode)
