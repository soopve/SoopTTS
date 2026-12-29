"""Fuse DiT normalization and affine operations in the warmed graph."""
from common24 import (torch, load23, install, build_x, Runner20, rope_patch,
                      prepare, GraphBase, affine, sdpa, linear_input, compare)
from layer24 import fused as layer

# A value of -1 keeps the reference path for attention, convolution, MLP or final layer.
CFG=(6,6,6,0)


def fused(norm,x,m,a,mode,packed=False):
    if mode<4:
        return layer(norm,x,m,a,mode=mode,packed=packed)
    from tile24 import fused as tile
    return tile(norm,x,m,a,mode=mode,packed=packed)


def adapt(mod,x,m,a,mode):
    if mode==-1:
        return affine(mod(x),m,a)
    return fused(mod,x,m,a,mode)


def feed(ff,mod,x,m,a,gate,mode):
    if mode==-1:
        return ff.run(mod(x),m,a,gate,x)
    packed=fused(mod,x,m,a,mode,packed=True)
    if (packed.shape!=(1056,24) or gate.shape!=(2,1,1024) or gate.stride(-1)!=1
            or gate.device!=x.device or gate.dtype!=x.dtype or ff.w1.device!=x.device):
        raise ValueError("Bad packed MLP layout")
    # Preserve the products, activation and residual used by Stage.run.
    s1=x.new_empty((3,24,3072))
    mid=x.new_empty((3200,24))
    s2=x.new_empty((10,24,1024))
    y=torch.empty_like(x)
    p=ff.p
    p.launch("mm1024",(96,3,1),128,packed,ff.w1,s1)
    p.launch("mid_mlp",(100,1,1),256,s1,ff.b1,mid)
    p.launch("mm3072",(32,10,1),128,mid,ff.w2,s2)
    p.launch("end_mlp",(96,1,1),256,s2,ff.b2,gate,x,y,gate.stride(0))
    return y


def predict(r,pair,step,compact):
    fx=r.fixed
    d=fx.dit
    x=d.in_proj(pair)
    blocks,shift,gain=fx.params[step]
    q,c,f,o=r.cfg24
    for proj,ff,b,(sa,ma,ga,sm,mm,gm,sc,mc,gc) in zip(
            r.fast14.layers,r.fast13.layers,d.blocks,blocks,strict=True):
        u=adapt(b.norm1,x,ma,sa,q)
        y=sdpa(*r.qkv.run(fx,b.attn,u))
        x=proj.run(linear_input(y),ga,x)
        conv=b.conv(adapt(b.norm2,x,mc,sc,c),mask=None)
        x=affine(conv,gc,x,True)
        x=feed(ff,b.norm3,x,mm,sm,gm,f)
    last=d.final_layer
    return last.linear(adapt(last.norm_final,x,gain,shift,o))


class Runner24(Runner20):
    def _body(self):
        # Run the MLP and output projection startup checks once.
        # self.fixed.predict is local to this instance. No global patches.
        if not hasattr(self,"attrs20"):
            ref=super()._body()
            self.fixed.predict=lambda pair,i,compact:predict(self,pair,i,compact)
            y=GraphBase._body(self)
            compare(y,ref)
            return y
        return GraphBase._body(self)


@torch.inference_mode()
def make(cfg,inspect=False):
    if not __debug__ or torch.cuda.get_device_capability()!=(8,6):
        raise ValueError("Fused DiT normalization requires the tested GPU and enabled assertions")
    model=install(build_x())
    with rope_patch(model.tts_core.patch_encoder):
        class Candidate(Runner24):
            cfg24=tuple(cfg)
        r=Candidate(model,"C",inspect_nodes=inspect)
    return prepare(r)


def load24(mode="A"):
    if mode=="C":return load23("C")
    if mode!="A":raise ValueError("Expected reference or fused DiT normalization")
    return make(CFG)
