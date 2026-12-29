"""Replace the two three-tap convolutions in each of the 11 DiT blocks."""
from split11 import *
from candidate import check_host
from torch import nn


class ExactConv(nn.Module):
    def __init__(self,source,kind="T",shape=(16,32,64,2,4)):
        super().__init__()
        if (kind not in ("T","F") or not isinstance(source.act,nn.Mish)
                or source.training or any(w.shape!=(1024,1024,1,3)
                or w.dtype!=torch.float32 or not w.is_cuda for w in (source.w1,source.w2))):
            raise ValueError("Expected frozen convolution weights on RTX 3090")
        self.kind,self.shape=kind,shape
        self.act=source.act
        for name in ("1","2"):
            w=getattr(source,"w"+name)
            b=getattr(source,"b"+name)
            if b.dtype!=torch.float32 or b.shape!=(1024,) or not b.is_contiguous() or not b.is_cuda:
                raise ValueError("Unexpected bias")
            v,lo=pack(w,kind)
            if lo!=0 or not v.is_contiguous() or not torch.isfinite(v).all() or (v.view(torch.int32)&8191).any():
                raise ValueError("This kernel expects weights pre-rounded to TF32")
            self.register_buffer("w"+name,v)
            setattr(self,"b"+name,b)
        self.eval()

    def first(self,x):
        return mat(x,(self.w1,0),self.b1,self.kind,self.shape)

    def second(self,x):
        return mat(x,(self.w2,0),self.b2,self.kind,self.shape)

    def forward(self,x,mask=None):
        if (mask is not None or x.shape!=(2,12,1024) or x.dtype!=torch.float32 or not x.is_contiguous()
                or x.device!=self.w1.device or torch.is_autocast_enabled("cuda") or self.training):
            raise ValueError("Expected unmasked contiguous CFG pair in FP32 on the model device")
        return self.second(self.act(self.first(x)))


@torch.inference_mode()
def prepare11(model,mode):
    if mode=="P":return model
    if mode!="X":raise ValueError(mode)
    check_host()
    blocks=model.tts_core.dit.blocks
    if len(blocks)!=11 or torch.backends.cudnn.version()!=91300:
        raise ValueError("Retest on this model and cuDNN version")
    for block in blocks:
        block.conv=ExactConv(block.conv)
    return model


@torch.inference_mode()
def load11(voices=VOICES):
    return GraphBase(prepare11(build_model("P",voices),"X"),"T")


@torch.inference_mode()
def both11(m,inspect=False):
    # P graph needs to keep its original device addresses alive during paired tests.
    keep=[b.conv for b in m.tts_core.dit.blocks]
    p=GraphBase(m,"T",inspect_nodes=inspect)
    p.original_convs=keep
    prepare11(m,"X")
    x=GraphBase(m,"T",inspect_nodes=inspect)
    return {"P":p,"X":x}
