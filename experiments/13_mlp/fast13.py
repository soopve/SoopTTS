"""CUDA replacement of DiT's MLP between norm3 and the final residual."""
from common13 import *
from gpu13 import compile_code
from tune13 import pack_tiled
from fusion13 import gsrc


def build_program():
    src=(HERE13/"matrix13.cu").read_text()+(HERE13/"tune13.cu").read_text()
    src+=gsrc+(HERE13/"fused13.cu").read_text()
    for k in (1024,3072):
        src+=f'\nextern "C" __global__ void mm{k}(const float*x,const float*w,float*s){{tuned<{k},32,4,8,0>(x,w,s);}}\n'
    return compile_code(src)


class Stage:
    def __init__(self,mlp,p):
        first,act=mlp.ff[0]
        last=mlp.ff[-1]
        self.p=p
        if (mlp.training or not isinstance(act,torch.nn.GELU) or act.approximate!="tanh"
                or first.weight.shape!=(3072,1024) or last.weight.shape!=(1024,3072)
                or first.bias.shape!=(3072,) or last.bias.shape!=(1024,)
                or any(not v.is_cuda or v.dtype!=torch.float32 or not v.is_contiguous()
                       for v in (first.weight,last.weight,first.bias,last.bias))):
            raise ValueError("Expected frozen FP32 DiT FeedForward")
        self.w1=pack_tiled(first.weight,32,False)
        self.w2=pack_tiled(last.weight,32,False)
        self.b1,self.b2=first.bias,last.bias

    def run(self,x,scale,shift,gate,residual,trace=None):
        if (x.shape!=(2,12,1024) or residual.shape!=x.shape or not x.is_contiguous() or not residual.is_contiguous()
                or any(t.shape!=(2,1,1024) or t.stride(-1)!=1 for t in (scale,shift,gate))
                or any(t.device!=self.w1.device or t.dtype!=torch.float32 for t in (x,residual,scale,shift,gate))
                or torch.is_autocast_enabled("cuda")):
            raise ValueError("Unexpected MLP layout")
        p=self.p
        a=x.new_empty((1056,24))
        s1=x.new_empty((3,24,3072))
        mid=x.new_empty((3200,24))
        s2=x.new_empty((10,24,1024))
        y=torch.empty_like(x)
        p.launch("start_mlp",(33,1,1),256,x,scale,shift,a,scale.stride(0),shift.stride(0))
        p.launch("mm1024",(96,3,1),128,a,self.w1,s1)
        p.launch("mid_mlp",(100,1,1),256,s1,self.b1,mid)
        p.launch("mm3072",(32,10,1),128,mid,self.w2,s2)
        p.launch("end_mlp",(96,1,1),256,s2,self.b2,gate,residual,y,gate.stride(0))
        if trace is not None:
            first=x.new_empty((2,12,3072))
            last=x.new_empty(x.shape)
            p.launch("final1024",(288,1,1),256,s1,self.b1,first)
            p.launch("final3072",(96,1,1),256,s2,self.b2,last)
            trace.extend([a,first,mid,last,y])
        return y


def original(mlp,x,scale,shift,gate,residual):
    return affine(mlp(affine(x,scale,shift)),gate,residual,True)


def pack_data(x,k,p):
    first=k==1024
    z=x.new_empty((1056 if first else 3200,24))
    p.launch(f"pack{k}",(33 if first else 100,1,1),256,x,z)
    return z


class FastMLP:
    def __init__(self,core):
        self.p=build_program()
        self.layers=[Stage(b.mlp,self.p) for b in core.dit.blocks]
        if len(self.layers)!=11:raise ValueError("Not a Base model")

    def predict(self,fixed,pair,step,compact):
        # Keep the selected QKV projection and convolution unchanged.
        d=fixed.dit
        x=d.in_proj(pair)
        blocks,shift,gain=fixed.params[step]
        for layer,b,(sa,ma,ga,sm,mm,gm,sc,mc,gc) in zip(self.layers,d.blocks,blocks,strict=True):
            attn=fixed.attend(b.attn,affine(b.norm1(x),ma,sa),compact)
            x=affine(attn,ga,x,True)
            conv=b.conv(affine(b.norm2(x),mc,sc),mask=None)
            x=affine(conv,gc,x,True)
            x=layer.run(b.norm3(x),mm,sm,gm,x)
        final=d.final_layer
        return final.linear(affine(final.norm_final(x),gain,shift))


class A13(Combined):
    @torch.inference_mode()
    def __init__(self,model,*,inspect_nodes=False,keep_original=False):
        self.fast13=FastMLP(model.tts_core)
        super().__init__(model,inspect_nodes=inspect_nodes,keep_original=keep_original)
        if not keep_original:
            for block in self.core.dit.blocks:block.mlp=None

    def _body(self):
        self.fixed.predict=lambda pair,i,compact:self.fast13.predict(self.fixed,pair,i,compact)
        return super()._body()


@torch.inference_mode()
def make13(m,mode,*,inspect_nodes=False,shared=False):
    if mode=="Z":return make12(m,"Z",inspect_nodes=inspect_nodes,shared=shared)
    if mode=="A":return A13(m,inspect_nodes=inspect_nodes,keep_original=shared)
    raise ValueError(mode)


@torch.inference_mode()
def load13(mode="A",voices=VOICES):
    return make13(prepare11(build_model("P",voices),"X"),mode)
