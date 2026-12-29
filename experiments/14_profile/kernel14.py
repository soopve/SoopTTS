"""Select output-projection kernels with paired graph measurements on the 11 weights."""
from common14 import *
from kernel13 import bench


def symbol(cfg):
    return "m14_"+"_".join(map(str,cfg))


def program(configs):
    src=(HERE13/"matrix13.cu").read_text()+(HERE14/"output14.cu").read_text()
    for cfg in configs:
        src+=f'\nextern "C" __global__ void {symbol(cfg)}(const float*x,const float*w,float*s){{attention_mm<{",".join(map(str,cfg))}>(x,w,s);}}\n'
    for p in {c[-1] for c in configs}:
        for res in (0,1):
            src+=f'\nextern "C" __global__ void end14_{p}_{res}(const float*s,const float*b,const float*g,const float*x,float*y,int stride){{finish_out<{p},{res}>(s,b,g,x,y,stride);}}\n'
    return compile_code(src)


def pack14(w,t):
    n,k=w.shape
    assert k==1024 and n%t==0 and w.dtype==torch.float32
    order=torch.arange(k,device=w.device).reshape(2,16,4,8).transpose(1,2).reshape(-1)
    return w.t().index_select(0,order).view(1024,n//t,t).transpose(0,1).contiguous()


class Out:
    def __init__(self,mod,p,cfg):
        self.cfg=cfg
        self.p=p
        if (mod.training or mod.bias is None or mod.bias.shape!=(1024,) or mod.weight.shape!=(1024,1024)
                or not mod.bias.is_contiguous() or not mod.weight.is_cuda or mod.bias.dtype!=torch.float32):
            raise ValueError("Expected frozen DiT attention output")
        self.w=pack14(mod.weight,cfg[1])
        self.b=mod.bias

    def run(self,y,gate,x,trace=None):
        n,t,c,u,warps=self.cfg
        if (y.shape!=(2,12,1024) or x.shape!=y.shape or gate.shape!=(2,1,1024) or gate.stride(-1)!=1
                or not x.is_contiguous() or not y.is_contiguous() or torch.is_autocast_enabled("cuda")
                or any(v.device!=self.w.device or v.dtype!=torch.float32 for v in (y,gate,x))):
            raise ValueError("Unsupported attention input")
        a=y.new_empty((1024,24))
        s=y.new_empty((8//warps,24,n))
        z=torch.empty_like(y)
        self.p.launch("permute_out",(32,1,1),256,y,a)
        self.p.launch(symbol(self.cfg),(n//t,8//warps,1),32*warps,a,self.w,s)
        self.p.launch(f"end14_{warps}_1",(96,1,1),256,s,self.b,gate,x,z,gate.stride(0))
        if trace is not None:
            v=torch.empty_like(z)
            self.p.launch(f"end14_{warps}_0",(96,1,1),256,s,self.b,gate,x,v,gate.stride(0))
            trace.extend([v,z])
        return z
