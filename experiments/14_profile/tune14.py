"""Vary row tiling to fill more SMs for the small output projection."""
from kernel14 import *
from kernel13 import bench


def tiles(configs):
    # Same multiply/accumulation instructions; distribute contiguous row sets across CTAs.
    src=(HERE13/"matrix13.cu").read_text()
    text=(HERE14/"output14.cu").read_text()
    text=text.replace("int U,int P>", "int U,int P,int M>")
    text=text.replace("R=24*G/32", "R=M*G/32").replace("int start=", "int offset=blockIdx.z*M; int start=")
    text=text.replace("*24+row,W", "*24+row+offset,W").replace("*24+row+r", "*24+offset+row+r")
    text=text.replace("tile[P][24]", "tile[P][M]").replace("z<24*T","z<M*T")
    text=text.replace("blockIdx.y*24+i","blockIdx.y*24+offset+i")
    src+=text
    for cfg in configs:
        n,t,c,u,p,r=cfg
        assert 24%r==0 and (r*t)%(32*c)==0 and (r*t)%(32*p)==0 and (r*t//(32*c))%2==0
        src+=f'\nextern "C" __global__ void {symbol(cfg)}(const float*x,const float*w,float*s){{attention_mm<{",".join(map(str,cfg))}>(x,w,s);}}\n'
    for p in {c[-2] for c in configs}:
        for res in (0,1):
            src+=f'\nextern "C" __global__ void end14_{p}_{res}(const float*s,const float*b,const float*g,const float*x,float*y,int stride){{finish_out<{p},{res}>(s,b,g,x,y,stride);}}\n'
    return compile_code(src)


class Tile(Out):
    def run(self,y,gate,x,trace=None):
        n,t,c,u,warps,r=self.cfg
        if (y.shape!=(2,12,1024) or x.shape!=y.shape or gate.shape!=(2,1,1024) or gate.stride(-1)!=1
                or not x.is_contiguous() or not y.is_contiguous() or torch.is_autocast_enabled("cuda")
                or any(v.device!=self.w.device or v.dtype!=torch.float32 for v in (y,gate,x))):
            raise ValueError("Unsupported attention input")
        a=y.new_empty((1024,24))
        s=y.new_empty((8//warps,24,n))
        z=torch.empty_like(y)
        self.p.launch("permute_out",(32,1,1),256,y,a)
        self.p.launch(symbol(self.cfg),(n//t,8//warps,24//r),32*warps,a,self.w,s)
        self.p.launch(f"end14_{warps}_1",(96,1,1),256,s,self.b,gate,x,z,gate.stride(0))
        if trace is not None:
            v=torch.empty_like(z)
            self.p.launch(f"end14_{warps}_0",(96,1,1),256,s,self.b,gate,x,v,gate.stride(0))
            trace.extend([v,z])
        return z
