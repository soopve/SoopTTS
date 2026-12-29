"""Exact single-kernel QKV, final bias, RoPE and output permutation after the DiT input affine."""
from common15 import *
from probe11 import nodes
from probe15 import diffs
from kernel14 import pack14


def symbol(cfg,trace=False):
    return "one_"+"_".join(map(str,cfg))+("_trace" if trace else "")


def program(configs,trace=True,grouped=False):
    src=(HERE13/"matrix13.cu").read_text()+(HERE15/"one15.cu").read_text()
    for cfg in configs:
        m,t,c,u=cfg
        assert 24%m==0 and 64%t==0 and m*t%(32*c)==0 and (m*t//(32*c)%2==0 or c==4)
        for diagnostic in ([False,True] if trace else [False]):
            params=",".join(map(str,(*cfg,int(diagnostic),int(grouped))))
            src+=f'\nextern "C" __global__ void {symbol(cfg,diagnostic)}(const float*x,const float*w,const float*b,const float*co,const float*si,float*q,float*k,float*v,float*d){{project15<{params}>(x,w,b,co,si,q,k,v,d);}}\n'
    return compile_code(src)


def layout(p,x,m,a):
    if (x.shape!=(2,12,1024) or not x.is_contiguous() or m.shape!=a.shape or m.shape!=(2,1,1024)
            or any(t.dtype!=torch.float32 or t.device!=x.device or t.stride(-1)!=1 for t in (x,m,a))):
        raise ValueError("Unexpected affine inputs")
    u=x.new_empty((1024,24))
    p.launch("layout15",(32,1,1),256,x,m,a,u,m.stride(0),a.stride(0))
    return u


class One15:
    def __init__(self,group,cfg,p,grouped=False):
        self.grouped=grouped
        self.cfg=cfg
        self.p=p
        self.fused={a:(pack14(w,cfg[1]),b) for a,(w,b) in group.fused.items()}

    def run(self,fx,a,u,trace=None):
        m,t,c,j=self.cfg
        w,b=self.fused[a]
        if (u.shape!=(1024,24) or u.dtype!=torch.float32 or not u.is_contiguous() or u.device!=w.device
                or not u.is_cuda or torch.is_autocast_enabled("cuda") or any(
                    v.device!=u.device or v.numel()!=768 or v.dtype!=u.dtype or not v.is_contiguous() or v.data_ptr()%8
                    for v in (fx.sin,fx.cos))):
            raise ValueError("Unexpected projection layout")
        q=u.new_empty((2,16,12,64))
        k=torch.empty_like(q)
        v=u.new_empty((2,12,1024))
        raw=u.new_empty((2,12,3072)) if trace is not None else v
        grid=(24//m,3072//t,1) if self.grouped else (3072//t,24//m,1)
        self.p.launch(symbol(self.cfg,trace is not None),grid,256,u,w,b,fx.cos,fx.sin,q,k,v,raw)
        if trace is not None:trace.append(raw)
        return q,k,v.view(2,12,16,64).transpose(1,2)

    def drop_unpacked(self):
        for a in self.fused:a.to_q=a.to_k=a.to_v=None

    def close(self):pass


def random_inputs(core,fx):
    torch.manual_seed(1519)
    return [(b.attn,torch.randn(2,12,1024,device="cuda")*s,v[1],v[0]) for b,v,s in zip(
        core.dit.blocks,fx.params[2][0],[.1,1.,4.,10.,1.,.03,1.,1.,2.,1.,.5],strict=True)]


def compare_graphs(g0,g1,n=8):
    times=dict(B=[],candidate=[])
    for i in range(n):
        for k in (("B","candidate") if i%2==0 else ("candidate","B")):
            times[k].append(10*measure(g0 if k=="B" else g1,10,1)[0])
    return dict(times=times,ref_ms=median(times["B"]),ms=median(times["candidate"]))
