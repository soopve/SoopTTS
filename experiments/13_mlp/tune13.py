"""Compare contiguous output-channel tiles and a fused split-K epilogue."""
from kernel13 import *
from fusion13 import gsrc


def key(c):
    return "t_"+"_".join(str(v) for v in c)


def compiled(configs):
    src=(HERE13/"matrix13.cu").read_text()+(HERE13/"tune13.cu").read_text()+gsrc
    src+=r"""
extern "C" __global__ void final_gelu(const float *s,const float *b,float *out){
    int i=blockIdx.x*256+threadIdx.x;
    float z=__fadd_rn(__fadd_rn(s[i],s[i+73728]),s[i+147456]);
    out[i]=geluf(__fadd_rn(z,b[i%3072]),0);
}"""
    for c in configs:
        k,t,v,u,f=c
        src+=f'\nextern "C" __global__ void {key(c)}(const float*x,const float*w,float*s){{tuned<{k},{t},{v},{u},{f}>(x,w,s);}}\n'
    return compile_code(src)


def pack_tiled(w,t,flat):
    packed=pack_weights(w,True)
    return packed if flat else packed.reshape(packed.size(0),-1,t).transpose(0,1).contiguous()


def project(p,x,w,b,c,activate=False):
    k,t,v,u,f=c
    n,s,l=mat_cfg(k)
    a=torch.empty((s*((l+31)//32)*32,24),device=x.device)
    p.launch(f"pack{k}",(a.numel()//768,1,1),256,x,a)
    sums=torch.empty((s,24,n),device=x.device)
    out=torch.empty(2,12,n,device=x.device)
    p.launch(key(c),(n//t,s,1),128,a,w,sums)
    p.launch("final_gelu" if activate else f"final{k}",(n*24//256,1,1),256,sums,b,out)
    return out
