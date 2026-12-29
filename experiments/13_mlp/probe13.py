"""Measure split-K structure and activation rounding before writing fast kernels."""
from gpu13 import *


source=r"""
extern "C" __global__ void components(const float *X, const float *W, float *S, int K, int N, int L) {
    int col=blockIdx.x*128+threadIdx.x;
    int part=blockIdx.y, row=blockIdx.z;
    float a=0.f;
    int base=(part/4)*L;
    for(int k=base+(part%4)*8;k<base+L;k+=32){
        #pragma unroll
        for(int j=0;j<8;++j){
            if(k+j<K && k+j<base+L)
                a=__fmaf_rn(X[row*K+k+j],W[(k+j)*N+col],a);
        }
    }
    S[(part*24+row)*N+col]=a;
}
extern "C" __global__ void gelu(const float *X, float *Y, int mode){
    int i=blockIdx.x*256+threadIdx.x;
    float x=X[i];
    float v=erff(x*0.7071067811865475f);
    if(mode==0)Y[i]=(x*0.5f)*(1.f+v);
    else if(mode==1)Y[i]=x*(0.5f+0.5f*v);
    else if(mode==2)Y[i]=(x*0.5f)*(1.f+tanhf(0.7978845608028654f*(x+0.044715f*x*x*x)));
    else Y[i]=(x*0.5f)*(1.f+erff(x/sqrtf(2.f)));
}
"""


def expectation(x,layer,prog):
    k=layer.in_features
    n,s,l=mat_cfg(k)
    y=layer(x)
    w=layer.weight.t().contiguous()
    buf=torch.empty((s,4,2,12,n),device="cuda")
    prog.launch("components",(n//128,s*4,24),128,x,w,buf,k,n,l)
    a,b,c,d=buf.unbind(1)
    results={}
    for name,parts in [("tree",(a+b)+(c+d)),("serial",((a+b)+c)+d),
                       ("other",(a+c)+(b+d)),("cross",(a+d)+(b+c))]:
        val=parts[0]
        first=parts[0]+layer.bias
        for h in parts[1:]:
            val=val+h
            first=first+h
        results[name]=[changed(y,val+layer.bias),changed(y,first)]
    return results
