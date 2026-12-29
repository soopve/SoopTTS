"""Verify the activation and the cuBLASLt GELU epilogue on fixed weights."""
from gpu13 import *
from lt13 import configure
from kernel13 import bench


gsrc=r"""
__device__ __forceinline__ float geluf(float x,int mode){
    const float k=0.044715f, beta=0.7978845608028654f;
    float b=__fmul_rn(x,x);
    float cube=__fmul_rn(b,x);
    float h;
    switch(mode%6){
        case 0:h=__fmaf_rn(k,cube,x);break;
        case 1:h=__fadd_rn(x,__fmul_rn(k,cube));break;
        case 2:h=__fmaf_rn(__fmul_rn(k,b),x,x);break;
        case 3:h=__fmaf_rn(__fmul_rn(k,x),b,x);break;
        case 4:h=__fmul_rn(x,__fmaf_rn(k,b,1.f));break;
        default:h=__fmaf_rn(__fmul_rn(__fmul_rn(k,x),x),x,x);
    }
    float inner=__fmul_rn(beta,h);
    float v;
    if(mode<6)v=tanhf(inner);
    else asm("tanh.approx.f32 %0,%1;" : "=f"(v) : "f"(inner));
    return __fmul_rn(__fmul_rn(x,0.5f),__fadd_rn(1.f,v));
}
extern "C" __global__ void geluf_kernel(const float *X,float *Y,int mode){
    int i=blockIdx.x*256+threadIdx.x;
    Y[i]=geluf(X[i],mode);
}
"""
