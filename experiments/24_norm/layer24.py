"""Exact-size DiT RMSNorm/LayerNorm + adaptive scale and shift, sm_86.

The reference Nsight trace shows 128 lanes per row in the ATen vector kernel.
Reference ordering: PyTorch v2.9.1 aten/src/ATen/native/cuda/layer_norm_kernel.cu
https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/layer_norm_kernel.cu
The affine epilogue retains both rounding operations from the reference implementation.
"""
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "21_conv_prefetch"))
from core21 import compile_code, torch

MODES = (0, 1, 2, 3)

CUDA = r"""
struct alignas(16) Four24 { float a[4]; };

// The operands always summarize the same number of samples. At each level
// nA/(nA+nB) = nB/(nA+nB) = 0.5 exactly, with power-of-two counts.
template<bool RMS>
__device__ __forceinline__ float2 merge24(float2 x, float2 y, float half_count) {
    float2 z = {0.f, __fadd_rn(x.y,y.y)};
    if constexpr (!RMS) {
        const float d = x.x-y.x;
        z.x = __fmaf_rn(0.5f, x.x, __fmul_rn(0.5f,y.x));
        z.y = __fadd_rn(z.y, __fmul_rn(__fmul_rn(d,d),half_count));
    }
    return z;
}

template<bool FUSED>
__device__ __forceinline__ float sum24(float a, float b, float c) {
    if constexpr (FUSED) return __fmaf_rn(a,b,c);
    return __fadd_rn(__fmul_rn(a,b),c);
}

template<bool RMS, bool PACK, int MODE>
__device__ __forceinline__ void norm24(
    const Four24 *x, const Four24 *w, const Four24 *bias, const Four24 *gain,
    const Four24 *shift, float *out, float eps, int gs, int ss, int hasw, int hasb) {
    constexpr int R = (PACK && MODE>=2) ? 4 : 1;
    const int idx=threadIdx.x, j=idx%128, r=idx/128;
    const int row=blockIdx.x*R+r, batch=row/12;
    Four24 v[2], wg[2], wb[2], g[2], s[2];
    #pragma unroll
    for (int h=0; h<2; h++) {
        int k=j+128*h;
        v[h]=x[256*row+k];
        if (hasw) wg[h]=w[k];
        if (hasb) wb[h]=bias[k];
        g[h]=gain[gs*batch+k];
        s[h]=shift[ss*batch+k];
    }

    float2 t = {0.f,0.f};
    #pragma unroll
    for (int i=0; i<8; i++) {
        const float z=v[i/4].a[i%4];
        if constexpr (RMS) {
            t.y=sum24<(MODE%2)==0>(z,z,t.y);
        } else {
            const float delta=z-t.x;
            t.x=sum24<(MODE%2)==0>(delta,1.f/float(i+1),t.x);
            t.y=sum24<(MODE%2)==0>(delta,z-t.x,t.y);
        }
    }
    #pragma unroll
    for(int d=16;d>0;d>>=1) {
        float2 q;
        q.x=__shfl_down_sync(0xffffffffu,t.x,d);
        q.y=__shfl_down_sync(0xffffffffu,t.y,d);
        t=merge24<RMS>(t,q,64.f/d);
    }
    __shared__ float2 partial[R][4];
    if ((j&31)==0) partial[r][j/32]=t;
    __syncthreads();
    float2 a=merge24<RMS>(partial[r][0],partial[r][2],128.f);
    float2 b=merge24<RMS>(partial[r][1],partial[r][3],128.f);
    float2 stats=merge24<RMS>(a,b,256.f);
    const float inv=rsqrtf(__fadd_rn(__fmul_rn(stats.y,1.f/1024),eps));
    __shared__ float tmp[R==4 ? 4096 : 1];
    #pragma unroll
    for (int h=0;h<2;h++) {
        Four24 y;
        #pragma unroll
        for (int d=0;d<4;d++) {
            float z=v[h].a[d];
            if constexpr (!RMS) z=__fsub_rn(z,stats.x);
            z=__fmul_rn(inv,z);
            if (hasw) {
                z=hasb ? __fmaf_rn(wg[h].a[d],z,wb[h].a[d]) : __fmul_rn(z,wg[h].a[d]);
            } else if (hasb) z=__fadd_rn(z,wb[h].a[d]);
            y.a[d]=__fadd_rn(__fmul_rn(z,g[h].a[d]),s[h].a[d]);
        }
        const int k=j+128*h;
        if constexpr (!PACK) {
            reinterpret_cast<Four24*>(out)[256*row+k]=y;
        } else if constexpr (R==4) {
            reinterpret_cast<Four24*>(tmp)[256*r+k]=y;
        } else {
            // Inverse permutation of source_k<1024> in fused13.cu.
            #pragma unroll
            for (int d=0;d<4;d++) {
                int c=4*k+d, l=c%342;
                int slot=352*(c/342)+88*((l%32)/8)+8*(l/32)+(l%8);
                out[slot*24+row]=y.a[d];
            }
        }
    }
    if constexpr (PACK && R==4) {
        __syncthreads();
        // Each output vector holds four adjacent time rows.
        #pragma unroll
        for(int p=idx; p<1056; p+=512) {
            int l=(p%352)/88*8+(p%88)/8*32+(p%8), k=p/352*342+l;
            Four24 line = {};
            if (l<342 && k<1024) {
                #pragma unroll
                for (int i=0;i<4;i++) line.a[i]=tmp[i*1024+k];
            }
            reinterpret_cast<Four24*>(out)[p*6+blockIdx.x]=line;
        }
    } else if constexpr (PACK) {
        // Each split contains 352 slots but only 342,342,340 valid channels.
        if (j<32) {
            int split=min(j/10,2), l=342-2*(split==2)+j-split*10;
            int slot=352*split+88*((l%32)/8)+8*(l/32)+(l%8);
            out[slot*24+row]=0.f;
        }
    }
}
"""


def symbol(mode, rms, packed):
    return f"dit_norm24_{mode}_{int(rms)}_{int(packed)}"


@lru_cache(maxsize=None)
def program(modes=MODES):
    code=CUDA
    for mode in modes:
        for rms,packed in ((True,False),(True,True),(False,False)):
            code+=f"""
extern "C" __global__ void {symbol(mode,rms,packed)}(
    const Four24 *x, const Four24 *w, const Four24 *b, const Four24 *g,
    const Four24 *s, float *out, float eps, int gs, int ss, int hasw, int hasb) {{
    norm24<{int(rms)},{int(packed)},{mode}>(x,w,b,g,s,out,eps,gs,ss,hasw,hasb);
}}
"""
    return compile_code(code)


def fused(norm,x,m,a,mode=0,packed=False):
    w,b=getattr(norm,"weight",None),getattr(norm,"bias",None)
    rms=not isinstance(norm,torch.nn.LayerNorm) and w is not None
    if (mode not in MODES or (packed and not rms) or (rms and b is not None)
            or not x.is_cuda or x.shape!=(2,12,1024) or not x.is_contiguous()
            or torch.is_autocast_enabled("cuda") or torch.cuda.current_device()!=x.device.index
            or any(t.shape!=(2,1,1024) or t.stride(-1)!=1 or t.stride(0)%4 for t in (m,a))
            or any(t.numel()!=1024 or not t.is_contiguous() for t in (w,b) if t is not None)
            or any(t.device!=x.device or t.dtype!=torch.float32 or t.data_ptr()%16
                   for t in (x,m,a,w,b) if t is not None)):
        raise ValueError("Unsupported DiT normalization shape or dtype")
    out=x.new_empty((1056,24) if packed else x.shape)
    rows=4 if packed and mode>=2 else 1
    program((mode,)).launch(symbol(mode,rms,packed),(24//rows,1,1),128*rows,
                     x,w if w is not None else x,b if b is not None else x,m,a,out,float(norm.eps),
                     m.stride(0)//4,a.stride(0)//4,int(w is not None),int(b is not None))
    return out
