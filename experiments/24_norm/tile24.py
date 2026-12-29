"""Specialized DiT RMSNorm, affine transformation and packed MLP stores."""
from functools import lru_cache
import layer24
from layer24 import compile_code, torch

MODES=(4,5,6,7,8)


def permutation():
    # Output offsets in units of rows, including all 32 padded slots.
    reverse=[-1]*1024
    zeros=[]
    for j in range(1056):
        local=(j%352)//88*8+(j%88)//8*32+j%8
        k=j//352*342+local
        if k>=1024 or local>=342:
            zeros.append(j)
        else:
            assert reverse[k]==-1
            reverse[k]=j
    assert sorted(reverse+zeros)==list(range(1056))
    return reverse,zeros


CUDA=r"""
struct alignas(16) Vec24 { float a[4]; };
struct alignas(16) Addr24 { int a[4]; };
// Use global tables for divergent warp reads. Each entry is an element offset.
__device__ Addr24 lut24[256] = {TABLE24};
__device__ int pad24[32] = {PAD24};

template<int MODE, bool PACK>
__device__ __forceinline__ void tile24(
    const Vec24 *__restrict__ x, const Vec24 *__restrict__ w,
    const Vec24 *__restrict__ m, const Vec24 *__restrict__ a,
    float *__restrict__ y, float eps,int ms,int as_) {
    // 4: one row, fixed map. 5: two rows interleaved in registers.
    // 6: two CTAs per row, each writes half the channels.
    // 7: neighboring rows in two sets of four warps, shared transpose.
    // 8: one row, inverse mapping calculated inline.
    constexpr int R=(MODE==5 ? 2 : 1);
    constexpr int T=(MODE==7 ? 2 : 1);
    constexpr int H=(MODE==6 ? 1 : 2);
    const int t=threadIdx.x, j=t%128, sub=t/128;
    const int row=(MODE==6 ? blockIdx.x%24 : blockIdx.x*R*T+sub);
    const int halfrow=MODE==6 ? blockIdx.x/24 : 0;
    const int q=row/12;
    Vec24 v[R][2], gain[H], scale[H], bias[H];
    Addr24 dst[H];
    #pragma unroll
    for(int h=0; h<2; h++) {
        #pragma unroll
        for(int i=0; i<R; i++) v[i][h]=x[(row+i)*256+h*128+j];
    }
    #pragma unroll
    for(int h=0;h<H;h++){
        int k=(halfrow+h)*128+j;
        gain[h]=w[k];
        scale[h]=m[q*ms+k];
        bias[h]=a[q*as_+k];
        if constexpr(PACK && MODE!=7 && MODE!=8) dst[h]=lut24[k];
    }
    if constexpr(PACK) {
        if(t<32 && halfrow==0){
            #pragma unroll
            for(int i=0;i<R*T;i++) y[row+i+pad24[t]]=0.f;
        }
    }
    float acc[R]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        #pragma unroll
        for(int i=0;i<R;i++) {
            float val=v[i][k/4].a[k%4];
            acc[i]=__fmaf_rn(val,val,acc[i]);
        }
    }
    #pragma unroll
    for(int d=16;d;d>>=1) {
        #pragma unroll
        for(int i=0;i<R;i++)
            acc[i]=__fadd_rn(acc[i],__shfl_down_sync(0xffffffffu,acc[i],d));
    }
    __shared__ float parts[T][R][4];
    if((j&31)==0) {
        #pragma unroll
        for(int i=0;i<R;i++) parts[sub][i][j/32]=acc[i];
    }
    __syncthreads();
    float inv[R];
    #pragma unroll
    for(int i=0;i<R;i++) {
        const float *p=parts[sub][i];
        float u=__fadd_rn(__fadd_rn(p[0],p[2]),__fadd_rn(p[1],p[3]));
        inv[i]=rsqrtf(__fadd_rn(__fmul_rn(u,1.f/1024),eps));
    }
    __shared__ Vec24 cache[(PACK && MODE==7) ? 512 : 1];
    #pragma unroll
    for(int h=0;h<H;h++) {
        Vec24 z[R];
        const int channel=(h+halfrow)*128+j;
        #pragma unroll
        for(int d=0;d<4;d++){
            #pragma unroll
            for(int i=0;i<R;i++){
                float u=__fmul_rn(v[i][h+halfrow].a[d],inv[i]);
                u=__fmul_rn(u,gain[h].a[d]);
                z[i].a[d]=__fadd_rn(__fmul_rn(u,scale[h].a[d]),bias[h].a[d]);
            }
            if constexpr(PACK && MODE!=7) {
                int off;
                if constexpr(MODE==8){
                    int c=channel*4+d;
                    int b=(c>=342)+(c>=684),l=c-342*b;
                    off=24*(352*b+88*((l/8)%4)+8*(l/32)+(l%8));
                } else off=dst[h].a[d];
                if constexpr(R==2)
                    *reinterpret_cast<float2*>(y+row+off)=make_float2(z[0].a[d],z[1].a[d]);
                else y[row+off]=z[0].a[d];
            }
        }
        if constexpr(!PACK){
            #pragma unroll
            for(int i=0;i<R;i++) reinterpret_cast<Vec24*>(y)[(row+i)*256+channel]=z[i];
        } else if constexpr(MODE==7) cache[sub*256+channel]=z[0];
    }
    if constexpr(PACK && MODE==7){
        __syncthreads();
        Addr24 offsets=lut24[t];
        Vec24 u=cache[t],v2=cache[t+256];
        #pragma unroll
        for(int d=0;d<4;d++)
            *reinterpret_cast<float2*>(y+2*blockIdx.x+offsets.a[d])=make_float2(u.a[d],v2.a[d]);
    }
}
"""


def symbol(mode,packed):
    return f"tile24_{mode}_{int(packed)}"


@lru_cache(maxsize=None)
def program(modes=MODES):
    reverse,zeros=permutation()
    def fmt(v):
        return ",".join(str(i*24) for i in v)
    table=",".join("{{"+fmt(reverse[i:i+4])+"}}" for i in range(0,len(reverse),4))
    code=CUDA.replace("TABLE24",table).replace("PAD24",fmt(zeros))
    for mode in modes:
        for packed in (0,1):
            code+=f"""
extern "C" __global__ void {symbol(mode,packed)}(
    const Vec24 *x, const Vec24 *w, const Vec24 *m, const Vec24 *a,
    float *y, float eps, int ms, int as_) {{
    tile24<{mode},{packed}>(x,w,m,a,y,eps,ms,as_);
}}
"""
    return compile_code(code)


def fused(norm,x,m,a,mode=4,packed=False):
    w=getattr(norm,"weight",None)
    if isinstance(norm,torch.nn.LayerNorm) or w is None or getattr(norm,"bias",None) is not None:
        return layer24.fused(norm,x,m,a,0,packed)
    if (mode not in MODES or not x.is_cuda or not x.is_contiguous() or x.shape!=(2,12,1024)
            or torch.cuda.current_device()!=x.device.index or torch.is_autocast_enabled("cuda")
            or any(t.shape!=(2,1,1024) or t.stride(-1)!=1 or t.stride(0)%4 for t in (m,a))
            or not w.is_contiguous() or w.numel()!=1024
            or any(t.device!=x.device or t.dtype!=torch.float32 or t.data_ptr()%16 for t in (x,w,m,a))):
        raise ValueError("Expected aligned DiT RMSNorm inputs")
    out=x.new_empty((1056,24) if packed else x.shape)
    blocks={4:24,5:12,6:48,7:12,8:24}[mode]
    program((mode,)).launch(symbol(mode,packed),(blocks,1,1),256 if mode==7 else 128,
                     x,w,m,a,out,float(norm.eps),m.stride(0)//4,a.stride(0)//4)
    return out
