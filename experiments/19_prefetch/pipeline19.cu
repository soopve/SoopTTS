// H's 24 x 32 projection. Keep each FP32 FMA chain and its final 4-way tree.
// Cache lookahead is a hint, register lookahead is a separate load and use.
template<int METHOD>
__device__ __forceinline__ float4 fetch19(const float *w) {
    if constexpr(METHOD==2) {
        float4 v;
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3},[%4];"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "l"(w));
        return v;
    }
    if constexpr(METHOD==3) {
        float4 v;
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3},[%4];"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "l"(w));
        return v;
    }
    return *reinterpret_cast<const float4*>(w);
}

__device__ __forceinline__ void update19(const float *x,float4 w,float (&acc)[6][4]) {
    float a[6];
    #pragma unroll
    for(int i=0;i<6;i+=2) *reinterpret_cast<float2*>(a+i)=*reinterpret_cast<const float2*>(x+i);
    #pragma unroll
    for(int i=0;i<6;++i) {
        acc[i][0]=__fmaf_rn(a[i],w.x,acc[i][0]);
        acc[i][1]=__fmaf_rn(a[i],w.y,acc[i][1]);
        acc[i][2]=__fmaf_rn(a[i],w.z,acc[i][2]);
        acc[i][3]=__fmaf_rn(a[i],w.w,acc[i][3]);
    }
}

template<int K,int METHOD,int D,int U>
__device__ __forceinline__ void ahead19(const float* __restrict__ X,const float* __restrict__ W,float* __restrict__ S) {
    constexpr int T=32,C=4,R=6;
    constexpr int N=K==1024?3072:1024;
    constexpr int PARTS=K==1024?3:10;
    constexpr int STEP=K==1024?88:80;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int col=(lane%8)*4, row=lane/8*6;
    const int start=(blockIdx.y*4+warp)*STEP;
    const int addr=(blockIdx.x*PARTS*4*STEP+start)*32+col;
    float acc[6][4]={};
    const float *x=X+start*24+row;
    const float *w=W+addr;
    if constexpr(METHOD==0 || METHOD==4) {
        // One 128 byte row per participating lane. No out-of-bounds hints.
        #pragma unroll 1
        for(int i=0;i<STEP;i+=U) {
            if(lane<U && i+D+lane<STEP) {
                const float *next=w-col+(i+D+lane)*32;
                if constexpr(METHOD==0) asm volatile("prefetch.global.L2 [%0];"::"l"(next));
                else asm volatile("prefetch.global.L1 [%0];"::"l"(next));
            }
            #pragma unroll
            for(int t=0;t<U;++t)micro<4,6>(x+(i+t)*24,w+(i+t)*32,acc);
        }
    } else {
        // D prefetched rows in the register file. Reload a slot only after
        // saving its previous value, monotonically increasing the reduction index.
        float4 queue[D];
        #pragma unroll
        for(int t=0;t<D;++t) queue[t]=fetch19<METHOD>(w+t*32);
        #pragma unroll U
        for(int i=0;i<STEP-D;i+=D) {
            #pragma unroll
            for(int t=0;t<D;++t){
                float4 now=queue[t];
                queue[t]=fetch19<METHOD>(w+(i+D+t)*32);
                update19(x+(i+t)*24,now,acc);
            }
        }
        #pragma unroll
        for(int t=0;t<D;++t)update19(x+(STEP-D+t)*24,queue[t],acc);
    }
    __shared__ __align__(16) float tile[4][24][T];
    #pragma unroll
    for(int i=0;i<R;++i){
        float *ptr=&tile[warp][row+i][col];
        if constexpr(C==4)*reinterpret_cast<float4*>(ptr)=make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
        if constexpr(C==2)*reinterpret_cast<float2*>(ptr)=make_float2(acc[i][0],acc[i][1]);
        if constexpr(C==1)*ptr=acc[i][0];
    }
    __syncthreads();
    #pragma unroll
    for(int idx=0;idx<24*T;idx+=128){
        int i=(idx+threadIdx.x)/T, j=threadIdx.x%T;
        float l=__fadd_rn(tile[0][i][j],tile[1][i][j]);
        float h=__fadd_rn(tile[2][i][j],tile[3][i][j]);
        S[(blockIdx.y*24+i)*N+blockIdx.x*T+j]=__fadd_rn(l,h);
    }
}
