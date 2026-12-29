// Exact FP32 SIMT projection, one CTA processes a 24x32 output tile for one split.
template<int C, int R>
__device__ __forceinline__ void micro(const float* __restrict__ X, const float* __restrict__ W, float (&acc)[R][C]){
    float a[R], b[C];
    if constexpr(C==4) *reinterpret_cast<float4*>(b)=*reinterpret_cast<const float4*>(W);
    if constexpr(C==2) *reinterpret_cast<float2*>(b)=*reinterpret_cast<const float2*>(W);
    if constexpr(C==1) b[0]=*W;
    if constexpr(R%4==0){
        #pragma unroll
        for(int i=0;i<R;i+=4)*reinterpret_cast<float4*>(a+i)=*reinterpret_cast<const float4*>(X+i);
    }else{
        #pragma unroll
        for(int i=0;i<R;i+=2)*reinterpret_cast<float2*>(a+i)=*reinterpret_cast<const float2*>(X+i);
    }
    #pragma unroll
    for(int i=0;i<R;++i){
        #pragma unroll
        for(int j=0;j<C;++j)acc[i][j]=__fmaf_rn(a[i],b[j],acc[i][j]);
    }
}

template<int K,int C,int U,bool PRE>
__device__ __forceinline__ void multiply(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ S){
    constexpr int N=K==1024?3072:1024;
    constexpr int L=K==1024?342:308;
    constexpr int R=24/C, G=32/C;
    constexpr int PAD=((L+31)/32)*32;
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int col=blockIdx.x*32+(lane%G)*C;
    int row=lane/G*R;
    int base=blockIdx.y*L;
    float acc[R][C]={};
    if constexpr(PRE){
        int z=(blockIdx.y*4+warp)*(PAD/4);
        #pragma unroll U
        for(int i=0;i<PAD/4;++i)micro<C,R>(X+(z+i)*24+row,W+(z+i)*N+col,acc);
    }else{
        int start=base+warp*8;
        #pragma unroll
        for(int i=0;i<L/32;++i){
            #pragma unroll
            for(int j=0;j<8;++j){
                int k=start+i*32+j;
                micro<C,R>(X+k*24+row,W+k*N+col,acc);
            }
        }
        #pragma unroll
        for(int j=0;j<8;++j){
            int k=start+(L/32)*32+j;
            if(k<base+L && k<K)micro<C,R>(X+k*24+row,W+k*N+col,acc);
        }
    }
    __shared__ float tile[4][24][32];
    #pragma unroll
    for(int i=0;i<R;++i){
        float *ptr=&tile[warp][row+i][(lane%G)*C];
        if constexpr(C==4)*reinterpret_cast<float4*>(ptr)=make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
        if constexpr(C==2)*reinterpret_cast<float2*>(ptr)=make_float2(acc[i][0],acc[i][1]);
        if constexpr(C==1)*ptr=acc[i][0];
    }
    __syncthreads();
    #pragma unroll
    for(int r=0;r<24;r+=4){
        int i=r+warp;
        float l=__fadd_rn(tile[0][i][lane],tile[1][i][lane]);
        float h=__fadd_rn(tile[2][i][lane],tile[3][i][lane]);
        S[(blockIdx.y*24+i)*N+blockIdx.x*32+lane]=__fadd_rn(l,h);
    }
}

template<int N, int S>
__device__ __forceinline__ void finish(const float *s,const float *b,float *out){
    int i=blockIdx.x*256+threadIdx.x;
    float z=s[i];
    #pragma unroll
    for(int j=1;j<S;++j)z=__fadd_rn(z,s[i+j*N*24]);
    out[i]=__fadd_rn(z,b[i%N]);
}
extern "C" __global__ void final1024(const float *s,const float *b,float *out){finish<3072,3>(s,b,out);}
extern "C" __global__ void final3072(const float *s,const float *b,float *out){finish<1024,10>(s,b,out);}

template<int K>
__device__ __forceinline__ void rearrange(const float* x,float* y){
    constexpr int L=K==1024?342:308;
    constexpr int P=((L+31)/32)*32;
    __shared__ float temp[24][33];
    int t=threadIdx.x;
    int lane=t%32;
    int j=blockIdx.x*32+lane;
    int k=(j/P)*L+(j%P)/(P/4)*8+(j%(P/4))/8*32+j%8;
    #pragma unroll
    for(int i=0;i<24;i+=8){
        int row=i+t/32;
        temp[row][lane]=(k<K && k<(j/P+1)*L)?x[row*K+k]:0.f;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<768;i+=256)y[blockIdx.x*768+t+i]=temp[(t+i)%24][(t+i)/24];
}
extern "C" __global__ void pack1024(const float *x,float *y){rearrange<1024>(x,y);}
extern "C" __global__ void pack3072(const float *x,float *y){rearrange<3072>(x,y);}
