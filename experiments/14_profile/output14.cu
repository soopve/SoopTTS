// Exact layout of the K=1024 sliced FP32 reductions of DiT attention on sm_86.
// X is [24,1024] in row-major order. Produce the same permutation as the packed weights.
extern "C" __global__ void permute_out(const float* x,float* y){
    __shared__ float tmp[24][33];
    int t=threadIdx.x, lane=t%32;
    int j=blockIdx.x*32+lane;
    int k=j/512*512+j%512/128*8+j%128/8*32+j%8;
    #pragma unroll
    for(int i=0;i<24;i+=8)tmp[i+t/32][lane]=x[(i+t/32)*1024+k];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<768;i+=256)y[blockIdx.x*768+t+i]=tmp[(t+i)%24][(t+i)/24];
}

template<int N,int T,int C,int U,int P>
__device__ __forceinline__ void attention_mm(const float* __restrict__ X,const float* __restrict__ W,float* __restrict__ S){
    constexpr int G=T/C, R=24*G/32;
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int col=(lane%G)*C,row=lane/G*R;
    int start=(blockIdx.y*P+warp)*128;
    int addr=(blockIdx.x*1024+start)*T+col;
    float acc[R][C]={};
    #pragma unroll U
    for(int i=0;i<128;++i)micro<C,R>(X+(start+i)*24+row,W+addr+i*T,acc);
    if constexpr(P==1){
        #pragma unroll
        for(int r=0;r<R;++r){
            float* dst=S+(blockIdx.y*24+row+r)*N+blockIdx.x*T+col;
            if constexpr(C==4)*reinterpret_cast<float4*>(dst)=make_float4(acc[r][0],acc[r][1],acc[r][2],acc[r][3]);
            if constexpr(C==2)*reinterpret_cast<float2*>(dst)=make_float2(acc[r][0],acc[r][1]);
            if constexpr(C==1)*dst=acc[r][0];
        }
    }else{
        __shared__ __align__(16) float tile[P][24][T];
        #pragma unroll
        for(int r=0;r<R;++r){
            float* dst=&tile[warp][row+r][col];
            if constexpr(C==4)*reinterpret_cast<float4*>(dst)=make_float4(acc[r][0],acc[r][1],acc[r][2],acc[r][3]);
            if constexpr(C==2)*reinterpret_cast<float2*>(dst)=make_float2(acc[r][0],acc[r][1]);
            if constexpr(C==1)*dst=acc[r][0];
        }
        __syncthreads();
        #pragma unroll
        for(int z=0;z<24*T;z+=32*P){
            int i=(z+threadIdx.x)/T,j=threadIdx.x%T;
            float a=__fadd_rn(tile[0][i][j],tile[1][i][j]);
            if constexpr(P==4)a=__fadd_rn(a,__fadd_rn(tile[2][i][j],tile[3][i][j]));
            S[(blockIdx.y*24+i)*N+blockIdx.x*T+j]=a;
        }
    }
}
template<int P,int Size>
__device__ __forceinline__ float collapse(const float* s){
    float v[8/P];
    #pragma unroll
    for(int i=0;i<8/P;++i)v[i]=s[i*Size];
    if constexpr(P==1){
        #pragma unroll
        for(int i=0;i<4;++i)v[i]=__fadd_rn(v[2*i],v[2*i+1]);
    }
    if constexpr(P<=2){
        v[0]=__fadd_rn(v[0],v[1]);v[1]=__fadd_rn(v[2],v[3]);
    }
    return __fadd_rn(v[0],v[1]);
}
template<int P,bool RES>
__device__ __forceinline__ void finish_out(const float* s,const float* bias,const float* gate,const float* x,float* out,int stride){
    int i=blockIdx.x*256+threadIdx.x;
    float y=__fadd_rn(collapse<P,24576>(s+i),bias[i%1024]);
    if constexpr(RES)y=__fadd_rn(x[i],__fmul_rn(gate[(i/12288)*stride+i%1024],y));
    out[i]=y;
}
