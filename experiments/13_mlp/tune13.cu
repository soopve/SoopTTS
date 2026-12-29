// Filter-major tiles. One warp computes a 24 x T tile with one of four partial sums.
template<int K,int T,int C,int U,bool FLAT>
__device__ __forceinline__ void tuned(const float* __restrict__ X,const float* __restrict__ W,float* __restrict__ S){
    constexpr int N=K==1024?3072:1024;
    constexpr int PARTS=K==1024?3:10;
    constexpr int STEP=K==1024?88:80;
    constexpr int G=T/C,R=24*G/32;
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int col=(lane%G)*C, row=lane/G*R;
    int start=(blockIdx.y*4+warp)*STEP;
    int addr=(FLAT?start*N:(blockIdx.x*PARTS*4*STEP+start)*T)+(FLAT?blockIdx.x*T:0)+col;
    float acc[R][C]={};
    #pragma unroll U
    for(int i=0;i<STEP;++i)micro<C,R>(X+(start+i)*24+row,W+addr+i*(FLAT?N:T),acc);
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
