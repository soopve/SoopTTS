// Preceding scale + shift from B, storing into [8,128,24] instead of [24,1024].
// No QKV calculation occurs in this input stage.
extern "C" __global__ void layout15(const float* x,const float* m,const float* a,float* out,int ms,int as){
    __shared__ float t[24][33];
    int tid=threadIdx.x,j=blockIdx.x*32+tid%32;
    int k=j/512*512+j%512/128*8+j%128/8*32+j%8;
    #pragma unroll
    for (int i=0;i<24;i+=8){
        int row=i+tid/32;
        t[row][tid%32]=__fadd_rn(__fmul_rn(x[row*1024+k],m[row/12*ms+k]),a[row/12*as+k]);
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<768;i+=256)out[blockIdx.x*768+tid+i]=t[(tid+i)%24][(tid+i)/24];
}

__device__ __forceinline__ float2 plus2(float2 a,float2 b){
    return make_float2(__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y));
}
__device__ __forceinline__ float2 get2(const float* p){
    return *reinterpret_cast<const float2*>(p);
}
__device__ __forceinline__ void put2(float* p,float2 v){
    *reinterpret_cast<float2*>(p)=v;
}
template<bool TRACE>
__device__ __forceinline__ void emit15(float2 y,int row,int j,const float* b,const float* c,const float* s,
                                      float* q,float* k,float* v,float* raw){
    y=plus2(y,get2(b+j));
    if constexpr(TRACE)put2(raw+row*3072+j,y);
    if(j>=2048){
        put2(v+row*1024+j-2048,y);
    }else{
        int pos=(row%12)*64+j%64;
        float2 co=get2(c+pos),si=get2(s+pos);
        float2 z=make_float2(__fadd_rn(__fmul_rn(y.x,co.x),__fmul_rn(-y.y,si.x)),
                             __fadd_rn(__fmul_rn(y.y,co.y),__fmul_rn( y.x,si.y)));
        put2((j<1024?q:k)+(row/12)*12288+(j%1024/64)*768+pos,z);
    }
}

// Eight warps compute eight partial sums in order. One block owns the final outputs.
// Multiplication, reduction, bias, pairwise rotation and Q/K/V layout in a single launch.
template<int M,int T,int C,int U,bool TRACE,bool GROUP=false>
__device__ __forceinline__ void project15(const float* __restrict__ x,const float* __restrict__ w,const float* b,
                                          const float* co,const float* si,float* q,float* k,float* v,float* raw){
    constexpr int G=T/C,R=M*G/32;
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    int col=(lane%G)*C, row=lane/G*R;
    int block=GROUP?blockIdx.y:blockIdx.x;
    int m0=(GROUP?blockIdx.x:blockIdx.y)*M;
    int j0=block*T;
    const float* xx=x+warp*128*24+m0+row;
    const float* ww=w+(block*1024+warp*128)*T+col;
    float acc[R][C]={};
    #pragma unroll U
    for(int i=0;i<128;++i){
        if constexpr(R%2==0)micro<C,R>(xx+i*24,ww+i*T,acc);
        else{
            float4 t=*reinterpret_cast<const float4*>(ww+i*T);
            #pragma unroll
            for(int r=0;r<R;++r){
                float a=xx[i*24+r];
                acc[r][0]=__fmaf_rn(a,t.x,acc[r][0]);
                acc[r][1]=__fmaf_rn(a,t.y,acc[r][1]);
                acc[r][2]=__fmaf_rn(a,t.z,acc[r][2]);
                acc[r][3]=__fmaf_rn(a,t.w,acc[r][3]);
            }
        }
    }
    __shared__ __align__(16) float tile[8][M][T];
    #pragma unroll
    for(int r=0;r<R;++r){
        float* ptr=&tile[warp][row+r][col];
        if constexpr(C==4)*reinterpret_cast<float4*>(ptr)=make_float4(acc[r][0],acc[r][1],acc[r][2],acc[r][3]);
        if constexpr(C==2)put2(ptr,make_float2(acc[r][0],acc[r][1]));
        if constexpr(C==1)*ptr=acc[r][0];
    }
    __syncthreads();
    #pragma unroll
    for(int z=0;z<M*T/2;z+=256){
        int addr=(z+tid)*2;
        if(addr<M*T){
            int r=addr/T,j=addr%T;
            float2 parts[8];
            #pragma unroll
            for(int i=0;i<8;++i)parts[i]=get2(&tile[i][r][j]);
            float2 a=plus2(plus2(parts[0],parts[1]),plus2(parts[2],parts[3]));
            float2 h=plus2(plus2(parts[4],parts[5]),plus2(parts[6],parts[7]));
            emit15<TRACE>(plus2(a,h),m0+r,j0+j,b,co,si,q,k,v,raw);
        }
    }
}
