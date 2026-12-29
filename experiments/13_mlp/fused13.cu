// Four partial sequences per K split. Transpose 24 rows as we write each intermediate.
template<int K>
__device__ __forceinline__ int source_k(int j) {
    constexpr int L=K==1024?342:308;
    constexpr int P=K==1024?352:320;
    int local=(j%P)/(P/4)*8+(j%(P/4))/8*32+j%8;
    int k=j/P*L+local;
    return (local<L && k<K)?k:-1;
}

template<int K>
__device__ __forceinline__ void input_tiles(const float* __restrict__ x,
        const float* __restrict__ b,const float* __restrict__ add,float *y,int strideB,int strideA){
    __shared__ float temp[24][33];
    int t=threadIdx.x;
    int lane=t%32;
    int j=blockIdx.x*32+lane;
    int k=source_k<K>(j);
    #pragma unroll
    for(int i=0;i<24;i+=8){
        int row=i+t/32;
        float v=0.f;
        if(k>=0){
            int idx=row*K+k;
            if constexpr(K==1024){
                v=__fadd_rn(__fmul_rn(x[idx],b[(row/12)*strideB+k]),add[(row/12)*strideA+k]);
            }else{
                float z=__fadd_rn(__fadd_rn(x[idx],x[73728+idx]),x[147456+idx]);
                v=geluf(__fadd_rn(z,b[k]),0);
            }
        }
        temp[row][lane]=v;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<768;i+=256)y[blockIdx.x*768+t+i]=temp[(t+i)%24][(t+i)/24];
}

extern "C" __global__ void start_mlp(const float*x,const float*g,const float*s,float*y,int strideG,int strideS){
    input_tiles<1024>(x,g,s,y,strideG,strideS);
}
extern "C" __global__ void mid_mlp(const float*x,const float*b,float*y){
    input_tiles<3072>(x,b,nullptr,y,0,0);
}
extern "C" __global__ void end_mlp(const float *x,const float *bias,const float* gate,const float* skip,float *out,int stride){
    int i=blockIdx.x*256+threadIdx.x;
    int a=(i/12288)*stride+i%1024;
    float v=x[i];
    #pragma unroll
    for(int j=1;j<10;++j)v=__fadd_rn(v,x[j*24576+i]);
    float y=__fadd_rn(v,bias[i%1024]);
    out[i]=__fadd_rn(skip[i],__fmul_rn(gate[a],y));
}
