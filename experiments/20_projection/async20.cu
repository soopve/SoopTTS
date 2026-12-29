// Include matrix13.cu first. Input and weight layouts match permute_out and pack14.
// Each warp owns one 128-element dot-product slice and its own asynchronous ring.
namespace projection20 {
__device__ __forceinline__ void copy16(float* dst,const float* src){
    unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(a),"l"(src) : "memory");
}

template<int T,int M,int K,int DIRECT>
__device__ __forceinline__ void issue(float* slot,const float* X,const float* W,int lane,int start){
    #pragma unroll
    for(int i=0;i<K*T;i+=128){
        int j=i+4*lane;
        if(j<K*T)copy16(slot+j,W+j);
    }
    #pragma unroll
    for(int i=0;i<K*M;i+=128){
        int j=i+4*lane;
        if(j<K*M){
            if constexpr(DIRECT==0)copy16(slot+K*T+j,X+(j/M)*24+j%M);
            else{
                constexpr int V=K<8?K:8;
                int r=(j/V)%M;
                int l=start+j/(V*M)*V+j%V;
                int k=l/512*512+l%512/128*8+l%128/8*32+l%8;
                copy16(slot+K*T+(j/V)*(V+DIRECT-1)+j%V,X+r*1024+k);
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int T,int M,int K,int PENDING,int R,int C,int DIRECT>
__device__ __forceinline__ void consume(const float* slot,int row,int col,float (&acc)[R][C]){
    asm volatile("cp.async.wait_group %0;" :: "n"(PENDING) : "memory");
    __syncwarp();
    #pragma unroll
    for(int k=0;k<K;++k){
        if constexpr(DIRECT==0)micro<C,R>(slot+K*T+k*M+row,slot+k*T+col,acc);
        else{
            constexpr int V=K<8?K:8;
            float b[C];
            if constexpr(C==4)*reinterpret_cast<float4*>(b)=*reinterpret_cast<const float4*>(slot+k*T+col);
            if constexpr(C==2)*reinterpret_cast<float2*>(b)=*reinterpret_cast<const float2*>(slot+k*T+col);
            if constexpr(C==1)b[0]=slot[k*T+col];
            #pragma unroll
            for(int i=0;i<R;++i){
                float a=slot[K*T+(k/V*M+row+i)*(V+DIRECT-1)+k%V];
                #pragma unroll
                for(int j=0;j<C;++j)acc[i][j]=__fmaf_rn(a,b[j],acc[i][j]);
            }
        }
    }
    __syncwarp();
}
} // namespace projection20

template<int T,int C,int P,int K,int D,int M=24,bool RES=false,int DIRECT=0>
__device__ __forceinline__ void async20(const float* __restrict__ X,
                                       const float* __restrict__ W,
                                       float* __restrict__ S,
                                       const float* bias=nullptr,const float* gate=nullptr,
                                       const float* x0=nullptr,int stride=0){
    static_assert(T==8 || T==16 || T==32);
    static_assert(C==1 || C==2 || C==4);
    static_assert(P==1 || P==2 || P==4 || P==8);
    static_assert(K==4 || K==8 || K==16 || K==32);
    static_assert(D>=2 && D<=4 && 128/K>=D);
    static_assert(M%4==0 && 24%M==0 && (M*T)%(64*C)==0);
    static_assert(DIRECT==0 || (M==24 && (DIRECT==1 || DIRECT==5)));
    constexpr int V=K<8?K:8;
    constexpr int G=T/C,R=M*G/32,N=128/K,SLOT=K*(M+T)+(DIRECT?K/V*M*(DIRECT-1):0);
    constexpr int STRIDE=D*SLOT>M*T ? D*SLOT : M*T;
    static_assert(P*STRIDE*4<=49152);
    __shared__ __align__(16) float sm[P][STRIDE];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=(lane/G)*R,col=(lane%G)*C;
    int start=(blockIdx.y*P+warp)*128,offset=blockIdx.z*M;
    const float* x=DIRECT?X:X+start*24+offset;
    const float* w=W+(blockIdx.x*1024+start)*T;
    float* ring=sm[warp];
    float acc[R][C]={};
    #pragma unroll
    for(int i=0;i<D-1;++i)
        projection20::issue<T,M,K,DIRECT>(ring+i*SLOT,DIRECT?x:x+i*K*24,w+i*K*T,lane,start+i*K);
    #pragma unroll 1
    for(int i=0;i<=N-D;++i){
        int j=i+D-1;
        projection20::issue<T,M,K,DIRECT>(ring+(j%D)*SLOT,DIRECT?x:x+j*K*24,w+j*K*T,lane,start+j*K);
        projection20::consume<T,M,K,D-1,R,C,DIRECT>(ring+(i%D)*SLOT,row,col,acc);
    }
    // Drain only outstanding tiles. Never enqueue an out-of-bounds load.
    if constexpr(D>=4)
        projection20::consume<T,M,K,2,R,C,DIRECT>(ring+((N-3)%D)*SLOT,row,col,acc);
    if constexpr(D>=3)
        projection20::consume<T,M,K,1,R,C,DIRECT>(ring+((N-2)%D)*SLOT,row,col,acc);
    projection20::consume<T,M,K,0,R,C,DIRECT>(ring+((N-1)%D)*SLOT,row,col,acc);

    // Reuse the drained ring, keeping the original binary FP32 reduction tree.
    #pragma unroll
    for(int i=0;i<R;++i){
        float* dst;
        if constexpr(P==1)dst=S+(blockIdx.y*24+offset+row+i)*1024+blockIdx.x*T+col;
        else dst=ring+(row+i)*T+col;
        if constexpr(C==4)*reinterpret_cast<float4*>(dst)=make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
        if constexpr(C==2)*reinterpret_cast<float2*>(dst)=make_float2(acc[i][0],acc[i][1]);
        if constexpr(C==1)*dst=acc[i][0];
    }
    if constexpr(P>1){
        __syncthreads();
        #pragma unroll
        for(int i=0;i<M*T;i+=32*P){
            int j=i+threadIdx.x;
            if(j<M*T){
                float lo=__fadd_rn(sm[0][j],sm[1][j]);
                if constexpr(P>=4)lo=__fadd_rn(lo,__fadd_rn(sm[2][j],sm[3][j]));
                int pos=(blockIdx.y*24+offset+j/T)*1024+blockIdx.x*T+j%T;
                if constexpr(P==8){
                    float hi=__fadd_rn(__fadd_rn(sm[4][j],sm[5][j]),__fadd_rn(sm[6][j],sm[7][j]));
                    lo=__fadd_rn(__fadd_rn(lo,hi),bias[pos%1024]);
                    if constexpr(RES)lo=__fadd_rn(x0[pos],__fmul_rn(gate[(pos/12288)*stride+pos%1024],lo));
                }
                S[pos]=lo;
            }
        }
    }
}
