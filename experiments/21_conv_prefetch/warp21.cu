// sm_86, 32 threads, grid (64,2,1). X[24,1024] -> Y[2,24,1024].
// Existing W[2,1536,1024] -> view(2,192,2,4,64,2,8).permute(0,4,1,6,3,2,5).contiguous().
// OPT bits: 1 bypass L1, 2 pad rows in shared memory, 4 reuse X across all three taps.
namespace convwarp21 {
template<int OPT>
__device__ __forceinline__ void copy16(unsigned *dst,const float *src) {
    unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr(OPT&1)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a),"l"(src) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a),"l"(src) : "memory");
}

template<int K,int D,int OPT>
struct Layout {
    static constexpr bool REUSE=(OPT&4)!=0;
    static constexpr int SX=(REUSE?64:K)+((OPT&2)?4:0);
    static constexpr int ROWS=REUSE?28:24;
    static constexpr int XSIZE=(REUSE?2:D)*SX*ROWS;
    static constexpr int WSIZE=D*K*16;

    __device__ __forceinline__ static void issue(unsigned *sm,const float *X,const float *W,int i) {
        const int lane=threadIdx.x,start=i*K;
        unsigned *ws=sm+i%D*K*16;
        #pragma unroll
        for(int j=0;j<K*16;j+=128)
            copy16<OPT>(ws+j+4*lane,W+start*16+j+4*lane);

        const int ch=start/192*128+blockIdx.y*64;
        if constexpr(REUSE){
            // The first weight tile of a triplet brings in all 24 unshifted rows.
            // Alternate two input buffers. The four halo rows are initialized once.
            if(start%192==0){
                unsigned *xs=sm+WSIZE+(start/192%2)*ROWS*SX;
                #pragma unroll
                for(int j=0;j<24;j+=2){
                    int r=j+lane/16,t=lane%16*4;
                    copy16<OPT>(xs+(r+r/12*2+1)*SX+t,X+r*1024+ch+t);
                }
            }
        }else{
            unsigned *xs=sm+WSIZE+i%D*ROWS*SX;
            const int shift=start/64%3-1;
            #pragma unroll
            for(int j=0;j<24*K;j+=128){
                int v=j+4*lane;
                if(v<24*K){
                    int r=v/K,t=v%K;
                    unsigned *dst=xs+r*SX+t;
                    if((unsigned)(r%12+shift)<12)
                        copy16<OPT>(dst,X+(r+shift)*1024+ch+start%64+t);
                    else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ __forceinline__ static void compute(const unsigned *sm,int i,float (&acc)[3][4]) {
        const int lane=threadIdx.x,start=i*K;
        const uint4 *ws=reinterpret_cast<const uint4*>(sm+i%D*K*16);
        const unsigned *xs=sm+WSIZE+(REUSE?start/192%2:i%D)*ROWS*SX;
        #pragma unroll
        for(int k=0;k<K;k+=8){
            const uint4 a=ws[(k/8)*32+lane];
            #pragma unroll
            for(int n=0;n<3;++n){
                int r=lane/4+8*n;
                int row=REUSE?r+r/12*2+start/64%3:r;
                const unsigned *b=xs+row*SX+(REUSE?start%64:0)+k+lane%4;
                // Identical bit conversion to the direct path in split11._mat.
                unsigned u=(b[0]+4096u)&0xffffe000u;
                unsigned v=(b[4]+4096u)&0xffffe000u;
                float *z=acc[n];
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                    : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(u),"r"(v));
            }
        }
    }
};
}

template<int K,int D,int OPT>
__device__ __forceinline__ void warp21(const float *__restrict__ X,
                                       const float *__restrict__ W,
                                       float *__restrict__ Y) {
    using L=convwarp21::Layout<K,D,OPT>;
    static_assert(K==8 || K==16 || K==32 || K==64);
    static_assert(D>=2 && D<=6 && OPT>=0 && OPT<8);
    static_assert(!L::REUSE || (K<=32 && D<=192/K+1));
    static_assert(4*(L::WSIZE+L::XSIZE)<=49152);
    __shared__ __align__(16) unsigned sm[L::WSIZE+L::XSIZE];
    const int lane=threadIdx.x;
    constexpr int N=1536/K;
    const float *w=W+(blockIdx.y*64+blockIdx.x)*1536*16;
    float acc[3][4]={};
    if constexpr(L::REUSE){
        #pragma unroll
        for(int j=0;j<8;++j){
            int row=j/4*28+(j%4)/2*14+j%2*13;
            sm[L::WSIZE+row*L::SX+lane]=0;
            sm[L::WSIZE+row*L::SX+lane+32]=0;
        }
    }
    #pragma unroll
    for(int i=0;i<D-1;++i)L::issue(sm,X,w,i);
    #pragma unroll 1
    for(int i=0;i<N;++i){
        const int next=i+D-1;
        if(next<N){
            L::issue(sm,X,w,next);
            asm volatile("cp.async.wait_group %0;" :: "n"(D-1) : "memory");
        }else{
            // All remaining tiles have already been issued. No out-of-range reads.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp();
        L::compute(sm,i,acc);
        __syncwarp();
    }
    #pragma unroll
    for(int n=0;n<3;++n){
        int idx=(blockIdx.y*24+n*8+lane%4*2)*1024+blockIdx.x*16+lane/4;
        #pragma unroll
        for(int t=0;t<4;++t)
            Y[idx+t%2*1024+t/2*8]=acc[n][t];
    }
}
