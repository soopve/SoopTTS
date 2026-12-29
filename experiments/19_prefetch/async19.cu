// Overlap loading the next K tiles with the current 24 x 32 SIMT dot product.
// Include matrix13.cu first for the unchanged micro<4,6> FP32 arithmetic.
// OPTION: bit 0 copies X as well as W, bit 1 uses .ca rather than .cg.
namespace pipe19 {

template<int OPTION>
__device__ __forceinline__ void copy16(float *dst, const float *src) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr (OPTION & 2) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                     :: "r"(d), "l"(src) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(d), "l"(src) : "memory");
    }
}

template<int TILE,int OPTION>
__device__ __forceinline__ void issue(float *slot, const float *X, const float *W, int lane) {
    // Each lane transfers a disjoint 16-byte vector. W is packed in rows of 32.
    #pragma unroll
    for(int n=0; n<TILE*32; n+=128) {
        int i=n+4*lane;
        copy16<OPTION>(slot+i,W+i);
    }
    if constexpr (OPTION & 1) {
        #pragma unroll
        for(int n=0; n<TILE*24; n+=128) {
            int i=n+4*lane;
            if(i<TILE*24) copy16<OPTION>(slot+TILE*32+i,X+i);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int TILE,int OPTION,int PENDING>
__device__ __forceinline__ void consume(const float *slot, const float *X,
                                        int row, int col, float (&acc)[6][4]) {
    // Every lane waits for its own transfers before reading other lanes' data.
    asm volatile("cp.async.wait_group %0;" :: "n"(PENDING) : "memory");
    __syncwarp();
    const float *a = (OPTION & 1) ? slot+TILE*32 : X;
    #pragma unroll
    for(int i=0; i<TILE; ++i)
        micro<4,6>(a+i*24+row,slot+i*32+col,acc);
    // No lane may overwrite this slot until all lanes have read it.
    __syncwarp();
}
} // namespace pipe19

template<int K,int TILE,int DEPTH,int OPTION>
__device__ __forceinline__ void async19(const float* __restrict__ X,
                                        const float* __restrict__ W,
                                        float* __restrict__ S) {
    static_assert(K==1024 || K==3072);
    static_assert(TILE==4 || TILE==8);
    static_assert(DEPTH>=2 && DEPTH<=4 && OPTION>=0 && OPTION<=3);
    constexpr int N=K==1024 ? 3072 : 1024;
    constexpr int PARTS=K==1024 ? 3 : 10;
    constexpr int STEP=K==1024 ? 88 : 80;
    constexpr int TILES=STEP/TILE;
    constexpr int SLOT=TILE*((OPTION & 1) ? 56 : 32);
    constexpr int STRIDE=DEPTH*SLOT > 24*32 ? DEPTH*SLOT : 24*32;
    static_assert(STEP%TILE==0 && TILES>=DEPTH);
    // Each warp owns its ring, which doubles as the partial-sums buffer.
    __shared__ __align__(16) float sm[4][STRIDE];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int row=(lane/8)*6, col=(lane%8)*4;
    int start=(blockIdx.y*4+warp)*STEP;
    const float *x=X+start*24;
    const float *w=W+(blockIdx.x*PARTS*4*STEP+start)*32;
    float *ring=sm[warp];
    float acc[6][4]={};
    #pragma unroll
    for(int j=0; j<DEPTH-1; ++j)
        pipe19::issue<TILE,OPTION>(ring+j*SLOT,x+j*TILE*24,w+j*TILE*32,lane);
    #pragma unroll 1
    for(int i=0; i<=TILES-DEPTH; ++i) {
        int j=i+DEPTH-1;
        pipe19::issue<TILE,OPTION>(ring+(j%DEPTH)*SLOT,x+j*TILE*24,w+j*TILE*32,lane);
        pipe19::consume<TILE,OPTION,DEPTH-1>(ring+(i%DEPTH)*SLOT,x+i*TILE*24,row,col,acc);
    }
    // Drain without speculative reads past the final physical W or X row.
    if constexpr (DEPTH>=4)
        pipe19::consume<TILE,OPTION,2>(ring+((TILES-3)%DEPTH)*SLOT,x+(TILES-3)*TILE*24,row,col,acc);
    if constexpr (DEPTH>=3)
        pipe19::consume<TILE,OPTION,1>(ring+((TILES-2)%DEPTH)*SLOT,x+(TILES-2)*TILE*24,row,col,acc);
    pipe19::consume<TILE,OPTION,0>(ring+((TILES-1)%DEPTH)*SLOT,x+(TILES-1)*TILE*24,row,col,acc);

    // Preserve the four-way reduction tree and split ordering of tune13.cu.
    #pragma unroll
    for(int i=0;i<6;++i)
        *reinterpret_cast<float4*>(ring+(row+i)*32+col) =
            make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
    __syncthreads();
    #pragma unroll
    for(int offset=0;offset<24*32;offset+=128) {
        int p=offset+threadIdx.x;
        float lo=__fadd_rn(sm[0][p],sm[1][p]);
        float hi=__fadd_rn(sm[2][p],sm[3][p]);
        S[(blockIdx.y*24+p/32)*N+blockIdx.x*32+p%32]=__fadd_rn(lo,hi);
    }
}
