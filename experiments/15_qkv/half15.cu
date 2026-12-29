// Two independent K=512 GEMMs write [2,24,3072]. Every lane owns an adjacent
// pair, so both RoPE coordinates use the same rounded source products as B.
__device__ __forceinline__ float2 add_half(const float2* s,const float2* b,int i,int j) {
    float2 u=s[i],v=s[i+36864],bias=b[j];
    return make_float2(__fadd_rn(__fadd_rn(u.x,v.x),bias.x),
                       __fadd_rn(__fadd_rn(u.y,v.y),bias.y));
}

__device__ __forceinline__ float2 turn_pair(float2 v,float2 c,float2 s) {
    return make_float2(__fadd_rn(__fmul_rn(v.x,c.x),__fmul_rn(-v.y,s.x)),
                       __fadd_rn(__fmul_rn(v.y,c.y),__fmul_rn( v.x,s.y)));
}

template<bool JOIN>
__device__ __forceinline__ void halves(const float2* s,const float2* b,const float2* cs,
    const float2* sn,float2* q,float2* k,float2* v) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int row=id/512, col=id%512;
    int time=row%12, head=col/32, chan=col%32;
    int i=row*1536+col, pos=time*32+chan;
    int out=(row/12*16+head)*384+pos;
    if constexpr(JOIN) {
        float2 c=cs[pos],d=sn[pos];
        float2 a=add_half(s,b,i,col);
        float2 z=add_half(s,b,i+512,col+512);
        float2 w=add_half(s,b,i+1024,col+1024);
        q[out]=turn_pair(a,c,d);
        k[out]=turn_pair(z,c,d);
        v[id]=w;
    } else {
        int part=blockIdx.y;
        float2 a=add_half(s,b,i+part*512,col+part*512);
        if(part==2)v[id]=a;
        else (part==0?q:k)[out]=turn_pair(a,cs[pos],sn[pos]);
    }
}
extern "C" __global__ void joint(const float2*s,const float2*b,const float2*c,const float2*d,
    float2*q,float2*k,float2*v){ halves<true>(s,b,c,d,q,k,v); }
extern "C" __global__ void separate(const float2*s,const float2*b,const float2*c,const float2*d,
    float2*q,float2*k,float2*v){ halves<false>(s,b,c,d,q,k,v); }
extern "C" __global__ void audit_sum(const float2*s,const float2*b,float2*y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    y[i]=add_half(s,b,i,i%1536);
}
