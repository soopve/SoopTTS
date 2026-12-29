"""One QKV operation with the same cuBLASLt split, reduction and layout as 3 separate calls."""
from lt12 import *
import triton
import triton.language as tl


@triton.jit
def _rope3(QKV,Cos,Sin,OutQ,OutK,V):
    i=tl.program_id(0)*256+tl.arange(0,256)
    channel=i%64
    time=i//64%12
    head=i//768%16
    row=i//12288
    j=(row*12+time)*3072+head*64+channel
    c=tl.load(Cos+i%768)
    s=tl.load(Sin+i%768)
    q=tl.load(QKV+j)
    k=tl.load(QKV+j+1024)
    q2=tl.load(QKV+(j^1))
    k2=tl.load(QKV+(j^1)+1024)
    v=tl.load(QKV+j+2048)
    tl.store(OutQ+i,(q*c)+(tl.where(channel%2==0,-q2,q2)*s))
    tl.store(OutK+i,(k*c)+(tl.where(channel%2==0,-k2,k2)*s))
    tl.store(V+(row*12+time)*1024+head*64+channel,v)


class QKV:
    """Keep the selected workspace, weights and biases alive as long as the graph."""
    def __init__(self,core):
        self.work=workspace()
        self.plan=Plan(1024,3072,self.work)
        source=Plan(1024,1024,self.work)
        attns=[b.attn for b in core.dit.blocks]
        if len(attns)!=11 or any(a.heads!=16 for a in attns):raise ValueError("Unexpected attention shape")
        self.fused={a:tuple(qkv_params(a)) for a in attns}
        try:
            cfg=dict(id=1,tile=11,split=2,reduction=4,stage=0)
            choices=source.algorithms(attns[0].to_q.bias,8)
            valid=[algo for algo in choices if info(algo)==cfg and self.plan.compatible(algo,self.fused[attns[0]][1])]
        finally:
            source.close()
        if not valid:
            self.close()
            raise ValueError("The required cuBLASLt algorithm is unavailable on this system.")
        self.algo=valid[0]
        x=torch.arange(24576,device=self.work.device,dtype=torch.float32).sin().reshape(2,12,1024)
        for a in attns:
            refq=torch.cat([a.to_q(x),a.to_k(x),a.to_v(x)],-1)
            if changed(refq,self.project(a,x)):
                self.close()
                raise ValueError("QKV projection failed bitwise verification.")

    def project(self,a,x):
        return self.plan.run(x,*self.fused[a],self.algo)

    def attend(self,fixed,a,x,compact):
        qkv=self.project(a,x)
        qr=torch.empty((2,16,12,64),device=x.device,dtype=x.dtype)
        kr=torch.empty_like(qr)
        v=torch.empty_like(x)
        _rope3[(96,)](qkv,fixed.cos,fixed.sin,qr,kr,v,enable_fp_fusion=False)
        v=v.view(2,12,16,64).transpose(1,2)
        y=F.scaled_dot_product_attention(qr,kr,v,attn_mask=None,dropout_p=0.,is_causal=False)
        y=y.transpose(1,2).reshape(2,12,1024).to(qkv.dtype)
        return a.to_out[1](a.to_out[0](y))

    def close(self):
        if self.plan is not None:
            self.plan.close()
            self.plan=None

    def drop_unpacked(self):
        # Only for the private inference model, after all checks and capture.
        for a in self.fused:
            a.to_q=a.to_k=a.to_v=None


class PackedRunner(GraphBase):
    @torch.inference_mode()
    def __init__(self,model,*,inspect_nodes=False,keep_original=False):
        self.qkv=QKV(model.tts_core)
        try:
            super().__init__(model,"T",inspect_nodes=inspect_nodes)
            torch.cuda.synchronize()
        finally:
            self.qkv.close()
        if not keep_original:self.qkv.drop_unpacked()

    def _body(self):
        def attend(a,x,compact):
            return self.qkv.attend(self.fixed,a,x,compact)
        self.fixed.attend=attend
        return super()._body()
