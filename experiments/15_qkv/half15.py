"""A cuBLASLt strided batch over the two exact 512-wide halves, then bias and RoPE."""
from common15 import *
import ctypes as ct
from lt12 import Plan, Result, i32, ptr, ref, size, lt, ok, info, workspace
from lt13 import configure
from attention12 import QKV
from gpu13 import compile_code
from probe14 import rotate
from probe11 import nodes
from statistics import median

# CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT and CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET.
BATCH_COUNT=5
BATCH_STRIDE=6


def layout_attr(p,key,val):
    ok(lt.cublasLtMatrixLayoutSetAttribute(p,key,ref(val),size(ct.sizeof(val))))


class Batch512(Plan):
    def __init__(self,work,layout):
        if layout not in ("direct","packed","both"):
            raise ValueError(layout)
        if torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled("cuda"):
            raise ValueError("Expected pure FP32 compute")
        self.work,self.layout=work,layout
        self.handle,self.desc,self.a,self.b,self.c,self.pref=(ptr() for _ in range(6))
        ok(lt.cublasLtCreate(ref(self.handle)))
        ok(lt.cublasLtMatmulDescCreate(ref(self.desc),68,0))
        self.attr(3,i32(1))    # TRANSA=T
        self.attr(7,i32(1))    # EPILOGUE_DEFAULT, no bias
        pw=layout!="direct"
        px=layout=="both"
        for p,r,c,ld,step in ((self.a,512,3072,512 if pw else 1024,3072*512 if pw else 512),
                               (self.b,512,24,512 if px else 1024,24*512 if px else 512),
                               (self.c,3072,24,3072,24*3072)):
            ok(lt.cublasLtMatrixLayoutCreate(ref(p),0,ct.c_uint64(r),ct.c_uint64(c),ct.c_int64(ld)))
            layout_attr(p,BATCH_COUNT,i32(2))
            layout_attr(p,BATCH_STRIDE,ct.c_int64(step))
        ok(lt.cublasLtMatmulPreferenceCreate(ref(self.pref)))
        self.alpha=ct.c_float(1.)
        self.beta=ct.c_float(0.)

    def valid(self,algo):
        report=Result()
        status=lt.cublasLtMatmulAlgoCheck(self.handle,self.desc,self.a,self.b,self.c,self.c,ref(algo),ref(report))
        return not status and not report.status and report.workspace<=self.work.nbytes

    def run(self,x,w,algo):
        # Both input matrices may have interleaved rows. Each batch reads
        # disjoint columns. The two output matrices are completely disjoint.
        if self.layout=="both":x=x.view(24,2,512).transpose(0,1).contiguous()
        s=x.new_empty((2,24,3072))
        ok(lt.cublasLtMatmul(self.handle,self.desc,ref(self.alpha),ptr(w.data_ptr()),self.a,
            ptr(x.data_ptr()),self.b,ref(self.beta),ptr(s.data_ptr()),self.c,ptr(s.data_ptr()),self.c,
            ref(algo),ptr(self.work.data_ptr()),size(self.work.nbytes),ptr(torch.cuda.current_stream().cuda_stream)))
        return s


class Half15:
    """Keep this object alive until the CUDA graph is destroyed. Close the plan after capture."""
    def __init__(self,core,layout="direct",split=1,epilogue="joint",threads=128,group=None):
        self.plan=None
        self.epilogue,self.threads=epilogue,threads
        self.p=compile_code((HERE15/"half15.cu").read_text())
        own=group is None
        if own:group=QKV(core)
        try:
            self.work=workspace()
            self.plan=Batch512(self.work,layout)
            self.algo=configure(group.algo,[(2,split),(3,0)])
            if self.algo is None or not self.plan.valid(self.algo):
                raise ValueError(f"Unsupported GEMM: {layout} {split}")
            self.fused={}
            for a,(w,b) in group.fused.items():
                if layout!="direct":w=w.view(3072,2,512).transpose(0,1).contiguous()
                self.fused[a]=(w,b)
            if own:
                fixed=Fused(core)
                x=torch.arange(24576,device=self.work.device,dtype=torch.float32).sin().reshape(2,12,1024)
                for a in self.fused:
                    if any(compare(self,fixed,a,x,group)):
                        raise ValueError("The split QKV projection failed bitwise verification.")
        except Exception:
            self.close()
            raise
        finally:
            if own:group.close()

    def run(self,fixed,attn,x,trace=None):
        if (x.shape!=(2,12,1024) or not x.is_contiguous() or x.device!=self.work.device
                or x.dtype!=torch.float32 or torch.is_autocast_enabled("cuda")
                or self.epilogue not in ("joint","separate") or self.threads not in (64,128,256)
                or any(v.numel()!=768 or v.device!=x.device or v.dtype!=x.dtype
                       or not v.is_contiguous() or v.data_ptr()%8 for v in (fixed.cos,fixed.sin))):
            raise ValueError("Unexpected split QKV projection layout")
        w,b=self.fused[attn]
        s=self.plan.run(x,w,self.algo)
        q=x.new_empty((2,16,12,64))
        k=torch.empty_like(q)
        v=torch.empty_like(x)
        t=self.threads
        self.p.launch(self.epilogue,(12288//t,1 if self.epilogue=="joint" else 3,1),
                      t,s,b,fixed.cos,fixed.sin,q,k,v)
        if trace is not None:
            linear=x.new_empty((2,12,3072))
            self.p.launch("audit_sum",(144,1,1),256,s,b,linear)
            trace.append(linear)
        return q,k,v.view(2,12,16,64).transpose(1,2)

    def drop_unpacked(self):
        for a in self.fused:a.to_q=a.to_k=a.to_v=None

    def close(self):
        if self.plan is not None:
            self.plan.close()
            self.plan=None


def diffs(values,refs):
    assert all(x.stride()==y.stride() for x,y in zip(values,refs,strict=True))
    return [changed(x,y) for x,y in zip(values,refs,strict=True)]


def compare(obj,fixed,a,x,group):
    expected=group.project(a,x)
    trace=[]
    ans=obj.run(fixed,a,x,trace)
    return [changed(trace[0],expected),*diffs(ans,rotate(fixed,expected))]
