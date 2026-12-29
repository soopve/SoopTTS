"""Narrow cuBLASLt binding for the installed CUDA 13 runtime. No global precision switches."""
from common12 import *
import ctypes as C

ptr=C.c_void_p
i32=C.c_int32
size=C.c_size_t
ref=C.byref
Algo=C.c_uint64*8
class Result(C.Structure):
    _fields_=[("algo",Algo),("workspace",size),("status",i32),("waves",C.c_float),("reserved",i32*4)]

path=next(Path(sys.prefix).glob("lib/python*/site-packages/nvidia/cu13/lib/libcublasLt.so.13"))
lt=C.CDLL(str(path))
assert C.sizeof(Result)==96 and C.sizeof(ptr)==8


def ok(code):
    if code:raise RuntimeError(f"cuBLASLt status {code}")


def info(algo):
    row={}
    for key,n in (("id",0),("tile",1),("split",2),("reduction",3),("stage",6)):
        value=i32()
        written=size()
        ok(lt.cublasLtMatmulAlgoConfigGetAttribute(ref(algo),n,ref(value),size(4),ref(written)))
        row[key]=value.value
    return row


class Plan:
    """Row-major [24, k] @ [m, k]^T plus bias, using a column-major transposed view."""
    def __init__(self,k,m,workspace):
        if torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled("cuda"):
            raise ValueError("Expected FP32 linear layers")
        self.k,self.m=k,m
        self.work=workspace
        self.handle,self.desc,self.a,self.b,self.c,self.pref=(ptr() for _ in range(6))
        ok(lt.cublasLtCreate(ref(self.handle)))
        ok(lt.cublasLtMatmulDescCreate(ref(self.desc),68,0))  # standard FP32 compute, FP32 scale
        self.attr(3,i32(1)) # TRANSA = T
        self.attr(7,i32(4)) # epilogue bias
        for p,rows,cols in ((self.a,k,m),(self.b,k,24),(self.c,m,24)):
            ok(lt.cublasLtMatrixLayoutCreate(ref(p),0,C.c_uint64(rows),C.c_uint64(cols),C.c_int64(rows)))
        ok(lt.cublasLtMatmulPreferenceCreate(ref(self.pref)))
        n=size(workspace.nbytes)
        ok(lt.cublasLtMatmulPreferenceSetAttribute(self.pref,1,ref(n),size(C.sizeof(n))))
        self.alpha=C.c_float(1.)
        self.beta=C.c_float(0.)
        self.stream=torch.cuda.current_stream()

    def attr(self,key,val):
        ok(lt.cublasLtMatmulDescSetAttribute(self.desc,key,ref(val),size(C.sizeof(val))))

    def algorithms(self,bias,limit=40):
        self.attr(8,ptr(bias.data_ptr()))
        choices=(Result*limit)()
        n=i32()
        ok(lt.cublasLtMatmulAlgoGetHeuristic(self.handle,self.desc,self.a,self.b,self.c,self.c,
                                           self.pref,i32(limit),choices,ref(n)))
        return [Algo.from_buffer_copy(r.algo) for r in choices[:n.value] if r.status==0]

    def compatible(self,algo,bias):
        self.attr(8,ptr(bias.data_ptr()))
        report=Result()
        status=lt.cublasLtMatmulAlgoCheck(self.handle,self.desc,self.a,self.b,self.c,self.c,ref(algo),ref(report))
        return not status and not report.status and report.workspace<=self.work.nbytes

    def run(self,x,w,b,algo):
        if (x.shape!=(2,12,self.k) or w.shape!=(self.m,self.k) or b.shape!=(self.m,)
                or any(not v.is_contiguous() or v.dtype!=torch.float32 or v.device!=self.work.device
                       or v.data_ptr()%16 for v in (x,w,b))):
            raise ValueError("Unsupported cuBLASLt input")
        y=torch.empty((2,12,self.m),device=x.device,dtype=torch.float32)
        self.attr(8,ptr(b.data_ptr()))
        ok(lt.cublasLtMatmul(self.handle,self.desc,ref(self.alpha),ptr(w.data_ptr()),self.a,ptr(x.data_ptr()),self.b,
                 ref(self.beta),ptr(y.data_ptr()),self.c,ptr(y.data_ptr()),self.c,ref(algo),
                 ptr(self.work.data_ptr()),size(self.work.nbytes),ptr(torch.cuda.current_stream().cuda_stream)))
        return y

    def close(self):
        if not self.handle.value:return
        for a in (self.a,self.b,self.c):
            ok(lt.cublasLtMatrixLayoutDestroy(a))
        ok(lt.cublasLtMatmulPreferenceDestroy(self.pref))
        ok(lt.cublasLtMatmulDescDestroy(self.desc))
        ok(lt.cublasLtDestroy(self.handle))
        self.handle=ptr()


def qkv_params(attn):
    layers=(attn.to_q,attn.to_k,attn.to_v)
    return [torch.cat([getattr(p,key) for p in layers],0).contiguous() for key in ("weight","bias")]


def workspace():
    return torch.empty(4*1024*1024,dtype=torch.uint8,device="cuda")
