"""Build local sm_86 CUDA C++ kernels with the installed libnvrtc. No toolchain install."""
from common13 import *
import ctypes as ct
from functools import lru_cache

P=ct.c_void_p
I=ct.c_int
S=ct.c_size_t
F32=ct.c_float
B=ct.byref
cp=ct.c_char_p
drv=ct.CDLL("libcuda.so.1")
nv=ct.CDLL(str(next(Path(sys.prefix).glob("lib/python*/site-packages/nvidia/cu13/lib/libnvrtc.so.13"))))


def _check(err):
    if err:raise RuntimeError(f"CUDA status {err}")


class Program:
    def __init__(self,src):
        if torch.cuda.get_device_capability()!=(8,6):raise RuntimeError("Retest on this architecture")
        torch.cuda.current_stream()
        prog=P()
        _check(nv.nvrtcCreateProgram(B(prog),src.encode(),b"mlp13.cu",0,None,None))
        opts=[b"--gpu-architecture=sm_86",b"--std=c++17",b"--fmad=true",b"--ftz=false"]
        try:
            status=nv.nvrtcCompileProgram(prog,len(opts),(cp*len(opts))(*opts))
            if status:
                n=S()
                nv.nvrtcGetProgramLogSize(prog,B(n))
                buf=ct.create_string_buffer(n.value)
                nv.nvrtcGetProgramLog(prog,buf)
                raise RuntimeError(buf.value.decode()[:3000])
            n=S()
            _check(nv.nvrtcGetCUBINSize(prog,B(n)))
            code=ct.create_string_buffer(n.value)
            _check(nv.nvrtcGetCUBIN(prog,code))
        finally:nv.nvrtcDestroyProgram(B(prog))
        self.handle=P()
        self.funcs={}
        _check(drv.cuModuleLoadData(B(self.handle),code))

    def get(self,key):
        if key not in self.funcs:
            f=P()
            _check(drv.cuModuleGetFunction(B(f),self.handle,key.encode()))
            self.funcs[key]=f
        return self.funcs[key]

    def launch(self,key,grid,block,*args):
        f=self.get(key)
        a=[P(v.data_ptr()) if torch.is_tensor(v) else (F32(v) if isinstance(v,float) else I(v)) for v in args]
        argv=(P*len(a))(*(ct.addressof(z) for z in a))
        stream=P(torch.cuda.current_stream().cuda_stream)
        _check(drv.cuLaunchKernel(f,*grid,block,1,1,0,stream,argv,None))


@lru_cache(maxsize=None)
def compile_code(source):
    return Program(source)
