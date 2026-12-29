"""Observe cuDNN launches and rounding intervals on the fixed P convolution shape."""
from common11 import *
import ctypes as ct
from itertools import groupby


def nodes(fn):
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g,stream=side):
        out=fn()
    g.instantiate()
    g.replay()
    torch.cuda.synchronize()
    drv=ct.CDLL("libcuda.so.1")
    ptr=ct.c_void_p(g.raw_cuda_graph())
    def ok(code):
        if code:raise RuntimeError(code)
    count=ct.c_size_t()
    ok(drv.cuGraphGetNodes(ptr,None,ct.byref(count)))
    lst=(ct.c_void_p*count.value)()
    ok(drv.cuGraphGetNodes(ptr,lst,ct.byref(count)))
    data=[]
    for n in lst:
        obj=ct.c_void_p(n)
        kind=ct.c_int()
        ok(drv.cuGraphNodeGetType(obj,ct.byref(kind)))
        row=dict(kind=kind.value)
        if not kind.value:
            buf=(ct.c_uint64*128)()
            ok(drv.cuGraphKernelNodeGetParams(obj,ct.byref(buf)))
            name=ct.c_char_p()
            if buf[0] and hasattr(drv,"cuFuncGetName") and not drv.cuFuncGetName(ct.byref(name),ct.c_void_p(buf[0])):
                row["name"]=name.value.decode()
            u=ct.cast(ct.byref(buf,8),ct.POINTER(ct.c_uint))
            row.update(grid=u[:3],block=u[3:6],smem=u[6])
        data.append(row)
    return data


def mask_probes():
    x=torch.ones(2,12,1024,device='cuda')
    w=torch.zeros(1024,3072,device='cuda')
    z=torch.zeros(1024,device='cuda')
    ids=torch.arange(1024,device='cuda')
    scans=[]
    for a,b in [(1024,1024+j) for j in (1,4,8,16,24,32,48,64,128,256,512,768)]+[(0,j) for j in (1,8,16,32,64,128,256,512,1024,2048,3071)]+[(240,248),(256,264),(1024,2048),(2048,2056)]:
        answers=[]
        for group in range(3):
            w.zero_()
            w[ids,ids+group*1024]=1.
            w[:,a]=2.**40
            w[:,b]=-2.**40
            raw=conv(x,w.view(1024,1,3,1024).permute(0,3,1,2),z)
            answers.append(raw[0,5].clone())
        y=torch.cat(answers)
        assert ((y==1)|(y==0)).all()
        marks=(y==0).tolist()
        ranges=[]
        start=0
        for bit,items in groupby(marks):
            end=start+len(list(items))
            if bit:ranges.append([start,end])
            start=end
        scans.append(dict(a=a,b=b,count=sum(marks),missing=ranges))
        print(a,b,sum(marks),len(ranges),ranges[:6])
    return scans
