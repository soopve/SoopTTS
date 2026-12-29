"""Run one benchmark block per fresh process. No instrumentation in the main timers."""
import ctypes as ct
import time
import sys
import gc
from collections import Counter
from pathlib import Path
from fast import GraphBase, grid, HERE7, load_baseline, torch
from compare import (TESTS, ROOT, REF, ORIG, checked, write, digest, sha, audio, capture, check, mem)


def count_nodes(g):
    # Count both kernel and non-kernel nodes on the actual captured CUDA graph.
    so = next(Path(sys.prefix).glob("lib/python*/site-packages/nvidia/**/libcudart.so.13"))
    rt = ct.CDLL(str(so))
    ptr = ct.c_void_p(g.raw_cuda_graph())
    count = ct.c_size_t()
    def ok(code):
        if code:
            raise RuntimeError(f"CUDA returned {code}")
    ok(rt.cudaGraphGetNodes(ptr, None, ct.byref(count)))
    nodes = (ct.c_void_p * count.value)()
    ok(rt.cudaGraphGetNodes(ptr, nodes, ct.byref(count)))
    kinds = Counter()
    for node in nodes:
        kind = ct.c_int()
        ok(rt.cudaGraphNodeGetType(ct.c_void_p(node), ct.byref(kind)))
        kinds[kind.value] += 1
    return dict(total=count.value, kernels=kinds[0], types=dict(kinds))


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def probe(m, runner):
    c = m.tts_core
    inputs = [tuple(torch.randn(shape, device="cuda") for shape in
                    ((1, 8, 64), (1, 3, 1024), (1, 512))) for _ in range(2)]
    ts = grid(m.device)
    def once(i, use_graph):
        args = (*inputs[i % 2], ts, 2.)
        if use_graph:
            z = runner._flow(*args)
            return z, runner._encode(z)
        z = c._flow_one_step(*args)
        return z, c.patch_encoder(z)
    def measured(n, use_graph):
        torch.manual_seed(687)
        t = sync_time()
        for i in range(n):
            once(i, use_graph)
        return (sync_time() - t) * 1000 / n
    graph = runner is not m
    torch.manual_seed(121)
    ref = [tuple(digest(x) for x in once(i, False)) for i in range(4)]
    if graph:
        torch.manual_seed(121)
        for i in range(4):
            assert tuple(digest(x) for x in once(i, True)) == ref[i], ("flow+encoder", i)
    assert len(set(ref)) == len(ref)
    measured(3, graph)
    return [measured(12, graph) for _ in range(3)]
