"""CUDA Graph tests of the single-stream inference components."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07_cuda_graphs"))
from fast import torch, load_baseline, GraphBase, grid
from pointwise import Fused
from bench7 import count_nodes, sync_time, probe
from compare import checked, write, sha, digest, mem, REF, ORIG, ROOT, capture, check, audio, TESTS
import torch.nn.functional as F
from statistics import median


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        y = fn()
    g.replay()
    return g, y


def measure(g, n=10, repeats=5):
    g.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        for _ in range(n):
            g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / n)
    return times


def changed(a, b):
    if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != a.dtype:
        raise ValueError((a.shape, b.shape, a.dtype, b.dtype))
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())
