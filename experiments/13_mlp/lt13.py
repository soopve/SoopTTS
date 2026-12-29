"""Force exact-shape cuBLASLt split-K alternatives on each of the 11 MLP layers."""
import ctypes as ct
from itertools import product

from common13 import *
from lt12 import Algo, Plan, info, lt, workspace


def configure(seed, updates):
    """Only change a private copy of the heuristic. Validate with Plan.compatible before use."""
    algo = Algo.from_buffer_copy(seed)
    for attr, value in updates:
        v = ct.c_int32(value)
        status = lt.cublasLtMatmulAlgoConfigSetAttribute(
            ct.byref(algo), attr, ct.byref(v), ct.c_size_t(ct.sizeof(v)))
        if status:
            return None
    return algo
