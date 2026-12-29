"""Per-filter signed offset codes for the effective TF32 inputs on the tested RTX 3090."""
import torch


def to_tf32(w):
    # Nearest with ties away from zero. Compare to cuDNN on the target host before use.
    if w.dtype != torch.float32 or not torch.isfinite(w).all():
        raise ValueError("Finite FP32 required")
    raw = w.contiguous().view(torch.int32)
    return ((raw + 4096) & -8192).view(torch.float32)


def encode(x):
    if x.shape != (1024,1024,3):
        raise ValueError("Expected a DiT kernel")
    y = to_tf32(x)
    b = y.view(torch.int32)
    mag = (b >> 13) & 0x3ffff
    lo, hi = int(mag.min()), int(mag.max())
    if hi - lo > 32767 or hi >= 255*1024 or lo < 1024:
        raise ValueError((lo,hi))
    # Store the filter in [out, tap, in] order, ready for channels-last conv.
    v = ((mag - lo) | ((b >> 16) & 0x8000)).to(torch.int16)
    v = v.transpose(1,2).contiguous()
    if not torch.equal(decode(v,lo).view(torch.int32),b):
        raise ValueError("FP32 bit mismatch after decoding effective weights")
    return v,lo


def decode(v,lo):
    if v.dtype != torch.int16 or v.shape != (1024,3,1024):
        raise ValueError("Invalid packed filter")
    i = v.int()
    bits = (((i & 32767) + lo) << 13) | ((i & 32768) << 16)
    return bits.view(torch.float32).transpose(1,2).contiguous()
