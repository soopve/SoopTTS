"""Screen complete convolution blocks and compare the effect of rounding filter values."""
from lab import *
from layout8 import ChannelsLast, convert


def rounded(w, mode):
    b = w.contiguous().view(torch.int32)
    delta = {"trunc": 0, "away": 4096, "even": 4095+((b>>13)&1)}[mode]
    return ((b+delta)&-8192).view(torch.float32)
