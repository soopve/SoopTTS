"""Change the physical layout of the 22 DiT convolutions only."""
from lab import torch, F, load_baseline, GraphBase
from torch import nn


class ChannelsLast(nn.Module):
    def __init__(self, old):
        super().__init__()
        a, m, b = old.block
        if not isinstance(m, nn.Mish):
            raise ValueError("Expected Mish")
        for p in (a,b):
            if not (isinstance(p, nn.Conv1d) and p.weight.shape == (1024,1024,3)
                    and p.weight.dtype == torch.float32 and p.stride == p.dilation == p.padding == (1,)
                    and p.groups == 1 and p.bias is not None and p.padding_mode == "zeros"):
                raise ValueError("Unsupported DiT convolution")
        self.w1 = nn.Parameter(a.weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last), False)
        self.w2 = nn.Parameter(b.weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last), False)
        self.b1, self.b2 = a.bias, b.bias
        self.act = m
        self.eval()

    def forward(self, x, mask=None):
        if mask is not None or x.shape != (2, 12, 1024):
            raise ValueError("Expected 2 CFG branches and 12 frames without mask")
        x = x.transpose(1,2).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        x = F.conv2d(x, self.w1, self.b1, padding=(0,1))
        x = self.act(x)
        x = F.conv2d(x, self.w2, self.b2, padding=(0,1))
        return x.squeeze(2).transpose(1,2)


@torch.inference_mode()
def convert(model, cls=ChannelsLast):
    d = model.tts_core.dit
    if len(d.blocks) != 11 or d.training:
        raise ValueError("Expected 11 frozen DiT blocks")
    for b in d.blocks:
        b.conv = cls(b.conv)
    return model
