"""Load the reference model (T or N) or the compact core and shared assets (P or R)."""
from lab import torch, F, GraphBase, load_baseline
from layout8 import ChannelsLast, convert
from pack8 import TARGET, FILE, KEYS, CONTROL, SIGNATURE, read, sha, PKG
from codec8 import decode
from cpu_vocab import (CpuVocabBase, HostVocabulary, WithTable, ensure, selected, strict_load, Decoder,
                       load_text_tokenizer, load_file)
from baseline import VOICES
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _expand(X,Y,lo,N:tl.constexpr):
    j=tl.program_id(0)*N+tl.arange(0,N)
    code=tl.load(X+j).to(tl.int32)
    mag=((code&32767)+lo)<<13
    sign=(code&32768)<<16
    tl.store(Y+j,(mag|sign).to(tl.float32,bitcast=True))


def expand(code, offset):
    if not (code.shape==(1024,3,1024) and code.is_contiguous() and code.dtype==torch.int16 and code.is_cuda):
        raise ValueError("Expected a contiguous packed filter on CUDA")
    out=torch.empty(code.shape,dtype=torch.float32,device=code.device)
    _expand[(code.numel()//1024,)](code,out,offset,1024)
    return out.transpose(1,2).unsqueeze(2)


class Resident(nn.Module):
    def __init__(self, layer, state, offsets, i):
        super().__init__()
        k1,k2=[f"dit.blocks.{i}.conv.block.{j}.weight" for j in (0,2)]
        self.register_buffer("w1",state[k1].cuda())
        self.register_buffer("w2",state[k2].cuda())
        self.lo1,self.lo2=offsets[k1],offsets[k2]
        self.b1,self.b2=layer.block[0].bias,layer.block[2].bias
        self.act=layer.block[1]
        self.eval()

    def forward(self,x,mask=None):
        if mask is not None or x.shape != (2,12,1024):
            raise ValueError("Unexpected convolution input")
        x=x.transpose(1,2).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        x=F.conv2d(x,expand(self.w1,self.lo1),self.b1,padding=(0,1))
        x=self.act(x)
        x=F.conv2d(x,expand(self.w2,self.lo2),self.b2,padding=(0,1))
        return x.squeeze(2).transpose(1,2)


def check_host():
    if (torch.cuda.get_device_name()!="NVIDIA GeForce RTX 3090" or not torch.backends.cudnn.allow_tf32
            or torch.backends.cuda.matmul.allow_tf32 or str(torch.__version__)!="2.9.1+cu130"):
        raise RuntimeError("Retest on this GPU and precision configuration before using compact weights")


def compact_core(resident):
    check_host()
    info=read(TARGET/"codec.json")
    if (info["codec"]!="tf32-offset-v1" or info["signature"]!=SIGNATURE or info["source_sha256"]!=CONTROL
            or set(info["offsets"])!=KEYS or (TARGET/FILE).stat().st_size!=info["file_bytes"]
            or sha(TARGET/"config.json")!=info["config_sha256"]):
        raise ValueError("Invalid compact core")
    state=load_file(str(TARGET/FILE),device="cpu")
    weights=dict(state)
    for k in KEYS:
        weights[k]=decode(state[k],info["offsets"][k])
    cfg=WithTable.config_class.from_pretrained(str(TARGET),local_files_only=True)
    m,errors=WithTable.from_pretrained(None,config=cfg,state_dict=weights,local_files_only=True,
                                       output_loading_info=True)
    if any(errors.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError(errors)
    m.load_state_dict(weights,strict=True,assign=True)
    for k,v in m.state_dict().items():
        if v.dtype!=(torch.bfloat16 if selected(k) else torch.float32):
            raise ValueError(k)
    embedding=m.backbone_llm.embed_tokens
    m.backbone_llm.embed_tokens=None
    for i,b in enumerate(m.dit.blocks):
        b.conv=Resident(b.conv,state,info["offsets"],i) if resident else ChannelsLast(b.conv)
    m.eval().cuda()
    m.backbone_llm.embed_tokens=HostVocabulary(embedding)
    return m.eval()


class Compact(CpuVocabBase):
    def __init__(self,voices=VOICES,*,resident=False):
        if isinstance(voices,str):
            voices=(voices,)
        voices=tuple(voices)
        if torch.cuda.mem_get_info()[0]<7*2**30:
            raise RuntimeError("Insufficient free GPU memory")
        if read(PKG/"model.json")["signature"]!=SIGNATURE:
            raise ValueError("Different shared model")
        self.device=torch.device("cuda")
        self.default_steps=10
        self.prepared={}
        self.online_time=False
        ensure(voices,steps=10)
        self.redae=strict_load(Decoder,PKG/"redae")
        self.tts_core=compact_core(resident)
        self.tts_core.bind(10)
        self.text_tokenizer=load_text_tokenizer(str(PKG/"text_tokenizer"))
        for voice in voices:
            self.profile(voice)


def build_model(mode,voices=VOICES):
    if mode=="T":
        return load_baseline(voices)
    if mode=="N":
        return convert(load_baseline(voices))
    if mode in ("P","R"):
        return Compact(voices,resident=mode=="R")
    raise ValueError(mode)


def load_candidate(mode="P",voices=VOICES):
    return GraphBase(build_model(mode,voices), "T")
