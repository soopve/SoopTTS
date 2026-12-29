"""Replace the two convolutions per DiT block with prefetched kernels."""
from core21 import (torch,build_x,build,Runner20,load20,prepare_prompts,VOICES,
                    BASE,Conv21,mat,compare)
from compact21 import unpack

# 16 frames, 64 output channels, 64 input channels, four warps, four pipeline stages.
CFG=("half",16,64,64,4,4,10)


def install(model):
    blocks=model.tts_core.dit.blocks
    if len(blocks)!=11:raise ValueError("Expected 11 blocks")
    test=torch.arange(24576,device="cuda",dtype=torch.float32).cos().view(2,12,1024)
    exceptions=[]
    for i,b in enumerate(blocks):
        src=b.conv
        alt=Conv21(src,CFG,None)
        for j in ("1","2"):
            w=getattr(alt,"w"+j)
            extra=getattr(alt,"offset"+j)
            if extra!=0:exceptions.append((i,j))
            if w.dtype!=torch.int32 or w.shape!=(2,768,1024) or not w.is_contiguous():
                raise ValueError("Unexpected layout")
            # Bitwise GPU validation using the same conversion as the streaming dot.
            actual=unpack(w,extra)
            ref=getattr(src,"w"+j)
            if not torch.equal(actual.view(torch.int32),ref.view(torch.int32)):
                raise RuntimeError("Unpacked convolution weights differ from the reference.")
        compare(alt(test),src(test))
        b.conv=alt
    if exceptions!=[(6,"1"),(7,"1")]:raise RuntimeError("Retest this weight set")
    return model


@torch.inference_mode()
def load21(mode):
    if mode=="A":return load20("A")
    if mode!="B" or not __debug__:raise ValueError("Expected B with assertions enabled")
    r=Runner20(install(build_x()),"C")
    if not (hasattr(r,"attrs20") and hasattr(r,"prefetch19")):raise RuntimeError("Missing MLP prefetching or attention output projection")
    r.decoder12=build(r,"X")
    r._encode=prepare_prompts(r,VOICES)
    return r
