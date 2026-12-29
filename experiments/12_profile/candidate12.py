"""Y is the attention-only trial. Z includes segmented Qwen single-token decoding."""
from attention12 import *
from decode12 import Decoder12


class Combined(PackedRunner):
    @torch.inference_mode()
    def __init__(self,m,**kw):
        super().__init__(m,**kw)
        self.decoder12=Decoder12(self.core,input_dtype=self.embedding.dtype)

    @torch.inference_mode()
    def speak(self,*args,**kwargs):
        d=self.decoder12
        start=self.calls
        before=d.calls,d.prefills,d.fallbacks
        with d.installed():
            y,sr=super().speak(*args,**kwargs)
        if (d.calls-before[0],d.prefills-before[1],d.fallbacks-before[2])!=(self.calls-start,1,0):
            raise RuntimeError("Unexpected Qwen decode count or fallback")
        return y,sr


def make12(m,mode,*,inspect_nodes=False,shared=False):
    if mode=="X":return GraphBase(m,"T",inspect_nodes=inspect_nodes)
    cls={"Y":PackedRunner,"Z":Combined}[mode]
    return cls(m,inspect_nodes=inspect_nodes,keep_original=shared)


@torch.inference_mode()
def load12(mode="Z",voices=VOICES):
    return make12(prepare11(build_model("P",voices),"X"),mode)
