"""MLP prefetching on the RTX 3090."""
from core19 import HERE,torch,load16,build_x,build,prepare_prompts,VOICES,Proxy,source,compile_code,props,name
from fast15 import Runner15

# Selected by the projection screen then by rank01 on the complete MLP.
C1=(5,4,2,3)
C2=(5,4,4,3)
PAIRS=((1024,C1),(3072,C2))


class Runner19(Runner15):
    def _body(self):
        if not hasattr(self,"prefetch19"):
            # At this point the MLP weights have been packed, but its graph has
            # not yet been recorded. Keep both modules alive for graph replay.
            p=compile_code(source(PAIRS))
            self.prefetch19=Proxy(p,self.fast13.p,C1,C2)
            self.attrs19={k:props(p,name(k,c)) for k,c in PAIRS}
            for layer in self.fast13.layers:
                layer.p=self.prefetch19
        return super()._body()


@torch.inference_mode()
def load19(mode):
    if mode=="H":return load16("H")
    if mode!="P" or not __debug__:raise ValueError("Expected P and enabled assertions")
    r=Runner19(build_x(),"C")
    if not hasattr(r,"prefetch19"):raise RuntimeError("MLP graph capture missing")
    r.decoder12=build(r,"X")
    r._encode=prepare_prompts(r,VOICES)
    return r
