"""Optimize the DiT output projection while preserving MLP prefetching and Qwen."""
from core20 import (Runner19,load19,Layer,key,program,props,torch,changed,build_x,
                    build,prepare_prompts,VOICES)

# Input layout, tile width, columns/lane, warps, K per stage, stages, rows.
CFG=("direct",32,4,4,16,3,24)


class Runner20(Runner19):
    def _body(self):
        if not hasattr(self,"attrs20"):
            p=program([CFG])
            layers=[Layer(layer,p,CFG) for layer in self.fast14.layers]
            # Startup check, before graph capture, without advancing the RNG.
            x=torch.arange(24576,dtype=torch.float32,device="cuda").sin().view(2,12,1024)
            gate=x[:,:1,:]
            for before,after in zip(self.fast14.layers,layers,strict=True):
                left,right=[],[]
                before.run(x,gate,x,left)
                after.run(x,gate,x,right)
                if changed(left[0],right[0]) or changed(left[1],right[1]):
                    raise RuntimeError("The prefetched DiT output projection failed bitwise verification.")
            self.fast14.layers=layers
            self.attrs20=props(p,key(CFG))
        return super()._body()


@torch.inference_mode()
def load20(mode):
    if mode=="P":return load19("P")
    if mode!="A" or not __debug__:raise ValueError("Expected A and enabled assertions")
    r=Runner20(build_x(),"C")
    if not hasattr(r,"prefetch19") or not hasattr(r,"attrs20"):
        raise RuntimeError("MLP prefetching or attention output projection failed to initialize")
    r.decoder12=build(r,"X")
    r._encode=prepare_prompts(r,VOICES)
    return r
