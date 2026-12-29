"""Build Live with convolution weight reuse and compact MLP tiles in a single thread."""
from fast28 import load28
import fast24
from compact28 import compile_code,src28,Proxy,C1,C2,shrink,torch,patch

@torch.inference_mode()
def load_combined28():
    original=fast24.feed
    seen=set()
    saved=[]
    def compact(layer,*args,**kwargs):
        if id(layer) not in seen:
            assert not torch.cuda.is_current_stream_capturing()
            seen.add(id(layer))
            p=compile_code(src28("split"))
            assert layer.p.map==Proxy(p,layer.p.base,C1,C2).map
            layer.p=Proxy(p,layer.p.base,C1,C2)
            for key in ("w1","w2"):
                old=getattr(layer,key)
                new=shrink(old)
                saved.append(old.nbytes-new.nbytes)
                setattr(layer,key,new)
        return original(layer,*args,**kwargs)
    with patch.object(fast24,"feed",compact):r=load28()
    assert len(seen)==11 and sum(saved)==8628224
    r.saved28=sum(saved)
    return r
