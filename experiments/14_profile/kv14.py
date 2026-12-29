"""Experimental private per-utterance SDPA cache, with unmodified prefill and valid lengths."""
from common14 import *
from decode12 import DynamicCache,sdpa_attention_forward


class Prefix:
    def __init__(self,cache):
        self.length=cache.get_seq_length()
        self.kv=None
        self.ensure(self.length+1)
        for i,layer in enumerate(cache.layers):
            for j,t in enumerate((layer.keys,layer.values)):
                if t.shape!=(1,8,self.length,128) or t.dtype not in (torch.float32,torch.bfloat16):
                    raise ValueError("KV layout changed")
                self.kv[i,j,:,:,:self.length,:].copy_(t)

    def ensure(self,n):
        if self.kv is None or self.kv.size(-2)<n:
            cap=(n+127)//128*128
            buf=torch.empty((28,2,1,8,cap,128),device="cuda",dtype=torch.bfloat16)
            if self.kv is not None:
                buf[...,:self.length,:].copy_(self.kv[...,:self.length,:])
            self.kv=buf
            self.views=[layer.unbind(0) for layer in buf.unbind(0)]

    def get_seq_length(self):
        return self.length


class KV14(Decoder12):
    def _step(self,input_embeds,cache=None):
        if cache is None:
            value,source=self.original(input_embeds,cache=None)
            if not isinstance(source,DynamicCache) or len(source.layers)!=28:
                raise ValueError("Expected native 28-layer cache")
            self.cache=Prefix(source)
            self.prefills+=1
            return value,self.cache
        if (cache is not self.cache or not isinstance(cache,Prefix) or self.net.training
                or input_embeds.shape!=self.input.shape or input_embeds.dtype!=self.input.dtype
                or input_embeds.device!=self.input.device or torch.cuda.current_stream()!=self.owner
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")):
            raise ValueError("Incompatible cache or stream")
        length=cache.length
        cache.ensure(length+1)
        self.position.fill_(length)
        self.input.copy_(input_embeds)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            for i,block in enumerate(self.layers):
                self.graphs[i].replay()
                q,k,v=self.projected[i]
                keys,vals=cache.views[i]
                keys.narrow(2,length,1).copy_(k)
                vals.narrow(2,length,1).copy_(v)
                a=block.self_attn
                out,_=sdpa_attention_forward(a,q,keys.narrow(2,0,length+1),vals.narrow(2,0,length+1),
                                             None,dropout=0.,scaling=a.scaling,sliding_window=a.sliding_window)
                if out.dtype!=self.buffers[i].dtype or out.shape!=self.buffers[i].shape:
                    raise ValueError("SDPA layout changed")
                self.buffers[i].copy_(out)
            self.graphs[-1].replay()
        cache.length+=1
        self.calls+=1
        return self.output.clone(),cache
