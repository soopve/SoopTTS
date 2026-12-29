"""Batch scheduling with one CUDA stream and random generator per request.
The CPU scheduler advances each lane independently.
Each lane owns its graph and KV cache. All lanes share read-only parameters.
"""
from pathlib import Path
import sys, time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"15_qkv"))
from fast15 import (make15,build_x,torch,checked,TESTS,check,capture,digest,
                    audio,sha,ROOT,write,mem,changed)
from torch.nn.functional import pad


class Lane:
    def __init__(self, runner):
        self.r=runner
        self.stream=runner.owner
        self.gen=torch.Generator(device=runner.device)
        self.flag=torch.empty((1,),dtype=torch.float32,pin_memory=True)
        self.ready=torch.cuda.Event()
        self.ready.record(self.stream)
        self.finished=torch.cuda.Event(enable_timing=True)
        self.finished.record(self.stream)

    def job(self,sample):
        # Advance the generator only from within the owner's stream context.
        tag,voice,text=sample[:3]
        r=self.r
        d=r.decoder12
        m,c=r.model,r.core
        d.original=c._backbone_one_step
        info,z,spk=m.profile(voice)
        prompt=info["text"].rstrip()+" "
        ids=m._tokenize_text(f"<|Ukrainian|><|sot|>{prompt}{text}<|eot|>")
        self.gen.manual_seed(1234 if len(sample)==3 else sample[3])
        words=c.backbone_llm.embed_tokens(ids)
        features=r.encoder(z)
        spk_emb=c.spk_proj_llm(spk)
        x=torch.cat([spk_emb.unsqueeze(1),words,features],dim=1)
        states=pad(z,(0,0,c.history_length,0))
        speaker=c.spk_proj_dit(spk)
        cond=x.new_zeros(1,c.history_patches,x.shape[-1])
        cache=None
        for i in range(400):
            q,cache=d._step(x,cache)
            score=torch.sigmoid(c.stop_head(q[:,-1]).squeeze(-1))
            assert score.shape==(1,) and score.dtype==self.flag.dtype
            self.flag.copy_(score,non_blocking=True)
            self.ready.record()
            yield
            self.ready.synchronize()
            if self.flag.item()>=.5 and i>=6:break
            step=q[:,-1:] if i else q[:,-features.shape[1]:]
            cond=torch.cat([cond,step],dim=1)
            cb=c.dit_head(cond[:,-(c.history_patches+1):])
            for dst,src in zip(r.inputs,(states[:,-c.history_length:],cb,speaker),strict=True):
                assert dst.shape==src.shape and dst.dtype==src.dtype
                dst.copy_(src)
            torch.randn(1,4,64,out=r.noise,generator=self.gen)
            r.graph.replay()
            patch=r.output.clone()
            x=r.embedding.clone()
            states=torch.cat([states,patch],dim=1)
        else:
            raise ValueError("No end of utterance")
        latent=states[:,c.history_length:]
        y,sr=m.redae.decode(latent)
        wave=y[:,info["padded_samples"]:]
        assert sr==24000 and i*3840==wave.numel()
        self.result=(tag,wave,dict(latent=latent,decoder=y),self.gen.get_state())
        self.finished.record()
        d.cache=d.original=None

    def step(self):
        with torch.cuda.stream(self.stream):
            return next(self.current,False) is not False
