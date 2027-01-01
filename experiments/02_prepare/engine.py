"""Local inference from the reduced checkpoint and prepared features only."""
from common import *
from prepare import ensure,metadata
import torch
from torch import nn
from safetensors.torch import load_file
from fireredtts3.llm.fireredtts3_base import FireRedTTS3Base,FireRedTTS3BaseCore
from fireredtts3.redae.redae import RedAE
from fireredtts3.utils.text_tokenizer import load_text_tokenizer
from fireredtts3.utils.utils import fix_seed

def strict_load(cls,path):
    m,info=cls.from_pretrained(str(path),local_files_only=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(info)
    return m.eval().cuda()

class Decoder(RedAE):
    def __init__(self,config):
        super().__init__(config)
        self.encoder=None
        self.decoder.qwen3.embed_tokens=None

class WithTable(FireRedTTS3BaseCore):
    """Index by integer diffusion step. No float matching or hidden mutable step counter."""
    def __init__(self,config):
        super().__init__(config)
        self.dit.t_embedder=None
        for block in (*self.dit.blocks,self.dit.final_layer):
            block.adaLN_modulation=nn.Identity()
        self.schedule=()

    def bind(self,steps):
        if steps==len(self.schedule):return
        ensure(steps=steps)
        path=table_path(steps)
        table=load_file(str(path),device='cpu')
        if len(table)!=12: raise ValueError("Bad table size")
        rows=[]
        for i in range(12):
            m=table[str(i)]
            if m.shape!=(steps,2,1,2048 if i==11 else 9216) or m.dtype!=torch.float32:
                raise ValueError("Unexpected DiT table dimensions")
            rows.append(m.cuda().unbind(0))
        self.schedule=tuple(zip(*rows))
        self.table_bytes=sum(m.nbytes for m in table.values())

    def _predict(self,x,values):
        d=self.dit
        x=d.in_proj(x)
        rope=d.rotary_embed.forward_from_seq_len(x.shape[1])
        for i,b in enumerate(d.blocks):
            x=b(x,values[i],mask=None,rope=rope)
        return d.final_layer(x,values[-1])

    def _flow_one_step(self,hist_latents,backbone_cond,spk_cond,t_span,inference_cfg):
        # Same noise, arithmetic and 2-row CFG as the reference. Only time modulation is replaced.
        if inference_cfg<=0 or len(t_span)!=len(self.schedule)+1:
            raise ValueError('This time table requires CFG > 0 and a matching grid')
        noise=torch.randn(1,self.patch_size,self.redae_dim,device=hist_latents.device)
        xt=torch.cat([hist_latents,noise],dim=1)
        cond=torch.cat([backbone_cond.repeat_interleave(self.patch_size,dim=1),
                        spk_cond.unsqueeze(1).repeat(1,self.history_length+self.patch_size,1)],dim=-1)
        for index,t in enumerate(t_span[:-1]):
            dt=t_span[index+1]-t
            pair=torch.cat([torch.cat([xt,cond],dim=2),torch.cat([xt,cond*0],dim=2)],dim=0)
            pos,neg=self._predict(pair,self.schedule[index]).chunk(2,dim=0)
            vt=(1.0+inference_cfg)*pos-inference_cfg*neg
            xt[:,-self.patch_size:]=xt[:,-self.patch_size:]+dt.view(-1,1,1)*vt[:,-self.patch_size:]
        return xt[:,-self.patch_size:]

class PreparedBase:
    """Keep only the decoder and the generation network on CUDA. Single sequential caller."""
    _tokenize_text=FireRedTTS3Base._tokenize_text
    def __init__(self,voices=(),steps=10,*,online_time=False):
        if isinstance(voices,str):voices=(voices,)
        voices=tuple(voices)
        table_path(steps)
        self.default_steps=steps
        meta=read(PKG/'model.json')
        if meta["signature"]!=SIGNATURE:raise ValueError("Checkpoint and cache versions differ")
        if torch.cuda.mem_get_info()[0]<13*2**30:raise RuntimeError("Another model is using the GPU")
        self.device=torch.device('cuda')
        self.prepared={}
        self.online_time=online_time
        ensure(voices,steps=None if online_time else steps)
        self.redae=strict_load(Decoder,PKG/'redae')
        if online_time:  # Control for benchmark only: same saved speakers but uncached time.
            self.tts_core=strict_load(FireRedTTS3BaseCore,SRC/'fireredtts3_base')
        else:
            self.tts_core=strict_load(WithTable,PKG/'fireredtts3_base')
            self.tts_core.bind(steps)
        self.text_tokenizer=load_text_tokenizer(str(PKG/'text_tokenizer'))
        for name in voices:self.profile(name)
    def profile(self,name,*,reload=False):
        if reload:self.prepared.pop(name,None)
        if name not in self.prepared:
            ensure([name])
            p=profile_path(name)
            info=metadata(p)
            v=load_file(str(p),device='cpu')
            z=v['prompt_latents']
            spk=v['spk_emb']
            if (info['voice']!=name or info['sr']!=24000 or spk.shape!=(1,512)
                or z.shape!=(1,info['padded_samples']//960,64) or info['padded_samples']%3840
                or z.dtype!=torch.float32 or spk.dtype!=torch.float32):
                raise ValueError('Invalid reference profile')
            self.prepared[name]=(info,z.cuda(),spk.cuda())
        return self.prepared[name]

    def speech_tokens(self,info,text,language):
        # Match Base.generate exactly. Keep the original profile transcription intact.
        from soop_languages import speech_input
        return self._tokenize_text(speech_input(language,info['text'],text))

    @torch.inference_mode()
    def speak(self,voice,text,*,steps=None,cfg=2.,seed=1234,language="Ukrainian"):
        if steps is None:steps=self.default_steps
        table_path(steps)
        if not cfg>0:raise ValueError('Use positive CFG')
        if not text.strip() or '<|' in text:raise ValueError("Invalid speech text")
        if not self.online_time:self.tts_core.bind(steps)
        info,z,spk=self.profile(voice)
        ids=self.speech_tokens(info,text,language)
        if seed is not None:fix_seed(seed)
        latent=self.tts_core.generate(spk_emb=spk,text_tokens=ids,prompt_latents=z,
               n_timesteps=steps,inference_cfg=cfg,stop_threshold=.5,min_gen_steps=6,max_gen_steps=None)
        y,sr=self.redae.decode(latent)
        return y[:,info['padded_samples']:],sr
