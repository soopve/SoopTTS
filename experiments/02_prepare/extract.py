"""Short-lived CUDA helper. Either the voice encoder or the time projections, never the full synthesizer."""
from common import *
import torch, torchaudio, soundfile as sf
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from fireredtts3.redae.redae import RedAE, RedAEConfig
from fireredtts3.campp.campp import CamppEmbedding
from fireredtts3.llm.modules import TimestepEmbedder

def state(part,use,source=SRC):
    with safe_open(str(source/part/'model.safetensors'),framework='pt',device='cpu') as f:
        return {k:f.get_tensor(k) for k in f.keys() if use(k)}

def load_ae(cls,use,source=SRC):
    w=state('redae',use,source)
    cfg=RedAEConfig.from_pretrained(str(source/'redae'),local_files_only=True)
    net,info=cls.from_pretrained(None,config=cfg,state_dict=w,local_files_only=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(info)
    return stage_encoder(net.eval())

class HostLayer(nn.Module):
    """Keep the original layer in RAM and transfer its tensors for one CUDA call."""
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, *args, **kwargs):
        state = {name: value.detach().cuda() for name, value in self.source.named_parameters()}
        state.update({name: value.detach().cuda() for name, value in self.source.named_buffers()})
        return torch.func.functional_call(self.source, state, args, kwargs, strict=True)


def stage_encoder(net):
    # Move the small projections and RoPE buffers once. Keep both Qwen stacks on CPU.
    stacks = (net.encoder.qwen3, net.encoder.downsample.qwen3)
    layers = [stack.layers for stack in stacks]
    for stack in stacks:
        stack.layers = nn.ModuleList()
    net.cuda()
    for stack, host in zip(stacks, layers, strict=True):
        stack.layers = nn.ModuleList(HostLayer(layer) for layer in host)
    return net.eval()

class EncoderOnly(RedAE):
    def __init__(self,config):
        super().__init__(config)
        self.decoder=None
        self.encoder.qwen3.embed_tokens=None
        self.encoder.downsample.qwen3.embed_tokens=None
    @property
    def sample_rate(self):
        return self.encoder.sample_rate

def dump(p,tensors,metadata):
    assert all(torch.isfinite(t).all() for t in tensors.values())
    tmp=p.with_suffix('.pending')
    p.parent.mkdir(exist_ok=True,parents=True)
    save_file({k:v.contiguous().cpu() for k,v in tensors.items()},str(tmp),metadata={'signature':SIGNATURE})
    tmp.replace(p)
    write(p.with_suffix('.json'),dict(signature=SIGNATURE,sha256=sha(p),size=p.stat().st_size,
            device=torch.cuda.get_device_name(),torch=torch.__version__,
            payload=sum(t.nbytes for t in tensors.values()),**metadata))
    print('Saved',p.name,p.stat().st_size,flush=True)

def prepare_voices(items):
    source=preparation_source('voices')
    if sha(source/'campp/campplus_voxceleb.bin')!=DIGEST['campp/campplus_voxceleb.bin']:
        raise ValueError('CAM++ weights differ')
    ae=load_ae(EncoderOnly,lambda k:k.startswith('encoder.') and k not in EMBEDDINGS,source)
    assert sum(p.numel() for p in ae.parameters())==294023616 and ae.downsample_rate==960
    speaker=CamppEmbedding(str(source/'campp/campplus_voxceleb.bin')).eval().cuda()
    for item in items:
        who=item['voice']
        if sha(item['path'])!=item['audio_sha256']:raise ValueError('Changed input')
        x,sr=sf.read(item['path'],dtype='float32',always_2d=True)
        a=torch.from_numpy(x.T.copy())[:1]
        if not torch.isfinite(a).all() or not .3<=len(x)/sr<=30: raise ValueError('Invalid reference')
        with torch.inference_mode():
            a=torchaudio.functional.resample(a,sr,ae.sample_rate)
            a=ae.pad_to_multiple_of(a,ae.downsample_rate*4).cuda()
            z=ae.encode(a,ae.sample_rate).float()
            speaker_vec=speaker.forward(a,ae.sample_rate)
            meta=dict(voice=who,id=item['id'],audio_sha256=item['audio_sha256'],text=item['text'],
                      padded_samples=a.shape[1],sr=ae.sample_rate)
            dump(profile_path(who),{'prompt_latents':z,'spk_emb':speaker_vec},meta)

def prepare_times(steps):
    weights=state('fireredtts3_base',is_time,preparation_source('steps'))
    def layer(module,prefix):
        module.load_state_dict({k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)},strict=True)
        return module.eval().cuda()
    assert sum(t.numel() for t in weights.values())==107322368
    tnet=layer(TimestepEmbedder(1024),'dit.t_embedder.')
    projections=[layer(nn.Sequential(nn.SiLU(),nn.Linear(1024,9216)),f'dit.blocks.{i}.adaLN_modulation.') for i in range(11)]
    projections.append(layer(nn.Sequential(nn.SiLU(),nn.Linear(1024,2048)),'dit.final_layer.adaLN_modulation.'))
    # Preserve the same CUDA operations, strides and two CFG rows as the original inference.
    with torch.inference_mode():
        t=torch.linspace(0,1,steps+1).cuda()
        grid=1-torch.cos(t*.5*torch.pi)
        series=[[] for _ in projections]
        for point in grid[:-1]:
            inp=point.view(-1,1,1).expand(2,-1,-1)
            emb=tnet(inp.view(-1)).unsqueeze(1)
            for target,proj in zip(series,projections):
                target.append(proj(emb))
        data={str(i):torch.stack(rows) for i,rows in enumerate(series)}
        dump(table_path(steps),data,dict(steps=steps,rows=2,grid=grid.tolist()))

if __name__=='__main__':
    task=json.load(sys.stdin)
    start=time.perf_counter()
    torch.cuda.init()
    if (torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3090" or
            str(torch.__version__) != "2.9.1+cu130" or not torch.backends.cudnn.allow_tf32
            or torch.backends.cuda.matmul.allow_tf32 or not __debug__):
        raise RuntimeError("Use the validated RTX 3090, default precision and Python assertions.")
    if task['kind']=='profiles':prepare_voices(task['items'])
    elif task['kind']=='table':prepare_times(task['steps'])
    else:raise ValueError('Unknown task')
    torch.cuda.synchronize()
    print(json.dumps(dict(pid=os.getpid(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                          prepare_s=time.perf_counter()-start,kind=task['kind'])),flush=True)
