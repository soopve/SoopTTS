"""D from experiment 03 with a single change: text embedding lookup on the host."""
import sys
from pathlib import Path
from typing import NamedTuple
HERE5=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE5.parent/'03_precision'))
from mixed import (torch, PKG, DEST, CORE, SIGNATURE, read, ensure, selected, WithTable, MixedBase,
                   table_path, strict_load, Decoder, load_text_tokenizer, load_file)

class TextBatch(NamedTuple):
    ids: torch.Tensor
    device: torch.device  # Destination of the embeddings and device for the CUDA time grid.

class HostVocabulary(torch.nn.Module):
    def __init__(self,embedding):
        super().__init__()
        self.embedding=embedding

    def forward(self,batch):
        if batch.ids.device.type!='cpu' or batch.device.type!='cuda':
            raise ValueError('Expected CPU token IDs and a CUDA destination')
        return self.embedding(batch.ids).to(batch.device)

def host_core():
    m,info=WithTable.from_pretrained(str(DEST),local_files_only=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(info)
    # assign=True retains the mapped CPU storage and the exact mixed dtypes.
    tensors=load_file(str(DEST/'model.safetensors'),device='cpu')
    m.load_state_dict(tensors,strict=True,assign=True)
    for k,v in m.state_dict().items():
        if v.dtype!=(torch.bfloat16 if selected(k) else torch.float32):
            raise ValueError(k)
    embedding=m.backbone_llm.embed_tokens
    assert embedding.weight.data_ptr()==tensors['backbone_llm.embed_tokens.weight'].data_ptr()
    assert embedding.weight.shape==(151936,2048)
    m.backbone_llm.embed_tokens=None
    m.eval().cuda()
    m.backbone_llm.embed_tokens=HostVocabulary(embedding)
    return m.eval()

class CpuVocabBase(MixedBase):
    def __init__(self,voices=(),steps=10):
        if isinstance(voices,str):voices=(voices,)
        voices=tuple(voices)
        table_path(steps)
        self.default_steps=steps
        original=read(PKG/'model.json')
        meta=read(DEST/'mixed.json')
        if original['signature']!=SIGNATURE or meta['signature']!=SIGNATURE or original['parts'][CORE]['sha256']!=meta['source_sha256']:
            raise ValueError('Incompatible base package')
        if torch.cuda.mem_get_info()[0]<7*2**30:raise RuntimeError('Insufficient free GPU memory')
        self.device=torch.device('cuda')
        self.prepared={}
        self.online_time=False
        ensure(voices,steps=steps)
        self.redae=strict_load(Decoder,PKG/'redae')
        self.tts_core=host_core()
        self.tts_core.bind(steps)
        self.text_tokenizer=load_text_tokenizer(str(PKG/'text_tokenizer'))
        for voice in voices:self.profile(voice)

    def _tokenize_text(self,text):
        ids=self.text_tokenizer(text,truncation=False,padding=False,add_special_tokens=False)['input_ids']
        return TextBatch(torch.tensor([ids],dtype=torch.long,device='cpu'),self.device)
