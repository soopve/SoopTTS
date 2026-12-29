"""Load only the Qwen projections as resident BF16. No change to the model's autocast scopes."""
from pack import *
from engine import WithTable,PreparedBase,Decoder,strict_load,load_text_tokenizer,ensure,table_path

def load_mixed_core():
    meta=read(DEST/'mixed.json')
    if meta['signature']!=SIGNATURE:raise ValueError('Incompatible engine version')
    # HF can promote tensors to the default dtype. Reassign the stored dtypes on CPU
    # before CUDA transfer, preserving non-persistent buffers created by HF.
    core,info=WithTable.from_pretrained(str(DEST),local_files_only=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(info)
    stored=load_file(str(DEST/'model.safetensors'),device='cpu')
    core.load_state_dict(stored,strict=True,assign=True)
    used=sorted(k for k,p in core.named_parameters() if p.dtype==torch.bfloat16)
    if used!=meta['bf16_keys'] or len(used)!=196:raise RuntimeError('Unexpected set of reduced parameters')
    for k,v in core.state_dict().items():
        if v.dtype!=(torch.bfloat16 if selected(k) else torch.float32):
            raise ValueError('Incorrect dtype: '+k)
        if selected(k) and not isinstance(core.get_submodule(k.rsplit('.',1)[0]),torch.nn.Linear):
            raise ValueError('Expected a Linear layer: '+k)
    return core.eval().cuda()

class MixedBase(PreparedBase):
    """Same generation, decoding, voices and tables as PreparedBase in experiment 02."""
    def __init__(self,voices=(),steps=10):
        if isinstance(voices,str):voices=(voices,)
        voices=tuple(voices)
        table_path(steps)
        self.default_steps=steps
        original=read(PKG/'model.json')
        if original['signature']!=SIGNATURE or original['parts'][CORE]['sha256']!=read(DEST/'mixed.json')['source_sha256']:
            raise ValueError('Incompatible base package')
        if torch.cuda.mem_get_info()[0]<9*2**30:raise RuntimeError('Insufficient free GPU memory')
        self.device=torch.device('cuda')
        self.prepared={}
        self.online_time=False
        ensure(voices,steps=steps)
        self.redae=strict_load(Decoder,PKG/'redae')
        self.tts_core=load_mixed_core()
        self.tts_core.bind(steps)
        self.text_tokenizer=load_text_tokenizer(str(PKG/'text_tokenizer'))
        for voice in voices:self.profile(voice)
