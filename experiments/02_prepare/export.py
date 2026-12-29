"""Create an independent synthesis checkpoint once. Do not duplicate the optional components."""
from common import *
import shutil
from safetensors import safe_open
from safetensors.torch import save_file
import torch

def export_one(folder,dst,keep):
    src=SRC/folder
    tgt=dst/folder
    tgt.mkdir()
    checkpoint=src/'model.safetensors'
    assert sha(checkpoint)==DIGEST[folder+'/model.safetensors']
    shutil.copyfile(src/'config.json',tgt/'config.json')
    with safe_open(str(checkpoint),framework='pt',device='cpu') as f:
        weights={k:f.get_tensor(k) for k in f.keys() if keep(k)}
        count=len(f.keys())
        print(folder,'tensors',count,'->',len(weights),flush=True)
        path=tgt/'model.safetensors'
        save_file(weights,str(path),metadata={'format':'pt'})
        with safe_open(str(path),framework='pt',device='cpu') as out:
            assert set(out.keys())==set(weights)
            for k,b in weights.items():
                a=out.get_tensor(k)
                assert a.shape==b.shape and a.dtype==b.dtype
                assert torch.equal(a.view(torch.uint8),b.view(torch.uint8)),k
    return dict(full=count,kept=len(weights),kept_bytes=sum(x.nbytes for x in weights.values()),
                file_bytes=path.stat().st_size,sha256=sha(path))

def export():
    if (PKG/'model.json').exists():
        m=read(PKG/'model.json')
        assert m['signature']==SIGNATURE
        for f,v in m['parts'].items():assert sha(PKG/f/'model.safetensors')==v['sha256']
        print('Existing package verified')
        return
    if PKG.exists():raise FileExistsError(PKG)
    with tempfile.TemporaryDirectory(dir=HERE,prefix='export_') as tmp:
        dst=Path(tmp)/'synth'
        dst.mkdir()
        core=export_one('fireredtts3_base',dst,lambda n:not is_time(n))
        decoder=export_one('redae',dst,lambda n:n.startswith('decoder.') and n not in EMBEDDINGS)
        assert core['kept']==649 and decoder['kept']==204
        shutil.copytree(SRC/'text_tokenizer',dst/'text_tokenizer')
        parts={'fireredtts3_base':core,'redae':decoder}
        data=dict(signature=SIGNATURE,parts=parts,
            tokenizer={p.name:sha(p) for p in (dst/'text_tokenizer').iterdir() if p.is_file()},
            full_bytes=sum(filesizes(SRC/f) for f in ('redae','fireredtts3_base','text_tokenizer','campp')))
        write(dst/'model.json',data)
        dst.rename(PKG)
    print('Verified output',data,flush=True)

if __name__=='__main__':export()
