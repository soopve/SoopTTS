"""Create only the replacement core. The decoder, tokenizer, profiles and DiT table remain shared."""
from precision import *
import torch,shutil,tempfile
from safetensors.torch import load_file,save_file

CORE=PARTS[0]
DEST=HERE/'mixed_core'
def selected(k):
    return area(k)=='llm_linear'

def build():
    original=read(PKG/'model.json')
    assert original['signature']==SIGNATURE
    before=original['parts'][CORE]
    path=PKG/CORE/'model.safetensors'
    assert sha(path)==before['sha256']
    report=read(HERE/'weights.json')
    assert report['signature']==SIGNATURE
    if DEST.exists():
        meta=read(DEST/'mixed.json')
        assert meta['source_sha256']==before['sha256']
        assert meta['sha256']==sha(DEST/'model.safetensors')
        assert sha(PKG/CORE/'config.json')==sha(DEST/'config.json')
        measure(meta)
        return
    source=load_file(str(path),device='cpu')
    keys=[k for k in source if selected(k)]
    assert len(keys)==196 and all(k.startswith('backbone_llm.layers.') for k in keys)
    assert sum(source[k].numel() for k in keys)==1409286144
    with tempfile.TemporaryDirectory(prefix='tmp_pack_',dir=HERE) as temp:
        target=Path(temp)/'mixed_core'
        target.mkdir()
        shutil.copyfile(PKG/CORE/'config.json',target/'config.json')
        weights={k:(v.bfloat16() if selected(k) else v) for k,v in source.items()}
        out=target/'model.safetensors'
        save_file(weights,str(out),metadata={'format':'pt'})
        del weights
        stored=load_file(str(out),device='cpu')
        assert set(source)==set(stored)
        for k,actual in stored.items():
            expected=source[k].bfloat16() if selected(k) else source[k]
            assert expected.shape==actual.shape and expected.dtype==actual.dtype
            assert torch.equal(expected.view(torch.uint8),actual.view(torch.uint8)),k
        meta=dict(signature=SIGNATURE,source_sha256=before['sha256'],sha256=sha(out),
                  original_file_bytes=path.stat().st_size,file_bytes=out.stat().st_size,
                  bf16_keys=sorted(keys),bf16_count=sum(source[k].numel() for k in keys),
                  total_keys=len(stored),all_verified=True)
        write(target/'mixed.json',meta)
        target.rename(DEST)
    print('Verified',len(keys),'BF16 matrices,',len(stored)-len(keys),'unchanged tensors.')
    measure(meta)

def measure(meta):
    shared=filesizes(PKG)-filesizes(PKG/CORE)
    original_size=filesizes(PKG)
    mixed=filesizes(DEST)+shared
    data=dict(previous=original_size,mixed=mixed,saved=original_size-mixed,
              shared=shared,replacement_core=filesizes(DEST),metadata=meta)
    write(HERE/'pack.json',data)
    print('Total bytes',original_size,'->',mixed,'GiB',mixed/2**30,'saved GiB',(original_size-mixed)/2**30)
if __name__=='__main__': build()
