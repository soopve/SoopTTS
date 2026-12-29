"""Shared constants for the FireRedTTS3-Base experiment. No torch imports here."""
import hashlib, json, os, sys, time, re, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=ROOT/'pretrained_models'
PKG=HERE/'synth'
MODEL_ID='dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610'
SIGNATURE='fr3-sdpa-fp32-v1-'+MODEL_ID
DIGEST={
 'redae/model.safetensors':'0723e87fdaf46d377f01aa32ce56b43f43f9b249415bc8b8f81040eaa8b14abe',
 'fireredtts3_base/model.safetensors':'d6ceed109a04207ef48bc669fb68248d3a44d990fcf2b9641990a6134d2ebb8a',
 'campp/campplus_voxceleb.bin':'5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de'}
EMBEDDINGS={'encoder.qwen3.embed_tokens.weight','encoder.downsample.qwen3.embed_tokens.weight','decoder.qwen3.embed_tokens.weight'}
def is_time(k):
    return k.startswith('dit.t_embedder.') or (k.startswith('dit.') and '.adaLN_modulation.' in k)
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(Path(p).read_text('utf-8-sig'))
def write(p,meta):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=p.parent,delete=False) as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
        f.write('\n')
    Path(f.name).replace(p)
def checked(name):
    if not re.fullmatch('[0-9A-Za-z_-]{1,64}',name):
        raise ValueError('Invalid ID')
    return name
def filesizes(p):
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
def cache_root():
    # Both the synthesizer and its child processes can use an empty, isolated test cache.
    key=os.environ.get('FIRERED02_PROBE')
    if key is None:return PKG
    dest=(HERE/checked(key)).resolve()
    if not key.startswith('probe_') or dest.parent!=HERE or not dest.is_dir():
        raise ValueError('Invalid probe path')
    return dest
def profile_path(who):
    return cache_root()/'profiles'/(checked(who)+'.safetensors')
def addon_dir(kind):
    # Staged private profiles use the same read-only enrollment bundle.
    return HERE/'addons'/checked(kind)
def preparation_source(kind):
    folder=addon_dir(kind)
    if not folder.exists() and os.environ.get('FIRERED02_ONLY_ADDONS')!='1':
        return SRC
    meta=read(folder/'index.json')
    if meta['signature']!=SIGNATURE or meta['kind']!=kind:
        raise ValueError('Incompatible preparation weights')
    for part,digest in meta['files'].items():
        if sha(folder/part)!=digest:raise ValueError('Incorrect preparation weights')
    return folder
def table_path(steps):
    if type(steps) is not int or not 1<=steps<=64:
        raise ValueError('Steps must be an integer in 1..64')
    return cache_root()/'tables'/f'time_{steps}_cfg2rows.safetensors'
