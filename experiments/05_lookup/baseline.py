"""Reference inference path with the text vocabulary in host memory."""
from cpu_vocab import CpuVocabBase
STEP=5
PATCH_FRAMES=4
DEFAULT_STEPS=10
VOICES=('voice_a','voice_b')

def load_baseline(voices=VOICES):
    model=CpuVocabBase(voices,steps=DEFAULT_STEPS)
    c=model.tts_core
    if (c.patch_size,c.patch_encoder.patch_size,c.history_patches,c.history_length)!=(4,4,2,8):
        raise RuntimeError('The accepted control needs 4 current frames and 8 historical frames')
    embedding=c.backbone_llm.embed_tokens.embedding.weight
    if embedding.is_cuda or embedding.shape!=(151936,2048):
        raise RuntimeError('The reference inference path requires a CPU text vocabulary')
    return model
