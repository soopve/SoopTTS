"""Fused Qwen and PatchEncoder operations with frozen weights and ten steps per 160 ms."""
from norm23 import build_norm, load21, torch
from rope23 import rope_patch
from fast21 import install, build_x, Runner20, prepare_prompts, VOICES


def _single_decode(module, args, kwargs):
    # RedAE consumes the full latent once. The autoregressive Qwen is separate.
    if kwargs.get("past_key_values") is not None:
        raise ValueError("Unexpected incremental audio decoding")
    return args, dict(kwargs, use_cache=False)


@torch.inference_mode()
def load23(mode="C"):
    if mode == "B":
        return load21("B")
    if not __debug__ or mode != "C" or torch.cuda.get_device_capability() != (8,6):
        raise ValueError("Qwen optimizations require the validated GPU and enabled assertions")
    model = install(build_x())
    with rope_patch(model.tts_core.patch_encoder):
        r = Runner20(model, "C")
    if not (hasattr(r, "attrs20") and hasattr(r, "prefetch19")):
        raise RuntimeError("Missing MLP prefetching or attention output projection")
    r.decoder12 = build_norm(r, "C")
    r._encode = prepare_prompts(r, VOICES)
    r.no_kv23 = r.model.redae.decoder.qwen3.register_forward_pre_hook(_single_decode, with_kwargs=True)
    return r
