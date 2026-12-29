"""Measure one engine in a fresh process with your own prepared profiles and controls."""
import argparse
from pathlib import Path
import sys
import time
import json
import gc
import hashlib
import statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sooptts import load


def prepare_original(args):
    import torch
    import soundfile as sf
    from fireredtts3.llm.fireredtts3_base import FireRedTTS3Base
    sources = {}
    for voice in ("voice_a", "voice_b"):
        wav = getattr(args, voice)
        meta = json.loads((ROOT / "experiments/02_prepare/synth/profiles" / (voice + ".json")).read_text(encoding="utf-8"))
        if hashlib.sha256(wav.read_bytes()).hexdigest() != meta["audio_sha256"]:
            raise ValueError("Use the same audio as in tools/prepare.py")
        audio, rate = sf.read(wav, dtype="float32", always_2d=True)
        sources[voice] = dict(prompt_audio=torch.from_numpy(audio.T.copy()), prompt_audio_sr=rate,
                              prompt_text=meta["text"].rstrip() + " ")
    model = FireRedTTS3Base(str(ROOT / "pretrained_models"))
    model.tts_core.eval()
    model.redae.eval()

    def apply(jobs):
        return [model.generate(language="Ukrainian", text=t, seed=s, n_timesteps=10,
                               inference_cfg=2., **sources[v]) for v, t, s in jobs]
    return apply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("original", "live", "batch"))
    parser.add_argument("--voice-a", type=Path, help="The original reference WAV, only for original mode.")
    parser.add_argument("--voice-b", type=Path, help="The second reference WAV, only for original mode.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    if args.mode == "original" and not (args.voice_a and args.voice_b):
        parser.error("Provide --voice-a and --voice-b for original mode")
    import torch
    rows = json.loads((ROOT / "runtime_inputs/checks.json").read_text(encoding="utf-8"))
    assert len(rows) == 6
    width = 6 if args.mode == "batch" else 1
    sec = sum(r["samples"] for r in rows) / 24000
    times = []
    with torch.inference_mode():
        apply = prepare_original(args) if args.mode == "original" else load(args.mode).speak_many
        apply([("voice_a", "Добрий день.", 1234)] * width)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for tests in (rows, rows[::-1]):
            elapsed = 0.
            for pos in range(0, len(tests), width):
                group = tests[pos:pos + width]
                jobs = [(r["voice"], r["text"], r["seed"]) for r in group]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                result = apply(jobs)
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - t0
                for (y, sr), ref in zip(result, group, strict=True):
                    assert sr == 24000 and y.numel() == ref["samples"] and y.dtype == torch.float32
                    raw = y.detach().cpu().contiguous().numpy().tobytes()
                    if hashlib.sha256(raw).hexdigest() != ref["hashes"]["wave"]:
                        raise RuntimeError("Mismatched waveform for " + ref["tag"])
                del result, y
            times.append(elapsed)
        print(json.dumps(dict(mode=args.mode, width=width, seconds=times, audio_seconds=sec,
                              realtime=sec/statistics.mean(times), exact=12,
                              torch_peak_bytes=torch.cuda.max_memory_allocated()), indent=2))


if __name__ == "__main__":
    main()
