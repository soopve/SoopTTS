"""Compare both engines with the six saved SDPA Base waveform hashes."""
import gc
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sooptts import load

def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    import torch
    rows = json.loads((ROOT / "runtime_inputs/checks.json").read_text(encoding="utf-8"))
    assert len(rows) == len({r["tag"] for r in rows}) == 6
    jobs = [(r["voice"], r["text"], r["seed"]) for r in rows]
    for mode in ("live", "batch"):
        m = load(mode)
        assert m.model_name == {"live": "Live", "batch": "Batch"}[mode]
        result = m.speak_many(jobs)
        for (wave, sr), row in zip(result, rows, strict=True):
            assert sr == 24000 and wave.dtype == torch.float32 and wave.numel() == row["samples"]
            b = wave.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
            if hashlib.sha256(b).hexdigest() != row["hashes"]["wave"]:
                raise RuntimeError(f"FP32 mismatch in {mode} for {row['tag']}")
        print(f"{m.model_name} | 6 of 6 match local SDPA Base at FP32", flush=True)
        del m, wave, result
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
