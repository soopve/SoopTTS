"""Recalculate the published table using Python's standard library. No GPU required."""
import json
from pathlib import Path
from statistics import mean


def main():
    data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
    engines = data["engines"]
    base = engines["original"]
    checks = data["verification"]
    count = data["passes"] * data["utterances"]
    if checks["samples_per_engine"] / data["sample_rate"] != checks["audio_seconds"]:
        raise ValueError("Sample count and audio duration differ")
    if set(checks["matches"]) != {"live", "batch"}:
        raise ValueError("Both optimized engines need verification")
    for tag, engine in engines.items():
        if len(engine["seconds"]) != data["passes"] or not (engine["fp32_matches"] == engine["wav_matches"] == count):
            raise ValueError(f"Incomplete timed data for {tag}")
        if tag != "original":
            eq = checks["matches"][tag]
            if not (eq["fp32"] == eq["wav"] == checks["utterances"]):
                raise ValueError(f"Incomplete coverage for {tag}")

    def saved(x, reference):
        return f"{100 * (1 - x / reference):.2f}%"

    print(f'{data["device"]} | {data["audio_seconds"]:.2f} s | {data["passes"]} passes')
    for e in engines.values():
        seconds = mean(e["seconds"])
        print(f'\n{e["label"]}')
        print(f'  {seconds:.3f} s | {data["audio_seconds"] / seconds:.2f}x real time | '
              f'{mean(base["seconds"]) / seconds:.2f}x Base | {saved(seconds, mean(base["seconds"]))} time saved')
        for key, label, unit in [
            ("disk_bytes", "Model assets", 2**30),
            ("ready_allocated_bytes", "PyTorch after warm-up", 2**30),
            ("synthesis_torch_peak_bytes", "PyTorch synthesis peak", 2**30),
            ("synthesis_driver_max_mib", "Process VRAM sampled", 1024),
        ]:
            print(f"  {label:<23} {e[key]/unit:6.2f} GiB | {saved(e[key], base[key])} saved")
    print(f'\nExtended FP32 and PCM16 checks per optimized engine | {checks["utterances"]} matches '
          f'| {checks["samples_per_engine"]:,} samples')


if __name__ == "__main__":
    main()
