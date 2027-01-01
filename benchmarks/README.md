# SoopTTS Exact measurements for v1.0.0

[Back to the project](../README.md) · [Українською](../README.uk.md) · [Raw measurements](results.json)

The published tables and [raw measurements](results.json) describe [v1.0.0](https://github.com/soopve/SoopTTS/tree/v1.0.0) with the original Mykyta profile. Version 1.1.0 uses the same model weights and a [new Mykyta profile](../THIRD_PARTY.md#voice-use). Its synthesized waveforms and durations can change. To test the version you have installed, see [Measure a local setup](#measure-a-local-setup).

Run `python benchmarks/report.py` to recalculate the published figures. This uses only the Python standard library and does not run synthesis.

## One comparison, three engines

We used an NVIDIA GeForce RTX 3090, Linux x86-64, driver 620.70.06, Python 3.12.3, PyTorch 2.9.1+cu130, CUDA 13.0 and Transformers 5.6.2. See the [pinned code and weights](../THIRD_PARTY.md). The reference is the full FireRedTTS3-Base with PyTorch SDPA substituted for FlashAttention 2 in a local copy. No results for the upstream FlashAttention 2 configuration are claimed.

Each pass contains six complete utterances from two voices, three per voice. The first voice contributes 20.16 s and the second contributes 18.08 s. At 24 kHz this totals 917,760 samples, or 38.24 s. The steps, guidance scale and seed were fixed at 10, 2 and 1234. The full model processed the preloaded reference audio per request. Both optimized modes used precomputed speaker features. The numbers reflect this end-to-end difference in synthesis work.

| Measurement | Full Base · SDPA | Live | Batch |
|---|---:|---:|---:|
| Concurrent utterances | 1 | 1 | 6 |
| Forward order, seconds | 29.22433 | 5.19404 | 3.77275 |
| Reverse order, seconds | 29.10903 | 5.19413 | 3.76767 |
| Mean, seconds | 29.16668 | 5.19409 | 3.77021 |
| Wall time saved | — | 82.19% | 87.07% |
| Audio seconds per second | 1.31 | 7.36 | 10.14 |
| Speedup relative to Base | 1.00× | 5.62× | 7.74× |
| FP32 and PCM16 matches across both passes | 12/12 | 12/12 | 12/12 |

We started a fresh process per engine, loaded the model and ran a warm-up. The timer covered host work in the synthesis call and GPU execution, with CUDA synchronization at both boundaries. Full Base and Live sum six calls. Batch runs one group of six, with separate request state and shared weights. File reads for the voice samples, loading, compilation and warm-up, the external comparison, copying results back for export, and writing WAVs fall outside the timer. Runtime checks inside the inference API are included.

Throughput is audio duration divided by mean synthesis time. Speedup over Base is the reference mean divided by the optimized mean. Batch measures completion of the whole group. It cannot predict when an interactive user will hear the first response. These two passes show the measured result on one machine, without estimating a population average or confidence interval.

## Memory and storage

| GiB | Full Base · SDPA | Live | Batch |
|---|---:|---:|---:|
| Model assets used for synthesis | 11.457 | 5.666 | 5.666 |
| PyTorch allocated after warm-up | 11.455 | 4.555 | 4.722 |
| PyTorch peak at setup and warm-up | 14.102 | 4.995 | 4.995 |
| PyTorch peak allocated during synthesis | 14.120 | 4.627 | 4.910 |
| PyTorch peak reserved during synthesis | 14.391 | 5.100 | 6.139 |
| Process VRAM sampled at setup and warm-up | 14.689 | 5.850 | 6.576 |
| Process VRAM sampled during synthesis | 14.711 | 5.477 | 6.619 |

* One GiB is 2³⁰ bytes. Base uses 12,301,337,351 bytes for the eight original Base, RedAE, CAM++ and tokenizer files, excluding Instruct. The two optimized modes share 6,084,323,696 bytes for the packed core, decoder, tokenizer, metadata, two profiles and a ten-step table. Profile size varies with the reference. The saving is **5.79 GiB (50.54%)**.
* The separate voice preparation files add about 1.12 GiB. The complete compact model download totals 7,289,722,950 bytes (6.79 GiB, **40.74% smaller** than Base). This figure counts the 15 model assets in the [manifest](../tools/assets.json). The two example profiles and controls ship with the source code. Both size comparisons exclude software, build intermediates and caches. A source build retains the original files and needs more disk space. The text embedding table stays in host memory during optimized inference.
* PyTorch's peak allocated counter was reset after warm-up. Live saved **9.49 GiB (67.23%)** and Batch saved **9.21 GiB (65.23%)** of peak allocations. Reserved memory also includes unused space in the caching allocator.
* We sampled the process ID with `nvidia-smi` every 100 ms across the synthesis window, including the gaps between calls. This includes driver and library overhead, and sampling can miss brief peaks. Observed maxima were lower by **62.77%** for Live and **55.01%** for Batch. They do not establish a minimum supported card size.

## Temporary memory for a new voice

Voice preparation runs in a separate, short-lived process. In the staged implementation the two RedAE transformer stacks remain in host memory. Each layer's original parameters move to the GPU for the duration of its forward pass. The small projections, rotation buffers and CAM++ still use CUDA.

| Voice preparation only | Resident encoder | Layer-by-layer transfer |
|---|---:|---:|
| Peak PyTorch allocation | 1,748 MiB | 132 MiB |
| Highest process VRAM sample | 2,276 MiB | 478 MiB |

We ran separate workers with one reference and then with both roughly six-second references. Each pair produced identical acoustic and speaker tensors. We checked the worker PID in the driver process list during the run and confirmed its absence after exit. These measurements cover the worker alone. The full Base pass that generates initial control hashes is separate, as are the synthesis numbers above. Driver polling may miss short peaks. Recording length and software versions can affect memory use.

A CPU-only trial on a Ryzen 7 5700X tested FP32 and BF16 autocast on each of two references. The subsequent CUDA synthesis differed from the SDPA Base waveform in all four cases. The staged version retains the GPU arithmetic for voice extraction.

## What was verified

A separate correctness check used 64 utterances totaling 290.72 s (6,977,280 samples per mode), including the six timed items. Each FP32 byte sequence and the complete PCM16 WAV file were compared to the corresponding full SDPA Base output. Both modes matched on 64/64. The WAV writer scales down only when the maximum absolute value exceeds 0.985. Comparing the raw FP32 bytes first catches differences that PCM conversion could mask.

We also created a fresh Python environment on the same Ubuntu 24.04 host, downloaded the pinned dependencies and original model files, and repeated the 64-item comparison with both modes. The current release includes [two derived profiles](../THIRD_PARTY.md#voice-use) and [six shorter startup controls](../examples/profiles/checks.json). The source recordings, extended test corpus and outputs are excluded.

## Measure a local setup

Follow the [installation instructions](../README.md) first. Run from the repository root. On a system where the launcher fetched Python headers locally, make them visible to Triton in the benchmark processes.

```bash
bash run.sh --verify
headers="$PWD/cache/headers/usr/include"
export CPATH="$headers/python3.12:$headers:$headers/x86_64-linux-gnu${CPATH:+:$CPATH}"
.venv/bin/python -B tools/benchmark.py live
.venv/bin/python -B tools/benchmark.py batch
```

The local benchmark measures two warm passes over the six startup controls in the installed version. These totaled 26.72 seconds in v1.0.0 and differ from the 38.24-second timing set. It checks the raw waveform hashes and reports elapsed time, throughput and peak PyTorch allocations. It does not recreate the private 64-item corpus, compare WAV files or sample driver memory. For driver measurements, monitor the process separately with `nvidia-smi --query-compute-apps=timestamp,pid,used_memory --format=csv -lms 100` and isolate synthesis from startup.

The optional command `.venv/bin/python -B tools/benchmark.py original --voice-a /path/a.wav --voice-b /path/b.wav` requires the full Base files in `pretrained_models/` and the exact two source WAVs matching the SHA-256 values in the profile metadata. For v1.1.0, `--voice-b` requires the processed Mykyta reference with both clicks removed. The normal verification and optimized benchmarks work without either recording.
