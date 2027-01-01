# SoopTTS Exact 1.1.0

**English** · **[Українською](README.uk.md)**

**Half the size. Faster synthesis. Same bits.**

**Vasyl Sup** ([@soopve](https://github.com/soopve)) · [Model weights · 6.79 GiB](https://huggingface.co/SoopVE/SoopTTS-Exact) · [Measurements](benchmarks/README.md) · [Attribution](THIRD_PARTY.md)

**SoopTTS Exact is my faster, smaller version of [FireRedTTS3-Base](https://github.com/FireRedTeam/FireRedTTS3).** I rebuilt the model from FireRedTeam’s original weights and optimized it for the NVIDIA GeForce RTX 3090 without retraining. Live and Batch support all **24 language tags and 21 Chinese dialect tags** from Base. Ukrainian remains the default.

**[Release v1.1.0](https://github.com/soopve/SoopTTS/releases/tag/v1.1.0)** · [SoopTTS-Exact-v1.1.0.zip](https://github.com/soopve/SoopTTS/releases/download/v1.1.0/SoopTTS-Exact-v1.1.0.zip) · [ZIP updates](UPDATE.md)

- **ZIP v1.1.0 and later** — run `bash run.sh --update` in your installation directory.
- **ZIP v1.0.0** has no updater. Extract v1.1.0 alongside your old installation. From the new directory containing `run.sh`, run `bash run.sh --update --target ../old-dir` once, replacing `../old-dir` with the path to the old installation.

## Performance measured with v1.0.0

✅ **Bit-for-bit identical audio to FireRedTTS3-Base on all 64 Ukrainian test utterances.** I compared Live and Batch with the full model running PyTorch SDPA. Both modes matched every FP32 sample and every byte of the exported PCM16 WAV files. [How I verified this](#what-exact-means)

**On disk**, Live and Batch share **5.67 GiB** of synthesis files, down from **11.46 GiB** for Base (50.54% smaller). The voice encoder adds 1.12 GiB, bringing the full model bundle to **6.79 GiB** (40.74% smaller than Base).

**During synthesis**, PyTorch used about one third as much GPU memory at peak in both modes. I measured the entire process separately on the same RTX 3090.

| VRAM during synthesis | Base · SDPA | 🟦 Live | 🟪 Batch |
|---|---:|---:|---:|
| Peak allocated by PyTorch | 14.12 GiB | **4.63 GiB** (−67.23%) | **4.91 GiB** (−65.23%) |
| Highest reading for the entire process | 14.71 GiB | **5.48 GiB** (−62.77%) | **6.62 GiB** (−55.01%) |

The second row includes driver and library overhead. I sampled it every 100 ms with `nvidia-smi`. [How I measured memory](benchmarks/README.md#memory-and-storage)

## Quick start

**Tetiana and Mykyta are ready to use.** The [example profiles](examples/profiles/) include encoded features and transcripts from [Yehor/opentts-uk](https://huggingface.co/datasets/Yehor/opentts-uk). The original WAV recordings are excluded. You only need to supply text.

**New in v1.1.0.** I replaced the clicks before and after Mykyta’s speech with quiet sound from the same recording, preserving every speech sample and the six-second duration. I then regenerated his [RedAE features and CAM++ speaker embedding](THIRD_PARTY.md#voice-use). Keep using `--voice mykyta` or `voice_b` in Python. His intonation and timing can differ from v1.0.0. Tetiana’s profile is unchanged.

Use Linux x86-64, an **NVIDIA GeForce RTX 3090** (24 GiB), a driver compatible with CUDA 13.0, Python 3.12, Git, a C compiler, `nvidia-smi` and `flock`. Allow about 50 GiB of free disk space for setup from source. If Python development headers are missing, the launcher tries to unpack them locally using APT. The optimized loader checks for at least 7 GiB of free VRAM.

Extract the v1.1.0 ZIP into a new directory. Open a terminal in the directory containing `run.sh` and run the following command.

```bash
bash run.sh
```

When you see `Text to speak / Текст для озвучення`, type a sentence in Ukrainian and press **Enter**. By default, SoopTTS reads it in **Tetiana’s voice** using **Live mode**.

Use `--voice mykyta` to switch voices or `--mode batch` to process several lines together. To skip the prompt, supply text with `--text` or a file with `--input`.

```bash
bash run.sh --voice tetiana --text 'Вітаю! Сьогодні гарний день.'
bash run.sh --voice mykyta --text 'Добрий вечір! Як минув день?'
bash run.sh --mode batch --voice mykyta --input examples/uk.txt
```

### Select a language

In v1.1.0, Live and Batch each reproduced **109 of 109** full FireRedTTS3-Base (PyTorch SDPA) cases on an RTX 3090, byte for byte in FP32 and PCM16 WAV. The set included 64 Ukrainian utterances from Tetiana and the updated Mykyta, plus 45 examples from Tetiana covering 24 languages and 21 Chinese dialects. Mykyta’s references were regenerated from the cleaned recording. The dialect tests shared a single Chinese sentence. This measures parity with Base. Accent and naturalness require separate evaluation.

```bash
bash run.sh --list-languages
bash run.sh --language en --text 'Welcome to our home.'
bash run.sh --lang pl --mode batch --voice mykyta --text 'Miło cię widzieć.'
bash run.sh --language ZH_Sichuan --text '欢迎来成都。'
```

The CLI applies one target language to every line. Use a listed code or a FireRed name such as `English`. Language selection works offline with the same weights. Supply text in that language, writing numbers and abbreviations as they should sound. The selector does not translate, detect the language, or run a separate normalization service. The reference transcript always stays in its original language. For pronunciation checks, try a speaker recorded in the target language. The published 64-utterance comparison and six startup checks cover Ukrainian. Language tags alone do not establish pronunciation quality.

On the first run, the launcher creates `.venv/`, installs dependencies and prepares the model. Before synthesis it checks six reference signals in each mode. Successful verification is cached. Run `bash run.sh --verify` to repeat the checks. The terminal prints the paths to the **24 kHz WAVs** under `runs/`. The manifest also contains your input text.

## Model installation

**SoopTTS Exact 1.1.0 uses the same model weights as 1.0.0.** The new Mykyta profile ships with the code. You can reuse installed weights when updating.

**Automatic download.** On first use, `bash run.sh` retrieves the root `config.json` for SoopTTS Exact 1.0.0 and 15 model files from [Hugging Face](https://huggingface.co/SoopVE/SoopTTS-Exact). The bundle includes the voice encoder and totals **6.79 GiB**. Before installing, the launcher checks the version, bundle parameters, configuration SHA-256 and [file checksums](tools/assets.json). Run `bash run.sh --setup-only` to install without speaking.

After setup, synthesis works offline. Existing installations skip model and configuration downloads. The launcher sends no usage statistics.

**Manual download.** Open [Files for version 1.0.0](https://huggingface.co/SoopVE/SoopTTS-Exact/tree/f5f71ee4f4dc5151d00ca53ae383a38e2c81577c). Save the root `config.json` and the 15 files starting with `compact_core--`, `synth--` or `voices--` in one folder. Keep their names unchanged. On a fresh checkout, replace the path below with your folder.

```bash
SOOPTTS_BUNDLE_DIR="/path/to/weights" bash run.sh
```

A local folder takes priority. Allow another 6.79 GiB for the installed copy when importing from outside the project cache. Both methods require additional space and network access for Python dependencies and the [pinned FireRedTTS3 code](THIRD_PARTY.md) on first setup.

To install from a compatible mirror, run `SOOPTTS_REPO=owner/repository bash run.sh --setup-only` with the mirror’s repository ID. To rebuild from the original 12.3 GB of Base files, use `SOOPTTS_FROM_SOURCE=1 bash run.sh` in a fresh checkout without a local bundle. A failed compact download stops the installer without starting a Base download.

## Choose a mode

| Mode | Best for | How it works |
|---|---|---|
| **Live** | A single response | Returns one complete utterance at a time. It does not stream partial audio. |
| **Batch** | A queue of independent utterances | Processes up to six lines concurrently and preserves their order. |

Each nonempty line in a UTF-8 input file is one utterance. The 160 ms steps within each utterance remain sequential. Batch requires the stop signal after at most 399 generated steps (63.84 s) per line. Split long passages into short sentences.

## Add a voice after setup

Follow [FireRedTeam’s guidance](https://github.com/FireRedTeam/FireRedTTS3#usage-disclaimer) on zero-shot voice cloning **solely for academic research**. Use an authorized mono WAV (0.3–30 seconds) and a UTF-8 file containing exactly what was said. About six seconds of clear speech is a useful starting point. Pick a new ID such as `reader`.

```bash
bash run.sh --add-voice --name reader --audio /path/reader.wav --transcript /path/reader.txt
bash run.sh --voice reader --text 'Добрий вечір!'
bash run.sh --mode batch --voice reader --input examples/uk.txt
```

A temporary worker keeps RedAE transformer weights in host RAM, transfers one layer at a time to the GPU and computes the speaker embedding with CAM++. It saves the profile, exits and releases its VRAM. Subsequent synthesis uses the profile directly. Repeating the command with the same ID, recording and transcript reuses it. Use a new ID for different inputs. Keep personal recordings, profiles, transcripts and output files private.

In v1.0.0 tests with six-second references the worker used up to **478 MiB** of sampled process VRAM, including a peak of **132 MiB** in PyTorch allocations. Allow extra memory if the synthesizer is resident. Longer inputs may need more. CPU-only encoding failed bitwise verification and is excluded from Exact.

## Results on one RTX 3090 with v1.0.0

I timed six utterances across two voices, totaling **38.24 seconds of speech** per pass. The times below are averages of two warm passes. I checked bitwise identity separately across 64 utterances.

| Metric | FireRedTTS3-Base · SDPA | 🟦 Live | 🟪 Batch |
|---|---:|---:|---:|
| Synthesis assets on disk | 11.46 GiB | 5.67 GiB | 5.67 GiB |
| Peak PyTorch allocation | 14.12 GiB | 4.63 GiB | 4.91 GiB |
| Highest sampled process VRAM | 14.71 GiB | 5.48 GiB | 6.62 GiB |
| Time for six utterances | 29.167 s | **5.194 s** | **3.770 s** |
| Speed relative to real time | 1.31× | 7.36× | 10.14× |
| Speedup over Base | 1.00× | **5.62×** | **7.74×** |
| **Bitwise matches (FP32 and WAV)** | Reference | ✅ **64/64** | ✅ **64/64** |

Peak sampled process VRAM fell by **62.77% in Live** and **55.01% in Batch**. Batch measures total throughput across six jobs. Loading, warm-up and WAV export fall outside the timer. The [method and raw values](benchmarks/README.md) explain how to compare these results.

### What Exact means

I generated the same 64 utterances with the full **FireRedTTS3-Base**, Live and Batch using the same texts, voice references and random seeds. My reference used PyTorch SDPA in place of FlashAttention 2.

1. **Before export**, I compared the raw bytes of all **6,977,280 FP32 audio samples** per mode (290.72 seconds at 24 kHz). Every bit matched Base.
2. **After export**, I compared each complete PCM16 WAV file with its Base counterpart. All **64 files** matched byte for byte in each mode.

These [results](benchmarks/results.json) cover the tested RTX 3090 setup and inputs. They do not establish bitwise identity on other hardware or with other attention implementations. Exact compares engines using identical inputs. The updated Mykyta profile changes the input, so its v1.1.0 output can differ from the v1.0.0 recordings.

> [!TIP]
> Run `bash run.sh --verify` to check both modes against the [six bundled Base waveform hashes](examples/profiles/checks.json). The full [64-utterance test](benchmarks/README.md#what-was-verified) uses a separate corpus.

## Reuse a loaded instance in Python

Use the project environment after setup. The Python IDs for Tetiana and Mykyta are `voice_a` and `voice_b`. Additional voices use the IDs you chose.

```python
import sooptts

model = sooptts.load("batch")  # sooptts.load() selects Live
outputs = model.speak_many([
    ("voice_a", "Добрий день!", 1234),
    ("voice_b", "Радий вас чути.", 1234),
    ("voice_a", "Good morning!", 1234, "en"),
    ("voice_b", "Guten Morgen!", 1234, "German"),
])
for waveform, sample_rate in outputs:
    print(waveform.shape, sample_rate)
waveform, sample_rate = model.speak("voice_a", "Bonjour !", language="fr")
```

Live and Batch accept the same optional language argument. For a list of canonical names, see `sooptts.SUPPORTED_LANGUAGES`. Existing three-field jobs still use Ukrainian. A language applies to its own utterance only.

Each result is a CUDA FP32 waveform and its sample rate. Use the instance from the same thread and CUDA stream that created it. Recreate the instance after an inference error. For long queues, consume results in small groups to bound GPU memory.

## Credits and license

[Apache License 2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party sources and voice use](THIRD_PARTY.md) · [Cite this software](CITATION.cff)

Please credit **FireRedTeam** for FireRedTTS3 and **Vasyl Sup** for the SoopTTS inference optimizations. SoopTTS is an independent project.
