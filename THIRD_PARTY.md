# Attribution and scope

SoopTTS is an independent inference project by **Vasyl Sup** (Soop). Credit for the original model, its training and its upstream implementation belongs to **FireRedTeam and its contributors**. The SoopTTS name identifies this optimization project. There is no affiliation or endorsement implied.

## FireRedTTS3

| Resource | Pinned source |
|---|---|
| Code | [FireRedTeam/FireRedTTS3 · 7a1f3a7](https://github.com/FireRedTeam/FireRedTTS3/tree/7a1f3a7282ff184cc1c7f070556baaf5f08b5216) |
| Model files | [FireRedTeam/FireRedTTS3 · dcf1bdc](https://huggingface.co/FireRedTeam/FireRedTTS3/tree/dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610) |
| License | [Upstream license](https://github.com/FireRedTeam/FireRedTTS3/blob/main/LICENSE) and [model card](https://huggingface.co/FireRedTeam/FireRedTTS3) identify Apache-2.0. [Local copy](LICENSE) |
| Paper | [FireRedTTS3](https://arxiv.org/abs/2608.17492) |

The GitHub package contains the optimization code, build scripts, tests, two voice profiles and benchmark data. The launcher fetches the original code separately and makes a working copy. In that copy, attention in `llm/fireredtts3_base.py` and `redae/redae.py` uses PyTorch SDPA in place of FlashAttention 2. Each changed file receives a notice. The upstream checkout is kept intact.

The builder removes unused inference parameters, separates the RedAE encoder and decoder, precomputes a time-step table and stores selected weights in compact representations. The model bundle contains the resulting checkpoints, CAM++ and tokenizer files. The GitHub source distribution excludes these model weights. No retraining was performed.

## Voice use

The [upstream usage disclaimer](https://github.com/FireRedTeam/FireRedTTS3#usage-disclaimer) identifies zero-shot voice cloning as intended solely for academic research. Follow that guidance. Use recordings you have permission to use for this purpose. Do not impersonate anyone or misrepresent synthetic speech as a genuine recording. Model licensing does not grant rights in third-party voices, recordings or transcripts.

The two profiles come from [Yehor/opentts-uk](https://huggingface.co/datasets/Yehor/opentts-uk), accessed via the [Solod-TTS demo](https://solod-tts.knysh.uk/). The [dataset license section](https://huggingface.co/datasets/Yehor/opentts-uk#license) lists these two voices under Apache-2.0. See also the [original Ukrainian TTS collection](https://github.com/egorsmkv/ukrainian-tts-datasets).

| Speaker | Dataset ID | Profile |
|---|---|---|
| Tetiana (Тетяна) | `tetiana-001131` | [voice_a](examples/profiles/voice_a.json) |
| Mykyta (Микита) | `mykyta-001550` | [voice_b](examples/profiles/voice_b.json) |

In v1.1.0, two clicks in `mykyta-001550` were replaced with quiet background audio from the same six-second recording. Only the intervals from 0.009333 to 0.097688 s and from 5.889583 to 5.970375 s were edited. The speech samples, duration and transcript are unchanged. RedAE acoustic features and the CAM++ speaker embedding were recomputed from the cleaned WAV. The `audio_sha256` field in [voice_b.json](examples/profiles/voice_b.json) identifies that WAV. Tetiana's profile is unchanged.

Each source excerpt was converted into reusable RedAE acoustic features and a CAM++ speaker representation. The adjacent JSON includes its short transcript, source ID, attribution and hashes. The profiles retain speaker characteristics and their acoustic features can be decoded into speech. Treat them as voice data. The original WAVs, the cleaned WAV and generated speech are excluded. The [six verification cases](examples/profiles/checks.json) contain Ukrainian prompts and waveform hashes from the full SDPA reference.

## Redistribution

SoopTTS source is offered under [Apache License 2.0](LICENSE). When redistributing covered material, include the license, mark changed files, preserve applicable attribution notices and pass through required NOTICE content. Review [sections 4 and 6](https://www.apache.org/licenses/LICENSE-2.0) for the exact terms and trademark limitations. This repository includes a [NOTICE](NOTICE). No upstream NOTICE file was present at the pinned source revision.

PyTorch, torchaudio, Triton, the NVIDIA CUDA libraries, Transformers and the other installed dependencies are obtained separately, each under its own terms. The reduction order in the DiT normalization implementation references the [PyTorch v2.9.1 CUDA normalization kernel](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/layer_norm_kernel.cu). No third-party binaries are bundled.
