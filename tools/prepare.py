"""Prepare SoopTTS on Linux using the pinned local FireRedTTS3 sources and Base weights.

Run with two authorized mono recordings and their exact UTF-8 transcripts.
No downloads, uploads, or copying of input audio. Use a private worktree for
the generated speaker features, transcripts and local verification hashes.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream"
WEIGHTS = ROOT / "pretrained_models"
RUNTIME = ROOT / "runtime"
INPUTS = ROOT / "runtime_inputs"
EXP = ROOT / "experiments"
SYNTH = EXP / "02_prepare/synth"
COMPACT = EXP / "08_dit/compact_core"
COMMIT = "7a1f3a7282ff184cc1c7f070556baaf5f08b5216"
REVISION = "dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610"
# File size in bytes and Hub digest (SHA-256 for LFS, Git blob ID for ordinary files).
FILES = {'campp/campplus_voxceleb.bin': [29357703, '5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de'],
 'fireredtts3_base/config.json': [420, '10f7f323437ed09772fb92c0719fc44b068d59c1'],
 'fireredtts3_base/model.safetensors': [8482608484,
                                        'd6ceed109a04207ef48bc669fb68248d3a44d990fcf2b9641990a6134d2ebb8a'],
 'redae/config.json': [853, 'f0a55f0f5585220610e4bef9818839ca6a761932'],
 'redae/model.safetensors': [3775160672, '0723e87fdaf46d377f01aa32ce56b43f43f9b249415bc8b8f81040eaa8b14abe'],
 'text_tokenizer/tokenizer.json': [11422654, 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'],
 'text_tokenizer/tokenizer_config.json': [9732, '417d038a63fa3de29cfde265caedae14d1a58d92'],
 'text_tokenizer/vocab.json': [2776833, '4783fe10ac3adce15ac8f358ef5462739852c569']}
PHRASES = (
    "За вікном на гілці сидить маленька синиця.",
    "На столі лежать два олівці й чистий аркуш паперу.",
    "Після обіду я зайду до бібліотеки по книжку.",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_file(path, expected):
    size, digest = expected
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or incorrect file {path} for model revision {REVISION}")
    if len(digest) == 64:
        computed = sha(path)
    else:
        computed = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
    if computed != digest:
        raise ValueError(f"Incorrect checksum for {path}")


def stage_sdpa():
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(SOURCE), *args])

    if git("rev-parse", "HEAD").decode().strip() != COMMIT:
        raise ValueError(f"Check out FireRedTTS3 revision {COMMIT} in upstream/")
    if git("status", "--porcelain", "--untracked-files=no", "--", "fireredtts3"):
        raise ValueError("Tracked FireRedTTS3 source files must match the pinned revision")
    paths = git("ls-files", "-z", "--", "fireredtts3").decode().split("\0")
    changes = {"llm/fireredtts3_base.py": 1, "redae/redae.py": 2}
    RUNTIME.mkdir(exist_ok=True)
    target = RUNTIME / "fireredtts3"
    with tempfile.TemporaryDirectory(dir=RUNTIME) as staging:
        dst = Path(staging) / "fireredtts3"
        for name in filter(None, paths):
            source = SOURCE / name
            if source.is_symlink() or not source.resolve().is_relative_to(SOURCE.resolve()):
                raise ValueError(f"Expected a regular source file at {name}")
            path = Path(staging) / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, path)
        for name, count in changes.items():
            path = dst / name
            text = path.read_text(encoding="utf8")
            if text.count("flash_attention_2") != count:
                raise RuntimeError(f"Unexpected attention backend in {name}")
            notice = "# Modified by SoopTTS: use PyTorch SDPA for attention in this local copy.\n"
            path.write_text(notice + text.replace("flash_attention_2", "sdpa"), encoding="utf8")
        if target.exists():
            for p in dst.rglob("*"):
                if p.is_file() and p.read_bytes() != (target / p.relative_to(dst)).read_bytes():
                    raise FileExistsError("Existing runtime differs. Use an empty runtime/ directory.")
        else:
            dst.rename(target)
    print("Local SDPA runtime ready.", flush=True)


def reference(voice, wav, transcript):
    import numpy as np
    import soundfile as sf

    wav = wav.resolve(strict=True)
    text = transcript.read_text(encoding="utf-8-sig").strip()
    if not text or "<|" in text:
        raise ValueError(f"Provide a plain transcript for {voice}")
    with sf.SoundFile(wav) as sound:
        if sound.channels != 1 or not .3 <= len(sound) / sound.samplerate <= 30:
            raise ValueError(f"Use 0.3 to 30 seconds of mono speech for {voice}")
        x = sound.read(dtype="float32")
        if not np.isfinite(x).all() or not np.any(x):
            raise ValueError(f"Invalid audio for {voice}")
    return dict(voice=voice, id=voice, path=str(wav), audio_sha256=sha(wav), text=text)


def references(args):
    return [reference(voice, *getattr(args, voice)) for voice in ("voice_a", "voice_b")]


def run(script, task=None):
    print(f"Running {script}", flush=True)
    subprocess.run(
        [sys.executable, "-B", "-u", str(EXP / script)], check=True, cwd=ROOT,
        input=None if task is None else json.dumps(task), text=True,
    )


def prepare_weights(items):
    # Extraction runs in separate processes. All of their CUDA allocations
    # are released before loading the full Base model for verification.
    if not COMPACT.exists():
        run("02_prepare/export.py")
    else:
        codec = read(COMPACT / "codec.json")
        if (codec["signature"] != "fr3-sdpa-fp32-v1-" + REVISION
                or codec["sha256"] != sha(COMPACT / "model.safetensors")
                or codec["config_sha256"] != sha(COMPACT / "config.json")):
            raise ValueError("Existing compact checkpoint failed verification")
    original = read(SYNTH / "model.json")
    if original["signature"] != "fr3-sdpa-fp32-v1-" + REVISION:
        raise ValueError("Incorrect decoder revision")
    if sha(SYNTH / "redae/model.safetensors") != original["parts"]["redae"]["sha256"]:
        raise ValueError("Incorrect decoder checksum")
    for name, expected in FILES.items():
        if name.startswith("text_tokenizer/") or name == "redae/config.json":
            verify_file(SYNTH / name, expected)
    run("02_prepare/extract.py", {"kind": "profiles", "items": items})
    run("02_prepare/extract.py", {"kind": "table", "steps": 10})
    if not COMPACT.exists():
        run("03_precision/precision.py")
        run("03_precision/pack.py")
        run("08_dit/pack8.py")


def make_checks(items):
    # Generate references from the full SDPA Base path with the same
    # conditioning, seed and text used during Batch's startup self-test.
    import soundfile as sf
    import torch
    from fireredtts3.llm.fireredtts3_base import FireRedTTS3Base

    def digest(t):
        return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    model = FireRedTTS3Base(str(WEIGHTS))
    model.tts_core.eval()
    model.redae.eval()
    original = model.redae.decode
    captured = {}

    def capture(x, *args, **kwargs):
        y, rate = original(x, *args, **kwargs)
        captured.update(latent=x, decoder=y)
        return y, rate

    model.redae.decode = capture
    rows = []
    with torch.inference_mode():
        for index, text in enumerate(PHRASES, 1):
            for item in items:
                voice = item["voice"]
                path = Path(item["path"])
                if sha(path) != item["audio_sha256"]:
                    raise ValueError(f"The recording for {voice} changed during setup")
                x, sr = sf.read(path, dtype="float32", always_2d=True)
                captured.clear()
                signal, rate = model.generate(
                    language="Ukrainian", prompt_text=item["text"].rstrip() + " ",
                    prompt_audio=torch.from_numpy(x.T.copy()), prompt_audio_sr=sr,
                    text=text, n_timesteps=10, inference_cfg=2., seed=1234,
                )
                if (rate != 24000 or signal.dtype != torch.float32 or not signal.numel()
                        or not torch.isfinite(signal).all() or set(captured) != {"latent", "decoder"}):
                    raise RuntimeError(f"Invalid reference waveform for {voice}")
                tag = f"{index:02d}_{voice}"
                hashes = {k: digest(v) for k, v in dict(captured, wave=signal).items()}
                rows.append(dict(tag=tag, voice=voice, text=text, seed=1234,
                                 samples=signal.numel(), hashes=hashes))
                print("Reference", tag, signal.numel(), "samples", flush=True)
    with tempfile.NamedTemporaryFile("w", dir=INPUTS, encoding="utf8", delete=False) as out:
        json.dump(rows, out, indent=2, ensure_ascii=False)
        out.write("\n")
    Path(out.name).replace(INPUTS / "checks.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("a", "b"):
        parser.add_argument("--voice-" + key, nargs=2, type=Path, metavar=("AUDIO", "TRANSCRIPT"))
    parser.add_argument("--runtime-only", action="store_true",
                        help="Stage only the pinned local SDPA code without model or voice preparation.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O or -OO. Packing requires assertions.")
    if not args.runtime_only and (not args.voice_a or not args.voice_b):
        parser.error("Supply both --voice-a AUDIO TRANSCRIPT and --voice-b AUDIO TRANSCRIPT.")
    if args.runtime_only and (args.voice_a or args.voice_b):
        parser.error("Use --runtime-only without voice inputs.")
    if not sys.platform.startswith("linux"):
        parser.error("This CUDA build targets Linux.")
    import fcntl
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONPATH=str(RUNTIME), TOKENIZERS_PARALLELISM="false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    INPUTS.mkdir(exist_ok=True)
    with (INPUTS / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage_sdpa()
        # The runtime directory can be absent when Python starts for the first time.
        sys.path.insert(0, str(RUNTIME))
        importlib.invalidate_caches()
        if importlib.util.find_spec("fireredtts3") is None:
            raise RuntimeError("The local SDPA package could not be imported")
        if args.runtime_only:
            return
        items = references(args)
        import torch
        if (not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3090"
                or str(torch.__version__) != "2.9.1+cu130" or not torch.backends.cudnn.allow_tf32
                or torch.backends.cuda.matmul.allow_tf32):
            raise RuntimeError("Use the validated RTX 3090 and PyTorch 2.9.1+cu130 with default precision.")
        for name, expected in FILES.items():
            verify_file(WEIGHTS / name, expected)
        # Invalidate previous startup hashes before replacing private profiles.
        checks = INPUTS / "checks.json"
        if checks.exists():
            checks.replace(INPUTS / "previous-checks.json")
        prepare_weights(items)
        make_checks(items)
        print("Ready. Keep runtime_inputs/ and the synthesized voice profiles private.")


if __name__ == "__main__":
    main()
