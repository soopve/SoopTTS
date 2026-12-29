"""Add one authorized reference to an existing SoopTTS Exact setup.

Only the short-lived child performs CUDA work. Existing voice names are immutable.
An identical repeat uses the cached profile without importing PyTorch.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare import (EXP, FILES, INPUTS, REVISION, ROOT, RUNTIME, SYNTH, WEIGHTS,
                     read, reference, sha, verify_file)


def check_profile(path, item):
    info = read(path.with_suffix(".json"))
    if (info["signature"] != "fr3-sdpa-fp32-v1-" + REVISION
            or info["voice"] != item["voice"] or info["audio_sha256"] != item["audio_sha256"]
            or info["text"] != item["text"] or info["size"] != path.stat().st_size
            or info["sha256"] != sha(path)):
        raise ValueError("Profile differs or is invalid. Choose a fresh voice name.")


def add(item):
    name = item["voice"]
    dest = SYNTH / "profiles" / (name + ".safetensors")
    meta = dest.with_suffix(".json")
    if dest.exists() or meta.exists():
        if not (dest.is_file() and meta.is_file()) or dest.is_symlink() or meta.is_symlink():
            raise ValueError("Incomplete or linked profile. Choose a fresh voice name.")
        check_profile(dest, item)
        print(f"Reused {name} without loading an encoder or using CUDA.")
        return

    from bundle import assets, VOICES, paths
    if VOICES.is_dir():
        for asset_name, info in assets().items():
            if asset_name.startswith("voices/"):
                verify_file(paths(asset_name)[0], (info["size"], info["sha256"]))
    else:
        for filename in ("redae/config.json", "redae/model.safetensors", "campp/campplus_voxceleb.bin"):
            verify_file(WEIGHTS / filename, FILES[filename])
    helper = EXP / "02_prepare"
    with tempfile.TemporaryDirectory(prefix="probe_", dir=helper) as tmp:
        stage = Path(tmp)
        env = dict(os.environ, PYTHONPATH=str(RUNTIME), FIRERED02_PROBE=stage.name,
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   TOKENIZERS_PARALLELISM="false")
        env.pop("FIRERED02_ONLY_ADDONS", None)
        if VOICES.is_dir():
            env["FIRERED02_ONLY_ADDONS"] = "1"
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "4")
        subprocess.run([sys.executable, "-B", "-u", str(helper / "extract.py")], check=True,
                       input=json.dumps(dict(kind="profiles", items=[item])), text=True,
                       env=env, cwd=ROOT)
        staged = stage / "profiles" / dest.name
        check_profile(staged, item)
        # Expose metadata last. Never replace an existing profile.
        os.link(staged, dest)
        try:
            os.link(staged.with_suffix(".json"), meta)
        except BaseException:
            dest.unlink()
            raise
    print(f"Added {name}. The voice encoder process has exited.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="New voice ID, up to 64 ASCII letters, digits, dashes or underscores.")
    parser.add_argument("--audio", required=True, type=Path, help="Authorized mono recording, 0.3 to 30 seconds.")
    parser.add_argument("--transcript", required=True, type=Path, help="Matching UTF-8 text file.")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", args.name) or args.name in ("voice_a", "voice_b", "tetiana", "mykyta"):
        parser.error("Choose a valid new ID distinct from the two setup controls.")
    if not __debug__ or not sys.platform.startswith("linux"):
        parser.error("Use Linux with Python assertions enabled.")
    if not ((INPUTS / "checks.json").is_file() and (SYNTH / "profiles").is_dir()
            and (RUNTIME / "fireredtts3").is_dir()):
        parser.error("Run bash run.sh --setup-only first.")
    import fcntl
    os.umask(0o077)
    try:
        with (INPUTS / "setup.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            add(reference(args.name, args.audio, args.transcript))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
