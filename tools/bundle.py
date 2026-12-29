"""Install the verified SoopTTS Exact weights, two profiles and reference hashes."""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from prepare import (COMPACT, EXP, INPUTS, ROOT, SYNTH, WEIGHTS, FILES, REVISION,
                     read, sha, verify_file, stage_sdpa, run, RUNTIME)

# Download only the verified release, even when the public model card changes.
HUB_ID = "SoopVE/SoopTTS-Exact"
HUB_REVISION = "be2779cf55532fbaae6be7690e4d45b4e97abd0d"
MANIFEST = Path(__file__).with_name("assets.json")
VOICES = EXP / "02_prepare/addons/voices"
EXAMPLES = ROOT / "examples/profiles"
PARTS = {"compact_core": COMPACT, "synth": SYNTH, "voices": VOICES}


def assets():
    if sha(MANIFEST) != "4a884224b9314490bf8ff5fd3619f0e12475edd1dd6c365579bf3b59fe303c48":
        raise ValueError("Unexpected SoopTTS Exact manifest")
    return read(MANIFEST)["files"]


def paths(name):
    group, rest = name.split("/", 1)
    return PARTS[group] / rest, name.replace("/", "--")


def install_weights(source, repo_id):
    if source is None:
        from huggingface_hub import snapshot_download
        official = repo_id == HUB_ID
        source = Path(snapshot_download(
            repo_id=repo_id, revision=HUB_REVISION if official else None,
            token=False if official else None,
            allow_patterns=[paths(n)[1] for n in assets()],
            local_dir=ROOT / "cache/bundle",
        ))
    files = []
    for key, values in assets().items():
        dest, flat = paths(key)
        src = source / flat
        if not src.is_file():
            src = source / key
        if not src.is_file() or src.stat().st_size != values["size"] or sha(src) != values["sha256"]:
            raise ValueError(f"Invalid model file {flat}. Check the selected SoopTTS Exact bundle.")
        if dest.exists():
            if dest.is_symlink() or sha(dest) != values["sha256"]:
                raise FileExistsError(f"Existing weights differ at {dest}. Use a clean checkout.")
            continue
        files.append((src, dest))
    for src, dest in files:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Reuse disk space for a local cache, even after cache eviction.
        if src.is_relative_to(ROOT / "cache") and not src.is_symlink():
            try:
                os.link(src, dest)
                continue
            except OSError:
                pass
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / dest.name
            shutil.copyfile(src, staged)
            staged.replace(dest)
    print("Verified the synthesis and voice preparation weights.", flush=True)


def build_from_original():
    for name, expected in FILES.items():
        verify_file(WEIGHTS / name, expected)
    if not COMPACT.exists():
        run("02_prepare/export.py")
        run("02_prepare/extract.py", {"kind": "table", "steps": 10})
        run("03_precision/precision.py")
        run("03_precision/pack.py")
        run("08_dit/pack8.py")
    for name, expected in assets().items():
        if name.startswith("voices/"):
            continue
        dest, _ = paths(name)
        if name in ("synth/model.json", "synth/tables/time_10_cfg2rows.json", "compact_core/codec.json"):
            if read(dest)["signature"] != "fr3-sdpa-fp32-v1-" + REVISION:
                raise ValueError(f"Invalid build metadata in {name}")
        elif name == "compact_core/model.safetensors":
            # Safetensors metadata key order can change when packing locally.
            # The packer checks every reconstructed tensor, then records its hash.
            if sha(dest) != read(COMPACT / "codec.json")["sha256"]:
                raise ValueError("Local compact core changed after packing")
        elif sha(dest) != expected["sha256"]:
            raise ValueError(f"Unexpected weights after building {name}")


def add_examples():
    dest = SYNTH / "profiles"
    dest.mkdir(exist_ok=True, parents=True)
    pairs = [(EXAMPLES / (voice + suffix), dest / (voice + suffix))
             for voice in ("voice_a", "voice_b") for suffix in (".json", ".safetensors")]
    pairs.append((EXAMPLES / "checks.json", INPUTS / "checks.json"))
    for src, path in pairs:
        if path.exists() and (path.is_symlink() or sha(src) != sha(path)):
            raise FileExistsError("Existing voice data differs. Use a fresh checkout.")
    for src, path in pairs:
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                staged = Path(folder) / path.name
                shutil.copyfile(src, staged)
                staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--local", type=Path, help="Directory containing verified Exact assets")
    options.add_argument("--repo", help="Hugging Face model repository for verified Exact assets")
    options.add_argument("--from-source", action="store_true", help="Rebuild from the original Base assets")
    parser.add_argument("--show-repo", action="store_true")
    args = parser.parse_args()
    if args.show_repo:
        print(HUB_ID)
        return
    if not __debug__ or sys.platform != "linux":
        parser.error("Use Linux with Python assertions enabled.")
    if not (args.local or args.repo or HUB_ID or args.from_source):
        parser.error("Choose --repo, --local or --from-source.")
    import fcntl
    os.umask(0o077)
    INPUTS.mkdir(exist_ok=True)
    with (INPUTS / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage_sdpa()
        os.environ.update(PYTHONPATH=str(RUNTIME), TOKENIZERS_PARALLELISM="false")
        if args.from_source:
            build_from_original()
        else:
            install_weights(args.local, args.repo or HUB_ID)
        add_examples()
    print("Ready to verify Tetiana and Mykyta against full Base controls.")


if __name__ == "__main__":
    main()
