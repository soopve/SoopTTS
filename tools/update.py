"""Explicit, dependency-free updates for official SoopTTS ZIP installations."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = "soopve/SoopTTS"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
MAX_SIZE = 32 * 1024 * 1024
PROFILE_DIR = "experiments/02_prepare/synth/profiles"
EXAMPLES = "examples/profiles/"
PROFILES = {EXAMPLES + name + suffix: f"{PROFILE_DIR}/{name}{suffix}"
            for name in ("voice_a", "voice_b") for suffix in (".json", ".safetensors")}
PROFILES[EXAMPLES + "checks.json"] = "runtime_inputs/checks.json"
BUNDLE = ("tools/assets.json", "tools/model_config.json")
REQUIRED = {"run.sh", "sooptts.py", *PROFILES, *BUNDLE}
HEX = re.compile("[a-f0-9]{64}")
SOURCES = re.compile(
    r"(?:[a-zA-Z0-9_-]+\.(?:py|sh|md|uk\.md|cff|txt)|\.gitignore|\.gitattributes|LICENSE|NOTICE|VERSION"
    r"|(?:tools|tests|benchmarks|examples)/[a-zA-Z0-9_.-]+\.(?:py|md|json|txt)"
    r"|experiments/[0-9]{2}_[a-zA-Z0-9_]+/[a-zA-Z0-9_-]+\.(?:py|cu))"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(version):
    require(isinstance(version, str) and re.fullmatch(r"(?:0|[1-9]\d{0,5})(?:\.(?:0|[1-9]\d{0,5})){2}", version),
            f"Invalid release version: {version!r}")
    return tuple(map(int, version.split(".")))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe(root, name):
    """No following links through parent directories, including the live profiles."""
    path = root
    for part in name.split("/"):
        require(part not in ("", ".", "..") and "\\" not in part and ":" not in part,
                f"Invalid path: {name}")
        path = path / part
        require(not path.is_symlink(), f"Refusing symbolic link: {path}")
    return path


def contents(root, name):
    path = safe(root, name)
    require(path.is_file() and path.stat().st_size <= MAX_SIZE, f"Missing or invalid file: {name}")
    return path.read_bytes()


def decode_manifest(raw, *, legacy=False):
    data = json.loads(raw)
    version, files = data["version"], data["files"]
    number(version)
    require(isinstance(files, dict) and REQUIRED <= files.keys(), "Incomplete SoopTTS package.")
    if not legacy:
        require({"tools/update.py","VERSION"} <= files.keys(), "Missing updater or VERSION.")
    for name, digest in files.items():
        require((name in PROFILES or SOURCES.fullmatch(name)) and HEX.fullmatch(digest),
                f"Invalid release entry: {name}")
    return version, files


def inventory(root):
    legacy = not safe(root, "RELEASE.json").exists() and not safe(root, "VERSION").exists()
    location = ROOT if legacy else root
    manifest = "tools/release-v1.0.0.json" if legacy else "RELEASE.json"
    raw = contents(location, manifest)
    version, files = decode_manifest(raw, legacy=legacy)
    if not legacy:
        files[manifest] = sha(raw)
        require(contents(root, "VERSION").decode().strip() == version, "VERSION differs from RELEASE.json.")
    for name, digest in files.items():
        require(sha(contents(root, name)) == digest, f"Local changes in {name}. Update stopped.")
    return version, files


def read_package(archive, expected):
    require(archive.stat().st_size <= MAX_SIZE, "ZIP too large.")
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        require(len(entries) < 2000 and sum(i.file_size for i in entries) <= MAX_SIZE, "ZIP limits exceeded.")
        payload = {}
        for entry in entries:
            name = entry.filename.removeprefix("SoopTTS/")
            require(name != entry.filename and name not in payload and
                    (name in PROFILES or name == "RELEASE.json" or SOURCES.fullmatch(name)) and
                    stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG),
                    f"Unexpected ZIP entry: {entry.filename}")
            payload[name] = z.read(entry)
    version, files = decode_manifest(payload["RELEASE.json"])
    require(version == expected == payload["VERSION"].decode().strip(), "Wrong ZIP version.")
    require(files.keys() | {"RELEASE.json"} == payload.keys(), "ZIP differs from RELEASE.json.")
    for name, digest in files.items():
        require(sha(payload[name]) == digest, f"ZIP checksum mismatch: {name}")
    for voice in ("voice_a", "voice_b"):
        key = EXAMPLES + voice
        meta, data = json.loads(payload[key + ".json"]), payload[key + ".safetensors"]
        require(meta["voice"] == voice and meta["size"] == len(data) and meta["sha256"] == sha(data),
                f"Invalid voice profile: {voice}")
    return payload


def save(root, name, data, mode):
    dest = safe(root, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    dest.chmod(mode)
    return dest


def apply_changes(root, previous, payload):
    """Stage and back up before writing. Keep a private copy of replaced files."""
    changes = sorted((name for name in previous.keys() | payload.keys()
                      if name not in previous or name not in payload or previous[name] != sha(payload[name])),
                     key=lambda name: (name in ("VERSION", "RELEASE.json"), name))
    for name in changes:
        path = safe(root, name)
        require(name in previous or not path.exists(), f"File already exists: {name}")
    backups = safe(root, "cache/updates")
    backups.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="before-", dir=backups))
    with tempfile.TemporaryDirectory(dir=backups) as tmp:
        stage = Path(tmp)
        for name in changes:
            if name in previous:
                original = safe(root, name)
                raw = contents(root, name)
                require(sha(raw) == previous[name], f"File changed during update: {name}")
                save(backup, name, raw, original.stat().st_mode & 0o777)
            if name in payload:
                save(stage, name, payload[name], 0o755 if name == "run.sh" else 0o644)
        added = [k for k in changes if k not in previous]
        (backup / "added-files.json").write_text(json.dumps(added, indent=2), encoding="utf-8")
        print(f"Backup: {backup}", flush=True)
        done = []
        try:
            for name in changes:
                dest = safe(root, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if name in previous:
                    require(sha(contents(root, name)) == previous[name], f"File changed: {name}")
                else:
                    require(not dest.exists(), f"New file appeared: {name}")
                if name in payload:
                    os.replace(stage / name, dest)
                else:
                    dest.unlink()
                done.append(name)
            for name in changes:
                if name in payload:
                    require(contents(root, name) == payload[name], f"Write failed: {name}")
        except BaseException:
            for name in reversed(done):
                dest = safe(root, name)
                if name in previous:
                    original = backup / name
                    save(stage, name, original.read_bytes(), original.stat().st_mode & 0o777)
                    os.replace(stage / name, dest)
                else:
                    dest.unlink(missing_ok=True)
            raise
    return backup


def install(root, archive, expected_version):
    """Use a verified archive. Only stock runtime copies may be replaced."""
    require(root.is_dir() and not root.is_symlink(), "Invalid installation directory.")
    require(not (root/".git").exists() and not (root/".git").is_symlink(),
            "Git checkout detected. Use Git for code updates or install the release ZIP separately.")
    current, previous = inventory(root)
    require(number(current) < number(expected_version), "Update must be a newer release.")
    payload = read_package(archive, expected_version)
    require(all(previous[k] == sha(payload[k]) for k in BUNDLE),
            "Different model bundle. Follow the release instructions for a separate installation.")
    if any(safe(root, name).exists() for name in PROFILES.values()):
        for src, name in PROFILES.items():
            require(sha(contents(root, name)) == previous[src],
                    f"Modified standard voice or controls: {name}. Use a separate installation.")
            previous[name] = previous[src]
            payload[name] = payload[src]
    return apply_changes(root, previous, payload)


def fetch(url, limit):
    req = urllib.request.Request(url, headers={"User-Agent": "SoopTTS-Updater", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=30) as r:
        require(r.geturl().startswith("https://"), "Expected an HTTPS response.")
        data = r.read(limit + 1)
    require(len(data) <= limit, "Response too large.")
    return data


def latest():
    release = json.loads(fetch(API, 2 * 1024 * 1024))
    tag = release["tag_name"]
    require(not release["draft"] and not release["prerelease"] and tag.startswith("v"),
            "Expected a stable SoopTTS release.")
    number(tag[1:])
    return tag[1:], release["assets"]


def download(dest, version, assets):
    name = f"SoopTTS-Exact-v{version}.zip"
    candidates = [a for a in assets if a["name"] == name]
    require(len(candidates) == 1, f"No unique release asset named {name}.")
    item = candidates[0]
    url = f"https://github.com/{REPO}/releases/download/v{version}/{name}"
    digest = item.get("digest") or ""
    require(item["browser_download_url"] == url and item["state"] == "uploaded"
            and 0 < item["size"] <= MAX_SIZE and re.fullmatch("sha256:[0-9a-f]{64}", digest),
            "Unexpected release URL, size, state or missing GitHub SHA-256.")
    raw = fetch(url, MAX_SIZE)
    require(len(raw) == item["size"] and digest == "sha256:" + sha(raw), "Release ZIP checksum mismatch.")
    dest.write_bytes(raw)


def lock_installation(root, stack):
    import fcntl
    for key in ("cache/launch.lock", "runtime_inputs/quickstart.lock", "runtime_inputs/setup.lock"):
        path = safe(root, key)
        if key.startswith("runtime_inputs/") and not path.parent.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = stack.enter_context(path.open("a"))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("SoopTTS is busy. Please wait and retry.") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bash run.sh --update", description=__doc__)
    parser.add_argument("--caller", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Report versions without installing.")
    group.add_argument("--target", type=Path, help="Upgrade an older ZIP folder using this extracted release offline.")
    args = parser.parse_args(argv)
    os.umask(0o077)
    current = contents(ROOT, "VERSION").decode().strip()
    number(current)
    local = args.target is not None
    if local:
        root = (args.caller / args.target).absolute()
        require(root.is_dir() and not root.is_symlink(), "Expected an existing SoopTTS directory.")
        root = root.resolve()
        require(not ROOT.is_relative_to(root) and not root.is_relative_to(ROOT),
                "Use two separate, non-nested folders.")
        version, files = inventory(ROOT)
    else:
        root = ROOT
        version, assets = latest()
        print(f"Installed: {current} | GitHub latest: {version}")
        if number(version) <= number(current):
            print("No newer stable release. Nothing changed.")
            return
        if args.check:
            print("Update available. Run bash run.sh --update to install.")
            return
    require(sys.platform == "linux", "Installation requires Linux.")
    require(not (root / ".git").exists(), "Git checkout. Use Git or a separate ZIP installation.")
    # Reject the wrong --target before opening locks or creating a cache in it.
    old, _ = inventory(root)
    require(number(old) < number(version), "No upgrade. The destination must have an older version.")
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        path = Path(temp) / "release.zip"
        if local:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                for key, digest in files.items():
                    raw = contents(ROOT, key)
                    require(sha(raw) == digest, f"Source changed during update: {key}")
                    z.writestr("SoopTTS/" + key, raw)
        else:
            download(path, version, assets)
        lock_installation(root, stack)
        install(root, path, version)
    print(f"Updated SoopTTS {old} -> {version} in {root}. Run bash run.sh --verify there.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, AttributeError, zipfile.BadZipFile,
            urllib.error.URLError) as exc:
        sys.exit(f"SoopTTS update failed: {exc}")
