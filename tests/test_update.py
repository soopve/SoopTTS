"""Offline ZIP upgrades using local fixtures. No model, network or GPU needed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import update as u


PROFILES = "experiments/02_prepare/synth/profiles"
CHECKS = "runtime_inputs/checks.json"
OLD, NEW = "1.1.0", "1.2.0"
REJECTED = (ValueError, OSError, RuntimeError)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def package(version, **extra):
    files = {"run.sh": b"#!/bin/bash\n", "tools/update.py": b"# updater\n",
             "VERSION": (version + "\n").encode(), "sooptts.py": version.encode(),
             "README.uk.md": "# Голоси\n".encode(), "UPDATE.uk.md": "# Оновлення\n".encode(),
             "tools/assets.json": b"{}", "tools/model_config.json": b"{}",
             "examples/profiles/checks.json": json.dumps([version]).encode()}
    for voice, data in [("voice_a", b"Tetiana"), ("voice_b", version.encode())]:
        prefix = "examples/profiles/" + voice
        files[prefix + ".safetensors"] = data
        files[prefix + ".json"] = json.dumps(
            dict(voice=voice, sha256=hashlib.sha256(data).hexdigest(), size=len(data))).encode()
    if version == NEW:
        files["tools/new.py"] = b"# new file\n"
    files.update(extra)
    sums = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["RELEASE.json"] = json.dumps(dict(version=version, files=sums)).encode()
    return files


def installed(files):
    return {CHECKS if k.endswith("/checks.json") else f"{PROFILES}/{Path(k).name}": v
            for k, v in files.items() if k.startswith("examples/profiles/")}


class UpdateTests(unittest.TestCase):
    def setUp(self):
        parent = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = parent / "SoopTTS"
        self.archive = parent / f"SoopTTS-Exact-v{NEW}.zip"
        self.private = {f"{PROFILES}/reader.safetensors": b"custom voice",
                        f"{PROFILES}/reader.json": b"{}", "runs/test/result.wav": b"audio",
                        "experiments/08_dit/compact_core/model.safetensors": b"weights",
                        "cache/downloads/local.bin": b"cached", ".venv/extra": b"environment"}
        old = package(OLD)
        for key, data in {**old, **installed(old), **self.private}.items():
            put(self.root / key, data)
        self.new = package(NEW)
        self.write_zip()

    def write_zip(self):
        with zipfile.ZipFile(self.archive, "w") as z:
            for key, data in self.new.items():
                z.writestr("SoopTTS/" + key, data)

    def assert_contents(self, expected):
        for path, data in expected.items():
            self.assertEqual((self.root / path).read_bytes(), data, path)

    def assert_rejected(self, requested=NEW):
        before = {path.relative_to(self.root): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        with self.assertRaises(REJECTED):
            u.install(self.root, self.archive, requested)
        self.assert_contents(before)
        if Path("tools/new.py") not in before:
            self.assertFalse((self.root / "tools/new.py").exists())

    def test_upgrades_code_and_both_copies_of_profiles_preserving_local_data(self):
        u.install(self.root, self.archive, NEW)
        self.assert_contents({**self.new, **installed(self.new), **self.private})

    def test_before_first_run(self):
        self.root = self.root.parent / "unconfigured"
        for key, data in package(OLD).items():
            put(self.root / key, data)
        u.install(self.root, self.archive, NEW)
        self.assert_contents(self.new)
        for key in installed(self.new):
            self.assertFalse((self.root / key).exists())

    def test_rejects_release_claiming_user_data(self):
        self.new = package(NEW, **{"runs/foreign.wav": b"invalid"})
        self.write_zip()
        self.assert_rejected()
        self.assertFalse((self.root / "runs/foreign.wav").exists())

    def test_incompatible_weights(self):
        self.new = package(NEW, **{"tools/assets.json": b'{"changed":true}'})
        self.write_zip()
        self.assert_rejected()

    def test_refuses_git_checkout(self):
        (self.root / ".git").mkdir()
        self.assert_rejected()

    def test_preserves_customized_stock_slot(self):
        put(self.root / PROFILES / "voice_b.safetensors", b"private recording")
        self.assert_rejected()

    def test_preserves_custom_controls(self):
        put(self.root / CHECKS, b"[]")
        self.assert_rejected()

    def test_preserves_modified_code(self):
        put(self.root / "sooptts.py", b"# local edits")
        self.assert_rejected()

    def test_missing_code(self):
        (self.root / "sooptts.py").unlink()
        self.assert_rejected()
        self.assertFalse((self.root / "sooptts.py").exists())

    def test_new_file_collision(self):
        put(self.root / "tools/new.py", b"# personal helper")
        self.assert_rejected()

    def test_corrupt_incoming_file(self):
        self.new["sooptts.py"] += b"extra"
        self.write_zip()
        self.assert_rejected()

    def test_version_mismatch(self):
        self.assert_rejected("1.2.1")

    def test_escaping_archive_entry(self):
        with zipfile.ZipFile(self.archive, "a") as z:
            z.writestr("SoopTTS/../escape.txt", b"outside")
        self.assert_rejected()
        self.assertFalse((self.root.parent / "escape.txt").exists())

    def test_link_to_identical_external_file(self):
        external = self.root.parent / "external.py"
        target = self.root / "sooptts.py"
        target.rename(external)
        try:
            target.symlink_to(external)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink unavailable")
        self.assert_rejected()
        self.assertTrue(target.is_symlink())
        self.assertEqual(external.read_bytes(), package(OLD)["sooptts.py"])

    def test_failed_replacement_rolls_back(self):
        replace = os.replace
        writes = []
        targets = {self.root / key for key in {**self.new, **installed(self.new)}}

        def fail_once(src, dst, *args, **kwargs):
            if Path(dst) in targets:
                writes.append(dst)
                if len(writes) == 3:
                    raise OSError("simulated failure on the third file")
            return replace(src, dst, *args, **kwargs)

        with patch.object(u.os, "replace", fail_once):
            self.assert_rejected()
        self.assertGreaterEqual(len(writes), 3)


if __name__ == "__main__":
    unittest.main()
