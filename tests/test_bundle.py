"""Exercise the pinned installer offline using tiny stand-ins for all 15 assets."""
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.root / "cache/bundle"
        self.manual = self.root / "manual"
        parts = {key: self.root / "installed" / key for key in bundle.PARTS}
        self.enterContext(patch.multiple(bundle, ROOT=self.root, PARTS=parts))
        self.snapshot = Mock(side_effect=self.download)
        hub = SimpleNamespace(snapshot_download=self.snapshot)
        self.enterContext(patch.dict(sys.modules, {"huggingface_hub": hub}))

        # Validate the actual pinned config and manifest on every call. Replace
        # only the payload bytes and their expected sizes and hashes.
        self.real_assets = bundle.assets
        self.files = {key: key.encode() for key in self.real_assets()}
        self.flat = {key.replace("/", "--"): data for key, data in self.files.items()}
        self.remote = {"config.json": bundle.LOCAL_CONFIG.read_bytes(), **self.flat}
        self.enterContext(patch.object(bundle, "assets", self.tiny_assets))

    def tiny_assets(self, *args, **kwargs):
        keys = self.real_assets(*args, **kwargs)
        return {key: {"size": len(self.files[key]),
                      "sha256": hashlib.sha256(self.files[key]).hexdigest()} for key in keys}

    def download(self, *, local_dir, allow_patterns, **kwargs):
        self.assertEqual(local_dir, self.cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        for name in allow_patterns:
            if name in self.remote:
                (self.cache / name).write_bytes(self.remote[name])
        return str(self.cache)

    def assert_installed(self):
        for name, payload in self.files.items():
            self.assertEqual((self.root / "installed" / name).read_bytes(), payload)

    def test_release_metadata(self):
        self.assertEqual(bundle.MODEL_VERSION, "1.0.0")
        self.assertEqual(bundle.HUB_ID, "SoopVE/SoopTTS-Exact")
        self.assertEqual(bundle.HUB_REVISION, "f5f71ee4f4dc5151d00ca53ae383a38e2c81577c")
        self.assertEqual(bundle.sha(bundle.LOCAL_CONFIG), bundle.CONFIG_SHA256)
        self.assertEqual(bundle.sha(bundle.MANIFEST), bundle.MANIFEST_SHA256)
        real = self.real_assets()
        self.assertEqual(len(real), 15)
        self.assertEqual(sum(v["size"] for v in real.values()), 7_289_722_950)

    def test_one_pinned_snapshot_then_offline_reuse(self):
        bundle.install_weights(None, bundle.HUB_ID)
        self.snapshot.assert_called_once()
        args = self.snapshot.call_args.kwargs
        self.assertEqual(args["repo_id"], bundle.HUB_ID)
        self.assertEqual(args["revision"], bundle.HUB_REVISION)
        self.assertIs(args["token"], False)
        self.assertCountEqual(args["allow_patterns"], ["config.json", *self.flat])
        self.assert_installed()
        with patch.dict(sys.modules, {"huggingface_hub": None}):
            bundle.install_weights(None, bundle.HUB_ID)
        self.snapshot.assert_called_once()
        self.assert_installed()

    def test_partial_cache_skips_config_and_complete_assets(self):
        self.cache.mkdir(parents=True)
        missing = next(iter(self.flat))
        for name, data in self.remote.items():
            if name != missing:
                (self.cache / name).write_bytes(data)
        bundle.install_weights(None, bundle.HUB_ID)
        self.snapshot.assert_called_once()
        self.assertEqual(self.snapshot.call_args.kwargs["allow_patterns"], [missing])
        self.assert_installed()

    def test_download_requires_config(self):
        del self.remote["config.json"]
        with self.assertRaisesRegex(ValueError, "config.json"):
            bundle.install_weights(None, bundle.HUB_ID)
        self.assertFalse((self.root / "installed").exists())

    def test_download_rejects_modified_config(self):
        self.remote["config.json"] += b" "
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bundle.install_weights(None, bundle.HUB_ID)
        self.assertFalse((self.root / "installed").exists())

    def test_legacy_local_export_works_without_hub(self):
        self.manual.mkdir()
        for name, data in self.flat.items():
            (self.manual / name).write_bytes(data)
        with patch.dict(sys.modules, {"huggingface_hub": None}):
            bundle.install_weights(self.manual, bundle.HUB_ID)
        self.snapshot.assert_not_called()
        self.assert_installed()

    def test_bad_local_config_cannot_fall_back_to_legacy(self):
        self.manual.mkdir()
        (self.manual / "config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bundle.install_weights(self.manual, bundle.HUB_ID)
        self.snapshot.assert_not_called()
        self.assertFalse((self.root / "installed").exists())

    def test_manifest_corruption_stops_before_download(self):
        bad = self.root / "manifest.json"
        bad.write_bytes(bundle.MANIFEST.read_bytes() + b" ")
        with patch.object(bundle, "MANIFEST", bad), self.assertRaisesRegex(ValueError, "manifest"):
            bundle.install_weights(None, bundle.HUB_ID)
        self.snapshot.assert_not_called()
        self.assertFalse((self.root / "installed").exists())

    def test_last_weight_bad_hash_prevents_any_installation(self):
        last = next(reversed(self.flat))
        self.remote[last] = b"x" * len(self.remote[last])
        with self.assertRaisesRegex(ValueError, "Invalid model file"):
            bundle.install_weights(None, bundle.HUB_ID)
        self.assertFalse((self.root / "installed").exists())


if __name__ == "__main__":
    unittest.main()
