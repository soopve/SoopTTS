"""Exercise the actual release selection and offline installer without any external requests."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import update as u
from test_update import package, installed, put, OLD, NEW


class UpdateCLI(unittest.TestCase):
    def setUp(self):
        self.parent = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.parent / "SoopTTS old"
        self.new = self.parent / "SoopTTS next"
        for path, tag in ((self.root, OLD), (self.new, NEW)):
            files = package(tag)
            for key, data in {**files, **installed(files)}.items():
                put(path / key, data)
        self.enterContext(patch.object(u, "ROOT", self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.fetch = self.enterContext(patch.object(u, "fetch"))
        self.archive = io.BytesIO()
        with zipfile.ZipFile(self.archive, "w") as z:
            for k, v in package(NEW).items():
                z.writestr("SoopTTS/" + k, v)
        self.data = self.archive.getvalue()
        self.name = f"SoopTTS-Exact-v{NEW}.zip"
        self.url = f"https://github.com/soopve/SoopTTS/releases/download/v{NEW}/{self.name}"
        self.asset = dict(name=self.name, browser_download_url=self.url, size=len(self.data),
                          digest="sha256:" + hashlib.sha256(self.data).hexdigest(), state="uploaded")

    def github(self, version=NEW, **kw):
        meta = dict(tag_name="v"+version, assets=[self.asset], draft=False, prerelease=False)
        meta.update(kw)
        self.fetch.side_effect = [json.dumps(meta).encode(), self.data]

    def test_release_selection(self):
        self.github()
        u.main(["--check"])
        self.assertEqual(self.fetch.call_count, 1)
        self.assertFalse((self.root/"cache").exists())
        self.assertEqual(u.inventory(self.root)[0], OLD)

    def test_no_automatic_downgrade(self):
        for version in ("1.0.0", OLD):
            self.github(version)
            u.main([])
            self.assertEqual(u.inventory(self.root)[0], OLD)

    def test_ignores_prereleases_and_invalid_tags(self):
        for args in (dict(prerelease=True), dict(draft=True), dict(tag_name="v1.2.0-rc1")):
            self.github(**args)
            with self.assertRaises(ValueError):
                u.main(["--check"])

    def test_rejects_corrupt_download_or_unexpected_location(self):
        for key, value in (("digest", None), ("digest", "sha256:" + "0"*64),
                           ("size", 3), ("browser_download_url", "https://example.org/file")):
            with patch.dict(self.asset, {key:value}):
                self.github()
                with self.assertRaises(ValueError):
                    u.download(self.parent/"bad.zip", NEW, u.latest()[1])
                self.assertFalse((self.parent/"bad.zip").exists())

    @unittest.skipUnless(sys.platform=="linux", "ZIP installation uses Linux flock")
    def test_upgrade_from_latest_asset(self):
        self.github()
        u.main([])
        self.assertEqual(self.fetch.call_args_list[-1].args[0], self.url)
        self.assertEqual(u.inventory(self.root)[0], NEW)

    @unittest.skipUnless(sys.platform=="linux", "ZIP installation uses Linux flock")
    def test_target_uses_local_release_and_respects_lock(self):
        import fcntl
        with patch.object(u, "ROOT", self.new):
            args = ["--caller", str(self.parent), "--target", self.root.name]
            with (self.root/"runtime_inputs/quickstart.lock").open("w") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                with self.assertRaisesRegex(RuntimeError,"busy"):
                    u.main(args)
            self.assertEqual(u.inventory(self.root)[0], OLD)
            u.main(args)
            self.fetch.assert_not_called()
            self.assertEqual(u.inventory(self.root)[0], NEW)

    @unittest.skipUnless(sys.platform=="linux", "Bash launcher")
    def test_launcher_routes_help_before_bootstrap(self):
        result = subprocess.run(["bash",str(ROOT/"run.sh"),"--update","--help"],
                                cwd=self.parent,capture_output=True,check=True)
        self.assertIn(b"--target", result.stdout)

    def test_release_paths(self):
        v, _ = u.decode_manifest(u.contents(ROOT, "tools/release-v1.0.0.json"), legacy=True)
        self.assertEqual(v,"1.0.0")
        for name in ("README.uk.md", "UPDATE.uk.md", "VERSION", "tools/update.py"):
            self.assertRegex(name, u.SOURCES)


if __name__ == "__main__":
    unittest.main()
