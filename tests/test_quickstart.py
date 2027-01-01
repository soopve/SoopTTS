"""CPU-only checks for first-run setup, resume and voice protection."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quickstart as app


class QuickstartTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state = root / "runtime_inputs"
        profiles = root / "profiles"
        profiles.mkdir()
        for path in (root / "sooptts.py", root / "soop_languages.py", root / "tools/verify.py", root / "requirements.txt"):
            path.parent.mkdir(exist_ok=True)
            path.touch()
        self.enterContext(patch.multiple(app, ROOT=root, STATE=state, PROFILES=profiles,
                                         CHECKS=state / "checks.json", STAMP=state / "quickstart.sha256"))
        self.enterContext(patch.object(app.os, "umask"))
        self.enterContext(patch.dict(app.os.environ))
        self.enterContext(patch.object(app, "run", self.fake_run))
        self.audio = root / "voice sample.wav"
        self.audio.write_bytes(b"placeholder")
        self.calls = []
        self.fail = False

    def fake_run(self, script, *args):
        if script == "sooptts.py":
            self.assertEqual(args[args.index("--language") + 1], getattr(self, "target", "Ukrainian"))
        if "--preflight" in args:
            return
        self.calls.append(script)
        if script == "tools/prepare.py":
            self.assertEqual(args[1:3], args[4:6])
            self.assertEqual(args[1], self.audio.resolve())
            info = {"audio_sha256": hashlib.sha256(self.audio.read_bytes()).hexdigest(),
                    "text": args[2].read_text(encoding="utf-8")}
            for name in app.SLOTS:
                (app.PROFILES / (name + ".json")).write_text(json.dumps(info), encoding="utf-8")
            app.CHECKS.write_text("[]", encoding="utf-8")
        elif script == "tools/verify.py" and self.fail:
            raise subprocess.CalledProcessError(1, ["python", "-B", "-u", script])
        elif script == "sooptts.py":
            self.assertEqual(args[args.index("--input") + 1].read_text(encoding="utf-8"), "Привіт")

    def launch(self, *args):
        with patch.object(sys, "argv", ["quickstart.py", *args]):
            app.main()

    def test_first_use_reuse_and_protection(self):
        with patch("builtins.input", side_effect=[str(self.audio), "Доброго ранку", "Привіт"]):
            self.launch()
        self.assertEqual(self.calls, ["tools/prepare.py", "tools/verify.py", "sooptts.py"])
        self.calls.clear()
        with patch("builtins.input", side_effect=["Привіт"]):
            self.launch("--mode", "batch")
        self.assertEqual(self.calls, ["sooptts.py"])
        with self.assertRaises(SystemExit):
            self.launch("--audio", str(self.audio), "--transcript", "Інший запис", "--text", "Привіт")
        self.assertEqual(self.calls, ["sooptts.py"])
        self.assertFalse(list(app.STATE.glob("quickstart_*")))

    def test_failed_verification_blocks_synthesis_and_retries(self):
        self.fail = True
        with self.assertRaises(SystemExit):
            self.launch("--audio", str(self.audio), "--transcript", "Зразок", "--text", "Привіт")
        self.assertFalse(app.STAMP.exists())
        self.assertNotIn("sooptts.py", self.calls)
        self.assertFalse(list(app.STATE.glob("quickstart_*")))
        self.fail = False
        self.launch("--text", "Привіт")
        self.assertEqual(self.calls, ["tools/prepare.py", "tools/verify.py", "tools/verify.py", "sooptts.py"])

    def test_target_language_reaches_preflight_and_synthesis(self):
        self.target = "Polish"
        self.launch("--audio", str(self.audio), "--transcript", "Доброго ранку",
                    "--text", "Привіт", "--language", "pl")
        self.assertEqual(self.calls, ["tools/prepare.py", "tools/verify.py", "sooptts.py"])


if __name__ == "__main__":
    unittest.main()
