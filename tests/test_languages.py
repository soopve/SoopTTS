"""Offline interface and token formatting checks. No GPU, models or network needed."""
import json
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sooptts
import modes16
from soop_languages import LANGUAGES, DIALECTS, resolve_language, speech_input


class LanguageTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual((len(LANGUAGES), len(DIALECTS)), (24, 21))
        self.assertEqual(len(set(sooptts.SUPPORTED_LANGUAGES)), 45)
        for code, name in LANGUAGES.items():
            self.assertEqual(resolve_language(code.upper()), name)
        for name in sooptts.SUPPORTED_LANGUAGES:
            self.assertEqual(resolve_language(" " + name.lower().replace("_", "-") + " "), name)
            text = speech_input(name, "Зразок.  ", "Hello!")
            self.assertEqual(text, f"<|{name}|><|sot|>Зразок. Hello!<|eot|>")
        self.assertEqual(resolve_language("zh-shaanxi"), "ZH_Shaanxi")
        self.assertEqual(resolve_language("zh-shanxi"), "ZH_Shanxi")

    def test_default_matches_historical_input(self):
        for name in ("voice_a", "voice_b"):
            meta = json.loads((ROOT / "examples/profiles" / (name + ".json")).read_text("utf8"))
            text = "  Добрий день! "
            job = modes16._validate(name, text, 1234)
            prompt = meta["text"].rstrip() + " "
            self.assertEqual(speech_input(job[3], meta["text"], text),
                             f"<|Ukrainian|><|sot|>{prompt}{text}<|eot|>")

    def test_invalid(self):
        for name in ("uk-UA", "", "auto", "English|><|eot", "<|Russian|>", "xxx", None, 5):
            with self.assertRaises(ValueError):
                modes16._validate("voice_a", "hello", 8, name)
        for p, t in [("<|eot|>", "hello"), ("ok", "<|English|>")]:
            with self.assertRaises(ValueError):
                speech_input("uk", p, t)

    def stub(self, mode):
        obj = object.__new__(modes16.Synthesizer)
        obj._thread, obj._failed, obj._stream, obj.mode = get_ident(), False, object(), mode
        obj._p = SimpleNamespace(torch=SimpleNamespace(inference_mode=nullcontext,
                                cuda=SimpleNamespace(current_stream=lambda: obj._stream)))
        obj.runner = Mock()
        obj.runner.speak.side_effect = lambda v, t, seed, language: (v, t, seed, language)
        obj._batch_group = Mock(side_effect=lambda jobs: list(jobs))
        return obj

    def test_mixed_jobs_order_and_bad_last_job(self):
        jobs = [("voice_a", "Hello!", 42, "en"), ("voice_b", "Вітаю!", 42),
                ("voice_a", "你好！", 0, "ZH_Wu")] * 3
        expected = [(*job[:3], lang) for job, lang in zip(jobs, ["English", "Ukrainian", "ZH_Wu"]*3)]
        for mode in ("live", "batch"):
            obj = self.stub(mode)
            with self.assertRaises(ValueError):
                obj.speak_many(jobs + [("voice_a", "Invalid", 0, "ZZ")])
            obj.runner.speak.assert_not_called()
            obj._batch_group.assert_not_called()
            self.assertFalse(obj._failed)
            self.assertEqual(obj.speak_many(jobs), expected)
            self.assertEqual(obj.speak("voice_a", "Hello!", 42, language="en"), expected[0])
            self.assertEqual(obj.speak("voice_b", "Вітаю!", 42), expected[1])

    def test_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"text.txt"
            path.write_text("Hello!\nA second line.", encoding="utf-8-sig")
            base = [sys.executable, "-B", str(ROOT/"sooptts.py"), "--preflight", "--run", "test_lang",
                    "--voice", "voice_a", "--input", str(path)]
            for lang in ("de", "English", "ZH_Sichuan", "xx"):
                p = subprocess.run(base + ["--lang", lang], cwd=tmp, capture_output=True)
                self.assertEqual(p.returncode, 2 if lang == "xx" else 0, p.stderr)
            for script in ("sooptts.py", "quickstart.py"):
                p = subprocess.run([sys.executable, "-B", str(ROOT/script), "--list-languages"],
                                   cwd=tmp, check=True, capture_output=True)
                for value in sooptts.SUPPORTED_LANGUAGES:
                    self.assertIn(value.encode(), p.stdout)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(modes16, "ROOT", Path(tmp)):
            wave = Mock()
            wave.numel.return_value = 24000
            instance = Mock(model_name="Batch")
            instance.speak_many.return_value = [(wave, 24000)]
            pipe = Mock()
            with patch.object(modes16, "load", return_value=instance), patch.dict(sys.modules, pipe16=pipe):
                modes16.main(["--run","test","--voice","voice_a","--language","es","--text","Hola","--mode","batch"])
            instance.speak_many.assert_called_once_with([("voice_a", "Hola", 1234, "Spanish")])
            meta = pipe.write.call_args.args[1]
            self.assertEqual(meta["language"], "Spanish")
            self.assertEqual(meta["files"][0]["language"], "Spanish")

if __name__ == "__main__":
    unittest.main()
