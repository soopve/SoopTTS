"""SoopTTS Exact Live and Batch for FireRedTTS3-Base. One owner thread per instance."""
import argparse
from pathlib import Path
import re
import sys
from threading import Lock, get_ident

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from soop_languages import DEFAULT_LANGUAGE, add_arguments, resolve_language
VOICES = ("voice_a", "voice_b")
MODES = {"live": "Live", "batch": "Batch"}
WIDTH = 6
_BUILD_LOCK = Lock()


def _load_live():
    path = str(HERE.parent / "28_reuse")
    if path not in sys.path:
        sys.path.insert(0, path)
    from combined28 import load_combined28
    return load_combined28()


def _validate(voice, text, seed, language=DEFAULT_LANGUAGE):
    if not isinstance(voice, str) or not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", voice):
        raise ValueError("Некоректна назва голосу.")
    if voice not in VOICES:
        folder = ROOT / "experiments/02_prepare/synth/profiles"
        if not all((folder / (voice + ext)).is_file() for ext in (".json", ".safetensors")):
            raise ValueError("Немає такого профілю. Спочатку додайте голос через tools/add_voice.py.")
    if not isinstance(text, str) or not text.strip() or "<|" in text:
        raise ValueError("Потрібен непорожній текст без службових токенів.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed має бути цілим числом від 0 до 4294967295.")
    return voice, text, seed, resolve_language(language)


class Synthesizer:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("Виберіть режим live або batch.")
        self.model_name = MODES[mode]
        if not __debug__:
            raise RuntimeError("Перевірки бітів потребують запуску Python без -O.")
        # Keep --help, argument validation and reading a relative input path GPU-free.
        import fast16  # Set up shared QKV dependencies before importing pipe16.
        import pipe16 as p
        self.mode = mode
        self._p = p
        self._thread = get_ident()
        self._stream = p.torch.cuda.current_stream()
        self._failed = False
        # The Live builder temporarily replaces two functions while capturing
        # the CUDA graph. Keep Batch initialization outside that window.
        with _BUILD_LOCK:
            self._build(mode)

    def _build(self, mode):
        p = self._p
        if mode == "live":
            self.runner = _load_live()
        else:
            with p.torch.inference_mode():
                path = str(HERE.parent / "25_batch")
                if path not in sys.path:
                    sys.path.insert(0, path)
                from batch25 import init_batch25
                init_batch25(self)

    def _batch_group(self, jobs):
        # First access to an added voice may copy its cached tensors to the GPU.
        # Finish enqueuing these copies before any worker stream reads them.
        for name in dict.fromkeys(job[0] for job in jobs):
            self._lanes[0].r.model.profile(name)
        lanes = self._lanes[:len(jobs)]
        for index, (lane, job) in enumerate(zip(lanes, jobs, strict=True)):
            lane.stream.wait_stream(self._stream)
            lane.current = lane.job((index, *job))
        active = lanes
        while active:
            active = [lane for lane in active if lane.step()]
        outputs = []
        for index, (lane, job) in enumerate(zip(lanes, jobs, strict=True)):
            lane.finished.synchronize()
            slot, wave, tensors, _ = lane.result
            if index != slot or not self._p.torch.isfinite(wave).all().item():
                raise RuntimeError("Batch повернув некоректну репліку.")
            if job in self._known:
                self._p.check(self._known[job], wave, tensors)
            wave.record_stream(self._stream)
            outputs.append((wave, 24000))
            lane.result = lane.current = None
        return outputs

    def speak(self, voice, text, seed=1234, *, language=DEFAULT_LANGUAGE):
        """Return (FP32 CUDA waveform, sample rate) for one complete utterance."""
        return self.speak_many([(voice, text, seed, language)])[0]

    def speak_many(self, items):
        """Ordered (voice, text, seed[, language]) jobs. Omitted languages use Ukrainian."""
        jobs = [_validate(*item) for item in items]
        torch = self._p.torch
        if self._failed or get_ident() != self._thread or torch.cuda.current_stream() != self._stream:
            raise RuntimeError("Використовуйте справний екземпляр у потоці, де його створено.")
        with torch.inference_mode():
            try:
                if self.mode == "live":
                    return [self.runner.speak(v, t, seed=s, language=lang) for v, t, s, lang in jobs]
                output = []
                for i in range(0, len(jobs), WIDTH):
                    output.extend(self._batch_group(jobs[i:i+WIDTH]))
                return output
            except BaseException:
                self._failed = True
                raise


def load(mode="live"):
    """Build one model. Batch checks six known utterances on initialization."""
    return Synthesizer(mode)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=f"SoopTTS Exact by Vasyl Sup · FireRedTTS3-Base · {MODES['live']} / {MODES['batch']}. WAV, 24 kHz.",
        add_help=False)
    add_arguments(parser)
    parser.add_argument("-h", "--help", action="help", help="Показати довідку.")
    parser.add_argument("--mode", choices=MODES, default="live",
                        help="live (типово) обробляє репліки по черзі, batch обробляє до шести незалежних реплік одночасно.")
    parser.add_argument("--voice", required=True, help="Назва голосу. Можна вказати voice_a, voice_b або доданий локально профіль.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Одна репліка.")
    source.add_argument("--input", type=Path, help="Текстовий файл UTF-8. Кожен непорожній рядок є окремою реплікою.")
    parser.add_argument("--run", required=True, help="Назва нового каталогу в runs. До 64 латинських літер, цифр, дефісів або підкреслень.")
    parser.add_argument("--seed", type=int, default=1234, help="Початкове число для кожної репліки (типово 1234).")
    parser.add_argument("--preflight", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", args.run):
        parser.error("Некоректна назва запуску.")
    try:
        lines = [args.text] if args.input is None else [
            t for t in args.input.read_text(encoding="utf-8-sig").splitlines() if t.strip()]
        if not lines:
            raise ValueError("У файлі немає реплік.")
        jobs = [_validate(args.voice, t, args.seed, args.language) for t in lines]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    dest = ROOT/"runs"/args.run
    if dest.exists():
        parser.error("Такий запуск уже існує. Виберіть інше значення --run.")
    if args.preflight:
        return
    synth = load(args.mode)
    from pipe16 import audio, digest, sha, write
    dest.mkdir(parents=True, exist_ok=False)
    assert synth.model_name == MODES[args.mode]
    meta = dict(edition="SoopTTS Exact", model=synth.model_name, mode=args.mode, seed=args.seed, voice=args.voice,
                language=args.language, sample_rate=24000, cfg=2, steps=10, files=[])
    size = WIDTH if args.mode == "batch" else 1
    for start in range(0, len(jobs), size):
        group = jobs[start:start+size]
        outputs = synth.speak_many(group)
        for i, ((voice, text, _, lang), (y, sr)) in enumerate(zip(group, outputs, strict=True), start+1):
            path = dest/f"{i:04d}_{voice}.wav"
            audio(y, path)
            meta["files"].append(dict(file=path.name, text=text, language=lang, samples=y.numel(),
                                      fp32_sha256=digest(y), sha256=sha(path)))
            print(f"{path}  {y.numel()/sr:.2f} с", flush=True)
    write(dest/"manifest.json", meta)


if __name__ == "__main__":
    main()
