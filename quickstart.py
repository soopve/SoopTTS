"""Synthesize speech with SoopTTS. Use bash run.sh --add-voice --help to add a voice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
from soop_languages import add_arguments


ROOT = Path(__file__).resolve().parent
STATE = ROOT / "runtime_inputs"
CHECKS = STATE / "checks.json"
STAMP = STATE / "quickstart.sha256"
PROFILES = ROOT / "experiments/02_prepare/synth/profiles"
SLOTS = ("voice_a", "voice_b")


def run(script, *args):
    subprocess.run([sys.executable, "-B", "-u", script, *args], cwd=ROOT, check=True)


def prompt(message):
    value = input(message + " › ").strip()
    if not value:
        raise ValueError("A value is required. Введіть значення.")
    return value


def voice_inputs(args):
    if CHECKS.is_file() and args.audio is None and args.transcript is None:
        return None
    print("Academic research only. Use a voice with permission.\n"
          "Лише для академічних досліджень. Використовуйте запис з дозволу диктора.")
    audio = args.audio
    if audio is None:
        raw = prompt("Mono WAV path (~6 s) / Шлях до моно WAV (~6 с)")
        if len(raw) > 1 and raw[0] == raw[-1] and raw[0] in "'\"":
            raw = raw[1:-1]
        audio = Path(raw)
    audio = audio.expanduser().resolve(strict=True)
    if not audio.is_file():
        raise ValueError("Choose a WAV file. Виберіть файл WAV.")
    transcript = (args.transcript if args.transcript is not None else
                  prompt("Exact words in the recording / Точний текст запису")).strip()
    if not transcript or "<|" in transcript:
        raise ValueError("Provide a plain transcript. Введіть точний текст запису.")
    with audio.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # A failed first preparation may already have saved one of the two profiles.
    for name in SLOTS:
        meta = PROFILES / (name + ".json")
        if meta.is_file():
            data = json.loads(meta.read_text(encoding="utf-8"))
            if data.get("audio_sha256") == digest and data.get("text") == transcript:
                continue
        if CHECKS.exists() or meta.exists() or (PROFILES / (name + ".safetensors")).exists():
            raise ValueError("Existing voices are protected. Для нового голосу використайте bash run.sh --add-voice --help.")
    return audio, transcript


def verification_key():
    files = [CHECKS, ROOT / "sooptts.py", ROOT / "soop_languages.py", ROOT / "tools/verify.py", ROOT / "requirements.txt"]
    files.extend(PROFILES / (name + ".json") for name in SLOTS)
    for pattern in ("*/*.py", "*/*.cu"):
        files.extend(sorted((ROOT / "experiments").glob(pattern)))
    h = hashlib.sha256()
    for path in files:
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def launch(args, tmp):
    settings = voice_inputs(args)
    if args.input is not None:
        source = args.input.expanduser().resolve(strict=True)
    else:
        text = args.text if args.text is not None else prompt("Text to speak / Текст для озвучення")
        source = tmp / "request.txt"
        source.write_text(text, encoding="utf-8")
    command = ["sooptts.py", "--mode", args.mode, "--voice", args.voice,
               "--input", source, "--run", args.run, "--language", args.language]
    run(*command, "--preflight")
    if not CHECKS.is_file():
        audio, transcript = settings
        ref = tmp / "transcript.txt"
        ref.write_text(transcript, encoding="utf-8")
        print("Preparing your voice in both control slots. Готуємо голос для двох контрольних профілів.",
              flush=True)
        # Keep distinct IDs for the six startup jobs, using the same authorized recording.
        run("tools/prepare.py", "--voice-a", audio, ref, "--voice-b", audio, ref)

    key = verification_key()
    if not STAMP.is_file() or STAMP.read_text(encoding="ascii").strip() != key:
        print("Verifying Live and Batch. Перевіряємо обидва режими.", flush=True)
        run("tools/verify.py")
        if key != verification_key():
            raise ValueError("The setup changed during verification. Повторіть запуск.")
        saved = tmp / "verified"
        saved.write_text(key + "\n", encoding="ascii")
        saved.replace(STAMP)

    # The synthesizer prints the full WAV paths in input order.
    run(*command)
    print("WAV folder / Папка WAV", ROOT / "runs" / args.run)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_arguments(parser)
    parser.add_argument("--audio", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--transcript", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("live", "batch"), default="live")
    parser.add_argument("--voice", default="tetiana", help="tetiana (default), mykyta, or a new local profile ID.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Plain text in the selected language.")
    source.add_argument("--input", type=Path, help="UTF-8 file with one utterance per line.")
    parser.add_argument("--run", default="speech_" + uuid.uuid4().hex[:12], help="Fresh output folder name.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.voice = {"tetiana": "voice_a", "mykyta": "voice_b"}.get(args.voice, args.voice)
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        STATE.mkdir(exist_ok=True)
        with (STATE / "quickstart.lock").open("a") as lock:
            if sys.platform.startswith("linux"):
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with tempfile.TemporaryDirectory(dir=STATE, prefix="quickstart_") as tmp:
                launch(args, Path(tmp))
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "\nStopped. Запуск зупинено.\n")
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"{exc.cmd[3]} failed. Перевірте повідомлення вище та повторіть запуск.\n")
    except BlockingIOError:
        parser.exit(1, "Already running. Уже запущено.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
