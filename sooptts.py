"""SoopTTS CLI and Python entry point for a prepared local checkout."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "experiments/16_bandwidth")]
from modes16 import load, main
from soop_languages import SUPPORTED_LANGUAGES, resolve_language

__all__ = ["load", "SUPPORTED_LANGUAGES", "resolve_language"]

if __name__ == "__main__":
    os.umask(0o077)
    main()
