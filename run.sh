#!/usr/bin/env bash
# SoopTTS Exact. Linux x86-64, Python 3.12, NVIDIA RTX 3090.
set -euo pipefail
umask 077
caller=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
base=$PWD
fail() { printf 'SoopTTS: %s\n' "$*" >&2; exit 1; }
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE FIRERED02_PROBE FIRERED02_ONLY_ADDONS
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
cli_python=python3.12
command -v "$cli_python" >/dev/null || cli_python=python3
if [[ ${1:-} == "--update" ]]; then
    shift
    # --target is relative to the caller, even when run.sh lives elsewhere.
    exec "$cli_python" -I -B tools/update.py --caller "$caller" "$@"
fi
if [[ ${1:-} == "--help" || ${1:-} == "-h" ]]; then
    echo "bash run.sh --update [--check | --target OLD_FOLDER]  (ZIP installs)"
    echo "bash run.sh [--setup-only | --verify | --add-voice --help | --list-languages] or bash run.sh [--language uk|en|...] [--voice tetiana|mykyta|ID] [--text TEXT | --input FILE] [--mode live|batch]"
    exec "$cli_python" -B quickstart.py --help
fi
# Reject invalid requests before installing packages or fetching model files.
case ${1:-} in
    --setup-only|--verify|--add-voice) ;;
    *)
        for option in "$@"; do
            case $option in
                --list-languages|--help|-h) exec "$cli_python" -B quickstart.py "$@" ;;
            esac
        done
        "$cli_python" -B -c 'from quickstart import build_parser; build_parser().parse_args()' "$@"
        ;;
esac
[[ $(uname -sm) == "Linux x86_64" ]] || fail "This build requires Linux x86-64."
for cmd in python3.12 git cc nvidia-smi flock; do
    command -v "$cmd" >/dev/null || fail "Missing $cmd. See the prerequisites in README.md."
done
if gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader); then
    grep -Fx "NVIDIA GeForce RTX 3090" <<< "$gpu_names" >/dev/null ||
        fail "This Exact build requires an NVIDIA GeForce RTX 3090."
else
    gpu_names=""
    echo "nvidia-smi unavailable. Checking the selected RTX 3090 through PyTorch CUDA." >&2
fi
export TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$base/cache/xdg" PIP_CACHE_DIR="$base/cache/pip" HF_HOME="$base/cache/huggingface"
export TRITON_CACHE_DIR="$base/cache/triton" CUDA_CACHE_PATH="$base/cache/cuda" TORCH_HOME="$base/cache/torch"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR="$base/cache/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH"
exec 9>cache/launch.lock
flock -n 9 || fail "Another launcher is active. Wait for it to finish."
headers="$base/cache/headers/usr/include"
if [[ ! -f "$(python3.12 -c 'import sysconfig; print(sysconfig.get_path("include"))')/Python.h" ]]; then
    if [[ ! -f "$headers/python3.12/Python.h" ]]; then
        command -v apt-get >/dev/null && command -v dpkg-deb >/dev/null ||
            fail "Install Python 3.12 development headers for your distribution."
        echo "Getting matching Python headers locally. No system install."
        mkdir -p cache/headers
        (cd cache/headers && apt-get download libpython3.12-dev && dpkg-deb -x ./libpython3.12-dev_*.deb .) ||
            fail "Install python3.12-dev or refresh your apt metadata."
    fi
    export CPATH="$headers/python3.12:$headers:$headers/x86_64-linux-gnu${CPATH:+:$CPATH}"
fi
py="$base/.venv/bin/python"
if [[ ! -x "$py" ]]; then
    python3.12 -m venv --without-pip .venv
fi
"$py" -c 'import sys; sys.exit(sys.version_info[:2] != (3,12) or sys.prefix == sys.base_prefix)' ||
    fail "Use a project-local Python 3.12 virtual environment."
export PATH="$base/.venv/bin:$PATH"
if ! "$py" -m pip --version >/dev/null 2>&1; then
    "$py" - <<'PY'
from pathlib import Path
import hashlib, os, subprocess, sys, urllib.request
name = 'pip-26.3.1-py3-none-any.whl'
url = 'https://files.pythonhosted.org/packages/81/58/267b69da183283de67d6f1567dca30b7725f556a5a96451a096e426097e4/' + name
wheel = Path("cache", name)
with urllib.request.urlopen(url, timeout=90) as response:
    data = response.read()
if hashlib.sha256(data).hexdigest() != "5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb":
    raise RuntimeError("pip wheel checksum mismatch")
wheel.write_bytes(data)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--ignore-installed", str(wheel)],
               env=dict(os.environ, PYTHONPATH=str(wheel.resolve())), check=True)
PY
fi
marker=$(sha256sum requirements.txt run.sh | sha256sum | cut -d' ' -f1)
if [[ ! -f .venv/soop.ready || $(cat .venv/soop.ready) != "$marker" ]]; then
    echo "Installing pinned Python and NVIDIA packages in .venv ..."
    install=("$py" -m pip install --only-binary=:all: --retries 5 --timeout 120 --disable-pip-version-check)
    "${install[@]}" --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1+cu130 torchaudio==2.9.1+cu130
    "${install[@]}" -r requirements.txt
    "$py" -m pip check
    "$py" -c 'import torch, torchaudio, triton, transformers, soundfile'
fi
if [[ -z "$gpu_names" || ! -f .venv/soop.ready || $(cat .venv/soop.ready) != "$marker" ]]; then
    "$py" - <<'PY'
import torch
if torch.__version__ != "2.9.1+cu130" or not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3090":
    raise SystemExit("Select the RTX 3090 and a compatible CUDA 13 driver.")
PY
    printf '%s\n' "$marker" > .venv/soop.ready
fi
commit=7a1f3a7282ff184cc1c7f070556baaf5f08b5216
if [[ ! -e upstream ]]; then
    echo "Getting the original FireRedTTS3 sources ..."
    temp=$(mktemp -d cache/upstream.XXXXXXXX)
    git clone --quiet --no-checkout https://github.com/FireRedTeam/FireRedTTS3.git "$temp"
    git -C "$temp" checkout --quiet --detach "$commit"
    mv -T "$temp" upstream
fi
[[ $(git -C upstream rev-parse HEAD) == "$commit" ]] || fail "Unexpected upstream revision. See README.md."
if [[ ! -f runtime_inputs/checks.json ]]; then
    mirror=${SOOPTTS_REPO:-$("$py" tools/bundle.py --show-repo)}
    if [[ ${SOOPTTS_FROM_SOURCE:-0} == 1 ]]; then
        mirror=""
    fi
    if [[ -n ${SOOPTTS_BUNDLE_DIR:-} ]]; then
        "$py" tools/bundle.py --local "$SOOPTTS_BUNDLE_DIR"
    elif [[ -n "$mirror" ]]; then
        echo "Downloading and verifying SoopTTS Exact with voice cloning (6.79 GiB) ..."
        "$py" tools/bundle.py --repo "$mirror"
    else
        if ! "$py" tools/fetch_weights.py --check-only 2>/dev/null; then
            echo "Downloading and verifying the eight pinned FireRedTTS3-Base files (12.3 GB). This may take several minutes."
            "$py" tools/fetch_weights.py
        fi
        "$py" tools/bundle.py --from-source
    fi
fi
if [[ ${1:-} == --setup-only ]]; then
    echo "Model and voices installed. Run bash run.sh to verify and speak."
    exit
fi
if [[ ${1:-} == --add-voice ]]; then
    shift
    exec "$py" tools/add_voice.py "$@"
fi
if [[ ${1:-} == --verify ]]; then
    exec "$py" tools/verify.py
fi
export HF_HUB_DISABLE_PROGRESS_BARS=1
exec "$py" -B quickstart.py "$@"
