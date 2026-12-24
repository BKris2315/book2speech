#!/usr/bin/env bash
# Fetch the training code (kikiri-tts + its patched StyleTTS2 and kokoro forks)
# at pinned commits into finetune_hu/vendor/, and install the Python deps.
#
#   ./setup.sh            # clone + pip install into the active Python env
#   ./setup.sh --no-pip   # clone only
#
# System packages needed first: espeak-ng, libsndfile1, a C compiler (for
# monotonic_align), and a PyTorch build that matches your CUDA driver.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="${VENDOR_DIR:-$HERE/vendor}"

KIKIRI_URL=https://github.com/semidark/kikiri-tts.git
KIKIRI_REV=a12d0410e89841e6f3c09958ae5c072f90ae1d49     # 2026-11-06
STYLETTS2_REV=b1956da84bf4a6ccc88f2440078024f1c4bfec7d  # submodule pin of that commit
KOKORO_REV=b96fef95e6a746495f92443fac7c688f90fc57fc     # submodule pin of that commit
MONO_ALIGN="git+https://github.com/resemble-ai/monotonic_align.git@c6e5e6cb19882164027eb6e35118e841eed9298e"

REPO="$VENDOR/kikiri-tts"
# On filesystems that report another owner (NTFS/exFAT mounts, some shared
# volumes) git refuses to work in the clone. Trust exactly these three repos,
# for this script's git calls only (child git processes inherit -c settings).
g() { git -c safe.directory="$REPO" -c safe.directory="$REPO/StyleTTS2" -c safe.directory="$REPO/kokoro" "$@"; }

mkdir -p "$VENDOR"
if [ ! -d "$REPO/.git" ]; then
    g clone --no-checkout "$KIKIRI_URL" "$REPO"
fi
cd "$REPO"
g -c advice.detachedHead=false checkout -q "$KIKIRI_REV"
g submodule update --init --recursive
[ "$(g -C StyleTTS2 rev-parse HEAD)" = "$STYLETTS2_REV" ] || { echo "StyleTTS2 is not at the pinned commit"; exit 1; }
[ "$(g -C kokoro rev-parse HEAD)" = "$KOKORO_REV" ] || { echo "kokoro is not at the pinned commit"; exit 1; }
for f in Utils/ASR/epoch_00080.pth Utils/JDC/bst.t7 Utils/PLBERT/step_1000000.t7; do
    [ -s "StyleTTS2/$f" ] || { echo "missing StyleTTS2/$f"; exit 1; }
done
echo "Training code ready in $VENDOR/kikiri-tts"

if [ "${1:-}" != "--no-pip" ]; then
    python -m pip install -r "$HERE/requirements.txt"
    python -m pip install --no-build-isolation "$MONO_ALIGN"
fi
command -v espeak-ng >/dev/null || python -c "import espeakng_loader" 2>/dev/null \
    || echo "WARNING: espeak-ng not found (apt-get install espeak-ng)"
