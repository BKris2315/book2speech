#!/usr/bin/env bash
# Full training run on one 12 GB card: stage 1, stage 2, then export every stage 2
# epoch from the GAN phase for each voice, so the best one can be picked by ear.
#
#   GPU=1 ./run_12gb.sh                       # GPU index as shown by nvidia-smi
#   VOICES="hf_diana hm_imre" GPU=1 ./run_12gb.sh
#
# Expects work/data (prepare_data.py) and an active venv. Progress: work/run.log
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-0}"
VOICES="${VOICES:-hf_diana hm_imre}"
EPOCHS_1ST="${EPOCHS_1ST:-8}"
EPOCHS_2ND="${EPOCHS_2ND:-8}"
log() { echo "[$(date '+%F %T')] $*"; }

[ -e work/logs/first_stage.pth ] && { echo "work/logs already holds a run: move it away first"; exit 1; }
python train.py weights
log "STAGE1 start"
python train.py stage1 --low-memory --set epochs_1st="$EPOCHS_1ST" --set save_freq=2
log "STAGE2 start"
# Stage 2 needs more memory once the GAN/SLM losses start: shorter crops.
python train.py stage2 --low-memory --set epochs_2nd="$EPOCHS_2ND" --set max_len=150
for ckpt in $(ls work/logs/epoch_2nd_*.pth | tail -n +4); do
    name=$(basename "$ckpt" .pth)
    for v in $VOICES; do
        log "EXPORT $name $v"
        python export.py --checkpoint "$ckpt" --style-checkpoint work/logs/first_stage.pth \
            --audio-dir "work/data/wavs/$v" --out "work/export/$name" --name "$v"
    done
done
log "ALL DONE"
