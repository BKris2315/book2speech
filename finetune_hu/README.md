# Hungarian fine-tune for Kokoro-82M

Teaches Kokoro-82M to speak Hungarian by fine-tuning it on Hungarian speech.
It uses the [kikiri-tts](https://github.com/semidark/kikiri-tts) recipe (patched
StyleTTS2 training code), which has already been used for German, Polish,
Indonesian and Hebrew. The result loads in the stock `kokoro` package that
Book2Speech already uses: no forked inference code.

| File | What it does |
|---|---|
| `setup.sh` | Clones kikiri-tts and its two submodules at pinned commits into `vendor/`, installs Python deps |
| `prepare_data.py` | Builds the training set: 24 kHz clips, phonemes, train/val lists |
| `hu_g2p.py` | Hungarian text → Kokoro phonemes (espeak-ng `hu`). Training and inference must both use it |
| `ood_hu.txt` | Out-of-domain Hungarian sentences for the SLM loss |
| `config_hu.yml` | StyleTTS2 training config (template: `train.py` fills in the paths) |
| `train.py` | `weights`, `check`, `stage1`, `stage2`, `smoke` |
| `hu_launch.py` | Runs the StyleTTS2 scripts with Hungarian TensorBoard previews and a batch-size-1 fix, without editing `vendor/` |
| `low_memory.py` | Decoder checkpointing used by `train.py --low-memory` |
| `run_12gb.sh` | Whole run on a 12 GB card: stage 1, stage 2, exports for each voice |
| `export.py` | Checkpoint → `kokoro_hu.pth` + voicepack + test sentences, verified against stock `kokoro` |

`vendor/` and `work/` are git-ignored.

## Running on a server

Requirements: an NVIDIA GPU with 12 GB (see [12 GB cards](#12-gb-cards)) or
more (24 GB is comfortable), and
`espeak-ng`, `libsndfile1`, `git` and a C compiler from the system.
The pinned upstream code expects Python 3.10–3.12.

```bash
cd finetune_hu
python -m venv .venv && . .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128   # match the driver
./setup.sh

# 1. Data: all of CSS10 Hungarian (7 shards, ~2.5 GB download, ~10 h of audio)
python prepare_data.py css10 --out work/data

# 2. Base weights + sanity check (fails loudly if any Kokoro tensor does not load)
python train.py weights
python train.py check

# 3. Recommended: a short smoke run on the real machine (minutes on a big GPU).
#    It runs on whatever is in work/data, so point it at a tiny copy:
python prepare_data.py css10 --out work/tiny --shards 6 --max-clips 24
python train.py smoke --data work/tiny

# 4. Train
python train.py stage1                       # -> work/logs/first_stage.pth
python train.py stage2                       # -> work/logs/epoch_2nd_000NN.pth
tensorboard --logdir work/logs/tensorboard   # listen to the audio tab while it trains

# 5. Export the best stage 2 epoch (listen first: stage 2 often overfits after epoch 4–5)
python export.py --checkpoint work/logs/epoch_2nd_00004.pth \
    --style-checkpoint work/logs/first_stage.pth \
    --audio-dir work/data/wavs/hf_diana --out work/export --name hf_diana
```

To change config values without editing files, use `--set`, for example
`python train.py stage2 --set batch_size=2 --set epochs_2nd=6`.

### Memory and time

- Without `--low-memory`, stage 1 at `batch_size: 4`, `max_len: 200` runs out of
  memory on a 12 GB card (batch 2 peaks at 9.2 GB). Stage 2 needs more, because
  it also runs WavLM for the SLM loss.
- Reported times for a 10–20 h dataset: stage 1 takes about 2–4 h on an A100. A 16 GB
  consumer card needs about a day for both stages.
- Measured checkpoint sizes: stage 1 epochs and `first_stage.pth` are 1.7 GB
  each, stage 2 epochs 1.0 GB, the exported `kokoro_hu.pth` 312 MB. With
  `save_freq: 1` and 10 + 10 epochs that is about 30 GB. Use `--set save_freq=2`,
  or delete stage 1 `epoch_1st_*.pth` files once `first_stage.pth` exists.
- A 6 GB card is not enough: stage 1 only runs at `batch_size=1`, and stage 2
  runs out of memory once the GAN/SLM losses start.

### 12 GB cards

`--low-memory` recomputes the decoder in the backward pass and runs the
discriminators and WavLM in bf16. In a seeded 40-step stage 1 comparison at
batch 2 the losses matched normal mode closely and peak memory fell from 9.2 to
5.3 GB. Peaks on an RTX 3060, measured on the longest clips (10.5-11 s):

| Stage | Settings | Peak |
|---|---|---|
| 1 | batch 4, `max_len` 200 | 8.5 GB |
| 2, GAN/SLM phase | batch 4, `max_len` 150 | 9.8 GB |
| 2, GAN/SLM phase | batch 3, `max_len` 200 | 10.3 GB |
| 2, GAN/SLM phase | batch 4, `max_len` 200 | out of memory |

Keep clips at 11 s or less (`prepare_data.py --max-dur 11`). `GPU=1
./run_12gb.sh` runs everything with these settings.

### What healthy training looks like

From the kikiri-tts guide:

- Stage 1 Mel loss starts around 0.8–1.5 and should go below 0.4. NaN means a
  broken symbol mapping (`train.py check` guards against the weight side of this).
- Stage 2 Mel loss should **start near 0.4**. If it starts at 7 or more, the
  stage 1 weights did not load.
- Gen/Disc/SLM losses switch on at `joint_epoch` (3) and should stay stable,
  roughly 2–4.

## Data

**CSS10 Hungarian** (`KTH/hungarian-single-speaker-tts`): about 10 h of *Egri
csillagok* read by one female narrator (Diana Majlinger), CC0. Clean studio-like
audiobook audio at 22.05 kHz. This is the main dataset. It gives **one female
voice**, named `hf_diana` here (Kokoro naming: language, gender, name).

The recipe author recommends 20 h or more; 10 h is below that, but the Hebrew
fine-tune got intelligible speech from 4 h.

The script reads the `original_text` column. The `text` column has the same words
but no punctuation or capitals, so a model trained on it cannot learn pauses and
questions.

**A male voice: `hm_imre`.** The
[OHF-Voice datasets](https://github.com/OHF-Voice/voice-datasets) (CC0, recorded
for TTS) have three Hungarian speakers with about 1,150 clips each, 1.4-1.5 h
after trimming: `imre` (male), `anna` and `berta` (female). Download
`hu_HU-<name>.zip` from the v1.0.0 release, convert the clips to WAV and write a
`metadata.csv`. `--repeat 2` lists each training clip twice per epoch, so a small
speaker is not drowned out by CSS10:

```bash
python prepare_data.py dir --audio-dir raw/imre --metadata raw/imre/metadata.csv \
    --speaker hm_imre --speaker-id 1 --repeat 2 --max-dur 11 --append --out work/data
```

**Other voices.** Record or collect at least an hour or two of one speaker, then
append it with its own name and id:

```bash
python prepare_data.py dir --audio-dir rec/imre --metadata rec/imre/metadata.csv \
    --speaker hm_imre --speaker-id 1 --append --out work/data
```

`metadata.csv` holds `file_name|text` lines. The text must match the audio
exactly. Then build one voicepack per speaker with `export.py --audio-dir
work/data/wavs/<speaker> --name <speaker>`.

**FLEURS Hungarian** (`google/fleurs`, config `hu_hu`, CC BY 4.0;
`shunyalabs/hungarian-speech-dataset` is an unlabelled re-upload of it with no
stated license). About 13.7 h of crowd-sourced read Wikipedia sentences from
several speakers, 16 kHz, gender label but no speaker id. Not recommended for
the main voice: 16 kHz audio teaches the 24 kHz model a muffled top end, and
mixing many unlabelled speakers under one id blurs the voice. It could become
a male voice only after speaker clustering, and would still sound band-limited.

## Smoke test

`python train.py smoke --data work/tiny` runs the whole chain with tiny
settings (batch 2, 1 + 2 epochs, `joint_epoch: 1` so both halves of stage 2
run), writes everything under `work/smoke`, then exports. Delete `work/smoke`
afterwards: it holds about 4 GB of checkpoints.

The output audio of a smoke run is noise-level quality by design; the point is
that every step runs and produces files of the right shape.

## Using the result in Book2Speech

```python
import torch
from kokoro import KModel
import hu_g2p

model = KModel(repo_id="hexgrad/Kokoro-82M", model="work/export/kokoro_hu.pth").eval()
voice = torch.load("work/export/hf_diana.pt", weights_only=True)
ps = hu_g2p.phonemize("Jó napot kívánok!")
audio = model(ps, voice[len(ps) - 1], 1.0)   # 24 kHz float tensor
```

`KPipeline` is not needed (and has no Hungarian G2P). Long text must be split
into sentences of at most 510 phonemes before calling the model.
