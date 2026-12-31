#!/usr/bin/env python3
"""Build a StyleTTS2/Kokoro training set for Hungarian.

Sources:
  css10  CSS10 Hungarian (KTH/hungarian-single-speaker-tts on the HF Hub,
         ~10 h, one female narrator, CC0). Downloaded shard by shard.
  dir    Your own recordings: a folder of audio files plus an LJSpeech-style
         metadata file with lines "file_name|text" (file name with or
         without extension, relative to the folder).

Several speakers: run once per source with its own --speaker/--speaker-id and
--append, all into the same --out. Each speaker gets its own wavs/<speaker>/
folder, which is also what the voicepack extraction reads.

Output (in --out):
  wavs/<speaker>/*.wav  24 kHz mono 16-bit, silence-trimmed, loudness-normalised
  train_list.txt    "<speaker>/file.wav|phonemes|<speaker-id>"  (StyleTTS2 format)
  val_list.txt
  OOD_texts.txt     out-of-domain Hungarian phoneme strings (used by the SLM loss)
  metadata.jsonl    id, text, phonemes, duration per kept clip
  stats_<speaker>.json

Examples:
  python prepare_data.py css10 --out work/data                    # full set
  python prepare_data.py css10 --out work/data --shards 6 --max-clips 24   # tiny test set
  python prepare_data.py dir --audio-dir rec/ --metadata rec/metadata.csv \
      --speaker hm_imre --speaker-id 1 --append --out work/data
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hu_g2p  # noqa: E402

SR = 24000
CSS10_REPO = "KTH/hungarian-single-speaker-tts"
HERE = Path(__file__).resolve().parent


# ── audio ────────────────────────────────────────────────────────────────────

def process_audio(wave: np.ndarray, sr: int, target_db: float, top_db: float) -> np.ndarray:
    import librosa

    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    wave = wave.astype(np.float32)
    if sr != SR:
        n = round(len(wave) * SR / sr)  # librosa can round up by one sample
        wave = librosa.resample(wave, orig_sr=sr, target_sr=SR, res_type="soxr_hq")[:n]
    wave, _ = librosa.effects.trim(wave, top_db=top_db, frame_length=1024, hop_length=256)
    # Loudness: scale so the RMS of the voiced part hits target_db, then cap peaks.
    frames = librosa.util.frame(np.pad(wave, 512), frame_length=1024, hop_length=256)
    rms = np.sqrt((frames ** 2).mean(axis=0) + 1e-12)
    voiced = rms[rms > rms.max() * 10 ** (-30 / 20)]
    gain = 10 ** (target_db / 20) / (np.sqrt((voiced ** 2).mean()) + 1e-9)
    wave = wave * gain
    peak = np.abs(wave).max()
    if peak > 0.95:
        wave = wave * (0.95 / peak)
    return wave


# ── sources ──────────────────────────────────────────────────────────────────

def iter_css10(shards: list[int] | None, cache_dir: str | None):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(CSS10_REPO, repo_type="dataset")
                   if f.startswith("data/") and f.endswith(".parquet"))
    if shards is not None:
        files = [files[i] for i in shards]
    for name in files:
        print(f"Downloading {name} ...", flush=True)
        path = hf_hub_download(CSS10_REPO, name, repo_type="dataset", cache_dir=cache_dir)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                wave, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
                # "text" is lowercased and has no punctuation; training on it would
                # teach the model to ignore commas, full stops and question marks.
                text = (row.get("original_text") or row.get("text") or "").strip()
                yield Path(row["id"]).stem, text, wave, sr


def iter_dir(audio_dir: Path, metadata: Path):
    for line in metadata.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "|" not in line:
            continue
        name, text = line.split("|", 2)[:2]
        path = audio_dir / name
        if not path.suffix:
            path = next(iter(sorted(audio_dir.glob(name + ".*"))), path)
        if not path.exists():
            print(f"  missing audio: {path}")
            continue
        wave, sr = sf.read(path)
        yield path.stem, text.strip(), wave, sr


# ── main ─────────────────────────────────────────────────────────────────────

def parse_shards(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def build_ood(path: Path, min_length: int) -> list[str]:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    ood = [hu_g2p.phonemize(l) for l in lines]
    ood = [p for p in ood if len(p) >= min_length and not hu_g2p.unknown_symbols(p)]
    # meldataset picks OOD lines with randint(0, n-1), so it needs at least two
    # lines that reach min_length, or the data loader loops forever.
    if len(ood) < 2:
        sys.exit(f"ERROR: fewer than 2 OOD sentences reach {min_length} phonemes in {path}")
    return ood


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["css10", "dir"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", help="css10: shard indices, e.g. '6' or '0-2' (default: all 7)")
    ap.add_argument("--cache-dir", help="css10: HF download cache (default: HF default)")
    ap.add_argument("--audio-dir", type=Path, help="dir: folder with audio files")
    ap.add_argument("--metadata", type=Path, help="dir: 'file|text' lines")
    ap.add_argument("--speaker", default="hf_diana", help="voice name; also the wavs/ subfolder")
    ap.add_argument("--speaker-id", type=int, default=0, help="integer id, unique per speaker")
    ap.add_argument("--append", action="store_true", help="add to the lists already in --out")
    ap.add_argument("--repeat", type=int, default=1,
                    help="list each training clip N times per epoch (balances a small speaker)")
    ap.add_argument("--max-clips", type=int, help="stop after this many kept clips (for tests)")
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--target-db", type=float, default=-20.0, help="RMS level of speech, dBFS")
    ap.add_argument("--top-db", type=float, default=40.0, help="silence trim threshold")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--min-val", type=int, default=1)
    ap.add_argument("--ood", type=Path, default=HERE / "ood_hu.txt")
    ap.add_argument("--ood-min-length", type=int, default=50, help="must match data_params.min_length")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.source == "dir" and not (args.audio_dir and args.metadata):
        ap.error("dir needs --audio-dir and --metadata")

    wav_dir = args.out / "wavs" / args.speaker
    wav_dir.mkdir(parents=True, exist_ok=True)
    clips = (iter_css10(parse_shards(args.shards), args.cache_dir) if args.source == "css10"
             else iter_dir(args.audio_dir, args.metadata))

    kept, dropped = [], {"duration": 0, "empty": 0, "unknown_symbols": 0, "too_long": 0}
    unknown: dict[str, int] = {}
    for cid, text, wave, sr in clips:
        dur = len(wave) / sr
        if not (args.min_dur <= dur <= args.max_dur):
            dropped["duration"] += 1
            continue
        ps = hu_g2p.phonemize(text) if text else ""
        if len(ps) < 5:
            dropped["empty"] += 1
            continue
        bad = hu_g2p.unknown_symbols(ps)
        if bad:
            dropped["unknown_symbols"] += 1
            for c in bad:
                unknown[c] = unknown.get(c, 0) + 1
            continue
        if len(ps) > hu_g2p.MAX_TOKENS:
            dropped["too_long"] += 1
            continue
        audio = process_audio(np.asarray(wave), sr, args.target_db, args.top_db)
        sf.write(wav_dir / f"{cid}.wav", audio, SR, subtype="PCM_16")
        kept.append({"id": f"{args.speaker}/{cid}", "speaker": args.speaker, "speaker_id": args.speaker_id, "text": text, "phonemes": ps, "duration": round(len(audio) / SR, 3)})
        if len(kept) % 200 == 0:
            print(f"  {len(kept)} clips", flush=True)
        if args.max_clips and len(kept) >= args.max_clips:
            break

    if len(kept) < 2:
        sys.exit("ERROR: fewer than 2 usable clips")

    random.Random(args.seed).shuffle(kept)
    n_val = max(args.min_val, int(len(kept) * args.val_ratio))
    val, train = kept[:n_val], kept[n_val:]

    mode = "a" if args.append else "w"

    def write_list(path: Path, rows: list[dict]) -> None:
        with open(path, mode, encoding="utf-8") as f:
            f.writelines(f"{r['id']}.wav|{r['phonemes']}|{r['speaker_id']}\n" for r in rows)

    write_list(args.out / "train_list.txt", train * args.repeat)
    write_list(args.out / "val_list.txt", val)
    ood = build_ood(args.ood, args.ood_min_length)
    (args.out / "OOD_texts.txt").write_text("\n".join(ood) + "\n", encoding="utf-8")
    with open(args.out / "metadata.jsonl", mode, encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "speaker": args.speaker, "speaker_id": args.speaker_id,
        "clips": len(kept), "train": len(train), "repeat": args.repeat, "val": len(val), "ood": len(ood),
        "hours": round(sum(r["duration"] for r in kept) / 3600, 3),
        "dropped": dropped, "unknown_symbols": unknown,
    }
    (args.out / f"stats_{args.speaker}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
