#!/usr/bin/env python3
"""Turn a stage 2 checkpoint into files the stock `kokoro` package can use.

  python export.py --checkpoint work/logs/epoch_2nd_00004.pth \
                   --style-checkpoint work/logs/first_stage.pth \
                   --audio-dir work/data/wavs/hf_diana --out work/export --name hf_diana

Writes into --out:
  kokoro_hu.pth         weights in the same layout as hexgrad's kokoro-v1_0.pth
  <name>.pt             voicepack [510, 1, 256]
  samples/<name>/*.wav  Hungarian test sentences rendered with stock kokoro.KModel

The training code uses torch's new weight_norm parametrizations; stock kokoro
(0.9.x) uses the old API and loads with strict=False, so unconverted keys are
skipped silently and the audio comes out garbled. This script renames them back
and then verifies every tensor really lands in a stock KModel.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hu_g2p  # noqa: E402

KIKIRI = Path(os.environ.get("VENDOR_DIR", HERE / "vendor")) / "kikiri-tts"
KOKORO_REPO = "hexgrad/Kokoro-82M"
PARTS = ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")



def param_to_legacy_key(k: str) -> str:
    k = k.replace(".parametrizations.weight.original0", ".weight_g")
    return k.replace(".parametrizations.weight.original1", ".weight_v")


def convert(checkpoint: Path, out: Path) -> dict:
    net = torch.load(checkpoint, map_location="cpu", weights_only=False)["net"]
    weights = {}
    for part in PARTS:
        sd = {param_to_legacy_key(k.removeprefix("module.")): v.float().contiguous() for k, v in net[part].items()}
        weights[part] = {"module." + k: v for k, v in sd.items()}  # same layout as kokoro-v1_0.pth
    torch.save(weights, out)
    print(f"Wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")
    return weights


def verify(weights: dict, path: Path):
    """Require the official file's exact layout, and an exact load of every tensor.

    Stock KModel has some InstanceNorm affine parameters that the official
    kokoro-v1_0.pth does not contain either; they stay at weight=1, bias=0 for the
    official model too, so matching the official key set is the right target.
    """
    from huggingface_hub import hf_hub_download
    from kokoro import KModel

    official = torch.load(hf_hub_download(KOKORO_REPO, "kokoro-v1_0.pth"), map_location="cpu", weights_only=True)
    model = KModel(repo_id=KOKORO_REPO, model=str(path)).eval()
    for part in PARTS:
        if set(weights[part]) != set(official[part]):
            diff = sorted(set(weights[part]) ^ set(official[part]))
            sys.exit(f"VERIFY FAILED ({part}): keys differ from kokoro-v1_0.pth, e.g. {diff[:5]}")
        actual = getattr(model, part).state_dict()
        for k, v in weights[part].items():
            k = k.removeprefix("module.")
            if k not in actual or not torch.equal(actual[k], v):
                sys.exit(f"VERIFY FAILED ({part}): {k} did not load into kokoro.KModel")
            if actual[k].shape != official[part]["module." + k].shape:
                sys.exit(f"VERIFY FAILED ({part}): {k} has the wrong shape")
    print("Verified: same layout as kokoro-v1_0.pth, every tensor loads into stock kokoro.KModel")
    return model


def extract_voicepack(checkpoint: Path, style_checkpoint: Path | None, audio_dir: Path, out: Path, device: str) -> None:
    cmd = [sys.executable, str(KIKIRI / "scripts" / "extract_voicepack.py"), "--model", str(checkpoint),
           "--audio-dir", str(audio_dir), "--output", str(out), "--device", device]
    if style_checkpoint:
        cmd += ["--style-encoder-model", str(style_checkpoint)]
    subprocess.run(cmd, check=True)


def synthesize(model, voice: torch.Tensor, sentences: list[str], out_dir: Path, speed: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(sentences, 1):
        ps = hu_g2p.phonemize(text)[: hu_g2p.MAX_TOKENS]
        with torch.no_grad():
            audio = model(ps, voice[len(ps) - 1], speed).cpu().numpy()
        if not np.isfinite(audio).all():
            sys.exit(f"non-finite audio for sentence {i}")
        sf.write(out_dir / f"{i:02d}.wav", audio, 24000)
        rms = float(np.sqrt((audio ** 2).mean()))
        print(f"  {i:02d}.wav  {len(audio) / 24000:5.2f}s  rms={rms:.3f}  {text}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="stage 2 checkpoint (epoch_2nd_*.pth)")
    ap.add_argument("--style-checkpoint", type=Path,
                    help="stage 1 checkpoint for the timbre half of the voicepack (recommended: first_stage.pth)")
    ap.add_argument("--audio-dir", type=Path, required=True, help="the speaker's wavs, e.g. work/data/wavs/hf_diana")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="hf_diana", help="voicepack name")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--sentences", type=Path, help="text file, one sentence per line (default: built-in set)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    weights_path = args.out / "kokoro_hu.pth"
    weights = convert(args.checkpoint, weights_path)
    model = verify(weights, weights_path)

    voice_path = args.out / f"{args.name}.pt"
    extract_voicepack(args.checkpoint, args.style_checkpoint, args.audio_dir, voice_path, args.device)
    voice = torch.load(voice_path, weights_only=True)
    assert tuple(voice.shape) == (510, 1, 256), voice.shape

    sentences = hu_g2p.TEST_SENTENCES
    if args.sentences:
        sentences = [l.strip() for l in args.sentences.read_text(encoding="utf-8").splitlines() if l.strip()]
    synthesize(model, voice, sentences, args.out / "samples" / args.name, args.speed)
    print(f"\nDone: {args.out}")


if __name__ == "__main__":
    main()
