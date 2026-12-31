#!/usr/bin/env python3
"""Run the Hungarian Kokoro fine-tune (kikiri-tts / StyleTTS2 recipe).

  python train.py weights      # Kokoro-82M -> work/kokoro_base.pth
  python train.py check        # base weights load into the StyleTTS2 model with no missing keys
  python train.py stage1       # acoustic fine-tune  -> work/logs/first_stage.pth
  python train.py stage2       # prosody + GAN/SLM   -> work/logs/epoch_2nd_000NN.pth
  python train.py smoke        # tiny end-to-end run (stage 1 + 2 + export) into work/smoke

Common options:
  --work DIR    working dir for weights, config and logs (default: finetune_hu/work)
  --data DIR    output of prepare_data.py (default: <work>/data)
  --set K=V     override a config value, dotted keys allowed, repeatable:
                --set batch_size=2 --set loss_params.joint_epoch=2
Stage 1/2 options:
  --gpus N      processes for accelerate (default 1)
  --low-memory  fit batch_size 4 on a 12 GB card
"""
from __future__ import annotations

import argparse
import functools
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
STYLETTS2 = Path(os.environ.get("VENDOR_DIR", HERE / "vendor")) / "kikiri-tts" / "StyleTTS2"
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_PARTS = ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")

# Small enough for a 6 GB GPU and a couple of dozen clips; exercises every code
# path: stage 1, stage 2 before and after joint_epoch, checkpoint saving, export.
SMOKE = {
    "batch_size": 2,
    "max_len": 80,
    "epochs_1st": 1,
    "epochs_2nd": 2,
    "save_freq": 1,
    "log_interval": 1,
    "data_params.num_workers": 0,
    "loss_params.joint_epoch": 1,
    "slmadv_params.min_len": 40,
    "slmadv_params.max_len": 120,
}


def legacy_to_param_key(k: str) -> str:
    """Old weight_norm key (Kokoro release) -> torch.nn.utils.parametrizations key (training code)."""
    if k.endswith(".weight_g"):
        return k[: -len("weight_g")] + "parametrizations.weight.original0"
    if k.endswith(".weight_v"):
        return k[: -len("weight_v")] + "parametrizations.weight.original1"
    return k


# ── config ───────────────────────────────────────────────────────────────────

def set_dotted(cfg: dict, key: str, value) -> None:
    *parents, last = key.split(".")
    for p in parents:
        cfg = cfg.setdefault(p, {})
    cfg[last] = value


def render_config(work: Path, data: Path, overrides: dict, out: Path) -> Path:
    text = (HERE / "config_hu.yml").read_text(encoding="utf-8")
    text = text.replace("{work}", work.as_posix()).replace("{data}", data.as_posix())
    cfg = yaml.safe_load(text)
    for k, v in overrides.items():
        set_dotted(cfg, k, v)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def parse_sets(items: list[str]) -> dict:
    out = {}
    for item in items:
        k, _, v = item.partition("=")
        out[k] = yaml.safe_load(v)
    return out


# ── steps ────────────────────────────────────────────────────────────────────

def cmd_weights(work: Path, force: bool = False) -> Path:
    import torch
    from huggingface_hub import hf_hub_download

    out = work / "kokoro_base.pth"
    if out.exists() and not force:
        print(f"{out} exists")
        return out
    raw = torch.load(hf_hub_download(KOKORO_REPO, "kokoro-v1_0.pth"), map_location="cpu", weights_only=True)
    net = {part: {k.removeprefix("module."): v for k, v in raw[part].items()} for part in KOKORO_PARTS}
    work.mkdir(parents=True, exist_ok=True)
    torch.save({"net": net}, out)
    print(f"Wrote {out}")
    return out


def _styletts2_env():
    """Import StyleTTS2 the way its training scripts do (cwd + sys.path)."""
    os.chdir(STYLETTS2)
    sys.path.insert(0, str(STYLETTS2))
    import torch

    torch.load = functools.partial(torch.load, weights_only=False)  # old .t7/.pth utility files


def cmd_check(config: Path) -> None:
    """Fail unless every Kokoro tensor lands in the StyleTTS2 model.

    StyleTTS2 loads with strict=False, so a key-name mismatch would otherwise
    train silently from random weights.
    """
    _styletts2_env()
    import torch
    from munch import Munch  # noqa: F401  (models.py expects it importable)
    from models import build_model, load_ASR_models, load_F0_models
    from Utils.PLBERT.util import load_plbert
    from utils import recursive_munch
    from text_utils import symbols

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert len(symbols) == 178, f"kokoro_symbols has {len(symbols)} symbols, expected 178"
    model = build_model(
        recursive_munch(cfg["model_params"]),
        load_ASR_models(cfg["ASR_path"], cfg["ASR_config"]),
        load_F0_models(cfg["F0_path"]),
        load_plbert(cfg["PLBERT_dir"]),
    )
    base = torch.load(cfg["pretrained_model"], map_location="cpu")["net"]
    bad = False
    for part in KOKORO_PARTS:
        res = model[part].load_state_dict(base[part], strict=False)
        n = sum(p.numel() for p in model[part].parameters())
        print(f"  {part:13s} {n / 1e6:6.2f}M params  missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        if res.missing_keys or res.unexpected_keys:
            bad = True
            print("    missing:", res.missing_keys[:5], "\n    unexpected:", res.unexpected_keys[:5])
        sd = model[part].state_dict()
        compared = 0
        for k, v in base[part].items():  # loaded values really are Kokoro's
            k = legacy_to_param_key(k)
            if k not in sd:
                continue
            compared += 1
            if not torch.equal(sd[k].cpu(), v):
                bad = True
                print(f"    value mismatch: {k}")
                break
        if compared != len(base[part]):
            bad = True
            print(f"    only {compared}/{len(base[part])} tensors could be compared")
    if bad:
        sys.exit("CHECK FAILED: Kokoro weights do not map onto the StyleTTS2 model")
    print("Check passed: all Kokoro weights load into the training model.")


def prefetch(config: Path) -> None:
    """Download every Hub file the training scripts load, once, before training.

    Training then runs with HF_HUB_OFFLINE=1. Without that, each start asks the
    Hub about WavLM etc.; on a network where those requests hang (seen with a
    broken IPv6 route) every stage waited ~18 minutes before its first step.
    """
    from huggingface_hub import snapshot_download

    wavlm = yaml.safe_load(config.read_text(encoding="utf-8"))["model_params"]["slm"]["model"]
    torch_files = {"allow_patterns": ["*.json", "*.safetensors", "pytorch_model.bin"]}
    for repo, kwargs in ((wavlm, torch_files), (KOKORO_REPO, {"allow_patterns": ["config.json"]})):
        try:
            snapshot_download(repo, local_files_only=True, **kwargs)
        except Exception:
            print(f"Downloading {repo} ...", flush=True)
            snapshot_download(repo, **kwargs)


def run_stage(script: str, config: Path, gpus: int, low_memory: bool = False) -> None:
    prefetch(config)
    cmd = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(gpus),
           "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no",
           str(HERE / "hu_launch.py"), script, "--config_path", str(config)]
    print("+", " ".join(cmd), f"(cwd {STYLETTS2})", flush=True)
    env = {**os.environ,
           "PYTHONUNBUFFERED": "1",  # stream losses into logs / tee as they happen
           "HF_HUB_OFFLINE": "1"}    # everything was fetched by prefetch()
    if low_memory:
        env["HU_LOW_MEMORY"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, cwd=STYLETTS2, check=True, env=env)


def latest(log_dir: Path, pattern: str) -> Path:
    found = sorted(log_dir.glob(pattern))
    if not found:
        sys.exit(f"no {pattern} in {log_dir}")
    return found[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["weights", "check", "stage1", "stage2", "smoke", "config"])
    ap.add_argument("--work", type=Path, default=HERE / "work")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--low-memory", action="store_true",
                    help="fit batch_size 4 on a 12 GB card (decoder checkpointing, bf16 discriminators)")
    ap.add_argument("--force", action="store_true", help="weights: rebuild kokoro_base.pth")
    args = ap.parse_args()

    work = args.work.resolve()
    data = (args.data or work / "data").resolve()
    if not STYLETTS2.exists():
        sys.exit(f"{STYLETTS2} missing: run ./setup.sh first")

    if args.command == "weights":
        cmd_weights(work, args.force)
        return

    if args.command == "smoke":
        smoke = work / "smoke"
        cmd_weights(work)
        overrides = {**SMOKE, "log_dir": (smoke / "logs").as_posix(), **parse_sets(args.sets)}
        config = render_config(work, data, overrides, smoke / "config.yml")
        # check in a child process: it chdirs and imports StyleTTS2 modules
        subprocess.run([sys.executable, __file__, "check", "--work", str(work), "--data", str(data),
                        *sum((["--set", s] for s in args.sets), [])], check=True)
        run_stage("train_first.py", config, args.gpus, args.low_memory)
        run_stage("train_second.py", config, args.gpus, args.low_memory)
        logs = smoke / "logs"
        subprocess.run([sys.executable, str(HERE / "export.py"),
                        "--checkpoint", str(latest(logs, "epoch_2nd_*.pth")),
                        "--style-checkpoint", str(logs / "first_stage.pth"),
                        "--audio-dir", str(next((data / "wavs").iterdir())),
                        "--out", str(smoke / "export"), "--name", "smoke"], check=True)
        print(f"\nSmoke run finished: {smoke}")
        return

    config = render_config(work, data, parse_sets(args.sets), work / "config.yml")
    print(f"Config: {config}")
    if args.command == "check":
        cmd_check(config)
    elif args.command == "stage1":
        run_stage("train_first.py", config, args.gpus, args.low_memory)
    elif args.command == "stage2":
        run_stage("train_second.py", config, args.gpus, args.low_memory)


if __name__ == "__main__":
    main()
