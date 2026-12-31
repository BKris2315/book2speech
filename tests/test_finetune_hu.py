"""Pure-logic helpers of the Hungarian Kokoro fine-tune in finetune_hu/ (no GPU, network, vendor/ or data)."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml

FINETUNE = Path(__file__).resolve().parent.parent / "finetune_hu"
sys.path.insert(0, str(FINETUNE))  # Not a package: its scripts import each other by bare name.

import export  # noqa: E402
import hu_g2p  # noqa: E402
import prepare_data  # noqa: E402
import train  # noqa: E402

SR = 24000


def sine(seconds, rate, amplitude=0.5, freq=220.0):
    t = np.arange(int(round(seconds * rate))) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def rms_db(wave):
    return 20 * np.log10(np.sqrt((wave.astype(np.float64) ** 2).mean()))


class WeightNormKeyTests(unittest.TestCase):
    CASES = [
        ("decoder.generator.ups.0.weight_g", "decoder.generator.ups.0.parametrizations.weight.original0"),
        ("decoder.generator.ups.0.weight_v", "decoder.generator.ups.0.parametrizations.weight.original1"),
        ("module.predictor.F0.1.conv1.weight_g", "module.predictor.F0.1.conv1.parametrizations.weight.original0"),
        ("text_encoder.cnn.0.0.weight_v", "text_encoder.cnn.0.0.parametrizations.weight.original1"),
    ]
    UNCHANGED = [
        "decoder.generator.ups.0.weight",
        "decoder.generator.ups.0.bias",
        "bert.embeddings.word_embeddings.weight",
        "predictor.weight_gain",  # Only an exact ".weight_g" suffix is weight_norm.
        "predictor.lstm.weight_ih_l0",
    ]

    def test_legacy_to_param(self):
        for legacy, param in self.CASES:
            with self.subTest(legacy):
                self.assertEqual(train.legacy_to_param_key(legacy), param)

    def test_other_keys_unchanged(self):
        for key in self.UNCHANGED:
            with self.subTest(key):
                self.assertEqual(train.legacy_to_param_key(key), key)
                self.assertEqual(export.param_to_legacy_key(key), key)

    def test_param_to_legacy(self):
        for legacy, param in self.CASES:
            with self.subTest(param):
                self.assertEqual(export.param_to_legacy_key(param), legacy)

    def test_round_trips(self):
        for legacy, param in self.CASES:
            with self.subTest(legacy):
                self.assertEqual(export.param_to_legacy_key(train.legacy_to_param_key(legacy)), legacy)
                self.assertEqual(train.legacy_to_param_key(export.param_to_legacy_key(param)), param)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_set_dotted(self):
        cfg = {"batch_size": 4, "loss_params": {"joint_epoch": 3, "lambda_mel": 5.0}}
        train.set_dotted(cfg, "batch_size", 2)
        train.set_dotted(cfg, "loss_params.joint_epoch", 1)
        train.set_dotted(cfg, "new.deep.key", "x")
        self.assertEqual(cfg, {"batch_size": 2, "loss_params": {"joint_epoch": 1, "lambda_mel": 5.0},
                               "new": {"deep": {"key": "x"}}})

    def test_parse_sets_types(self):
        parsed = train.parse_sets(["batch_size=2", "optimizer_params.lr=0.0002", "load_only_params=false",
                                   "log_dir=/tmp/x", "slm.model=microsoft/wavlm-base-plus", "eq=a=b"])
        self.assertEqual(parsed, {"batch_size": 2, "optimizer_params.lr": 0.0002, "load_only_params": False,
                                  "log_dir": "/tmp/x", "slm.model": "microsoft/wavlm-base-plus", "eq": "a=b"})
        self.assertIs(type(parsed["batch_size"]), int)
        self.assertIs(type(parsed["optimizer_params.lr"]), float)

    def test_parse_sets_empty(self):
        self.assertEqual(train.parse_sets([]), {})

    def test_render_config(self):
        work, data = self.root / "work", self.root / "my data"
        out = self.root / "nested" / "config.yml"
        returned = train.render_config(work, data, {"batch_size": 2, "loss_params.joint_epoch": 1,
                                                    "data_params.num_workers": 0}, out)
        self.assertEqual(returned, out)
        text = out.read_text(encoding="utf-8")
        self.assertNotIn("{work}", text)
        self.assertNotIn("{data}", text)
        cfg = yaml.safe_load(text)
        self.assertEqual(cfg["pretrained_model"], f"{work.as_posix()}/kokoro_base.pth")
        self.assertEqual(cfg["log_dir"], f"{work.as_posix()}/logs")
        self.assertEqual(cfg["data_params"]["train_data"], f"{data.as_posix()}/train_list.txt")
        self.assertEqual(cfg["data_params"]["root_path"], f"{data.as_posix()}/wavs")
        self.assertEqual(cfg["data_params"]["OOD_data"], f"{data.as_posix()}/OOD_texts.txt")
        self.assertEqual(cfg["batch_size"], 2)
        self.assertEqual(cfg["loss_params"]["joint_epoch"], 1)
        self.assertEqual(cfg["data_params"]["num_workers"], 0)
        # Untouched values come through from config_hu.yml.
        self.assertEqual(cfg["data_params"]["min_length"], 50)
        self.assertEqual(cfg["loss_params"]["lambda_mel"], 5.0)
        self.assertEqual(cfg["model_params"]["n_token"], 178)

    def test_render_config_smoke_overrides(self):
        out = train.render_config(self.root / "w", self.root / "d", dict(train.SMOKE), self.root / "c.yml")
        cfg = yaml.safe_load(out.read_text(encoding="utf-8"))
        for key, value in train.SMOKE.items():
            node = cfg
            for part in key.split("."):
                node = node[part]
            with self.subTest(key):
                self.assertEqual(node, value)


class ParseShardsTests(unittest.TestCase):
    def test_specs(self):
        for spec, expected in [("6", [6]), ("0-2", [0, 1, 2]), ("0-1,5", [0, 1, 5]), (None, None), ("", None)]:
            with self.subTest(spec):
                self.assertEqual(prepare_data.parse_shards(spec), expected)


class ProcessAudioTests(unittest.TestCase):
    def test_resamples_to_24k(self):
        out = prepare_data.process_audio(sine(1.0, 22050), 22050, -20, 40)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(len(out), SR)

    def test_native_rate_keeps_length(self):
        out = prepare_data.process_audio(sine(1.0, SR), SR, -20, 40)
        self.assertEqual(len(out), SR)

    def test_trims_silence(self):
        silence = np.zeros(int(0.5 * 22050), np.float32)
        wave = np.concatenate([silence, sine(1.0, 22050), silence])
        out = prepare_data.process_audio(wave, 22050, -20, 40)
        # One second of tone survives; trimming works in 1024-sample frames, so allow one frame each side.
        self.assertGreaterEqual(len(out), SR - 2 * 1024)
        self.assertLessEqual(len(out), SR + 2 * 1024)
        self.assertGreater(np.abs(out[:256]).max(), 0)
        self.assertGreater(np.abs(out[-256:]).max(), 0)

    def test_loudness_target(self):
        for target in (-20.0, -26.0):
            with self.subTest(target):
                out = prepare_data.process_audio(sine(1.0, 22050, amplitude=0.02), 22050, target, 40)
                self.assertLess(abs(rms_db(out) - target), 1.0)

    def test_peak_capped(self):
        out = prepare_data.process_audio(sine(1.0, 22050), 22050, 0.0, 40)  # Sine at 0 dBFS RMS peaks at 1.41.
        self.assertLessEqual(np.abs(out).max(), 0.95 + 1e-6)  # 1e-6: float32 rounding of the 0.95 scale.
        self.assertGreater(np.abs(out).max(), 0.94)

    def test_stereo_averaged_to_mono(self):
        mono = sine(1.0, 22050)
        stereo = np.stack([mono, np.zeros_like(mono)], axis=1)  # Mean is mono / 2; loudness normalisation undoes it.
        out = prepare_data.process_audio(stereo, 22050, -20, 40)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(len(out), SR)
        np.testing.assert_allclose(out, prepare_data.process_audio(mono, 22050, -20, 40), atol=1e-4)

    def test_returns_float32(self):
        out = prepare_data.process_audio(sine(1.0, 22050).astype(np.float64), 22050, -20, 40)
        self.assertEqual(out.dtype, np.float32)


class BuildOodTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ood.txt"
        # Fake G2P: phonemes are the text itself; "X" stands for a symbol missing from the vocab.
        for name, fake in [("phonemize", lambda text: text.strip()),
                           ("unknown_symbols", lambda ps: {c for c in ps if c == "X"})]:
            patcher = patch.object(prepare_data.hu_g2p, name, side_effect=fake)
            self.addCleanup(patcher.stop)
            setattr(self, name, patcher.start())

    def write(self, *lines):
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_filters(self):
        self.write("# comment line that is long enough to pass",
                   "a" * 10,
                   "",
                   "b" * 9,
                   "c" * 12 + "X",
                   "   ",
                   "d" * 11)
        self.assertEqual(prepare_data.build_ood(self.path, 10), ["a" * 10, "d" * 11])
        phonemized = [c.args[0] for c in self.phonemize.call_args_list]
        self.assertNotIn("# comment line that is long enough to pass", phonemized)

    def test_fewer_than_two_exits(self):
        self.write("a" * 20, "short", "b" * 20 + "X", "# " + "c" * 30)
        with self.assertRaises(SystemExit):
            prepare_data.build_ood(self.path, 10)

    def test_shipped_file_has_comment_header(self):
        # The default OOD file starts with '#' lines; none of them may reach the G2P.
        prepare_data.build_ood(FINETUNE / "ood_hu.txt", 1)
        phonemized = [c.args[0] for c in self.phonemize.call_args_list]
        self.assertTrue(phonemized)
        self.assertFalse([p for p in phonemized if p.lstrip().startswith("#")])


class CheckpointTests(unittest.TestCase):
    def test_backward_replays_python_random(self):
        import random

        import torch

        from low_memory import checkpointed

        def forward(self, x):
            k = random.choice([2.0, 3.0, 5.0, 7.0, 11.0])
            return (x * self.weight * k).pow(2).sum()

        class Plain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.5))

        Plain.forward = forward
        Checked = type("Checked", (Plain,), {"forward": checkpointed(forward)})
        for seed in range(8):
            grads, after = [], []
            for cls in (Plain, Checked):
                random.seed(seed)
                m = cls()
                m(torch.arange(4.0)).backward()
                grads.append(m.weight.grad.item())
                after.append(random.random())
            self.assertEqual(grads[0], grads[1])
            self.assertEqual(after[0], after[1])


class G2pTests(unittest.TestCase):
    def test_normalize(self):
        for text, expected in [
            ("egy kettő", "egy kettő"),
            ("a–b—c", "a-b-c"),
            ("Ez - felelte. - Csak 1956-ban.", "Ez — felelte. — Csak 1956-ban."),
            ("– Hát ez?", "— Hát ez?"),
            ("„Igen”, mondta, “nem”", '"Igen", mondta, "nem"'),
            ("  sok   szóköz\t\nés\r\nsor  ", "sok szóköz és sor"),
            ("Hát persze, hogy nincs!", "Hát persze, hogy nincs!"),
        ]:
            with self.subTest(text):
                self.assertEqual(hu_g2p.normalize(text), expected)

    def test_unknown_symbols(self):
        with patch.object(hu_g2p, "vocab", return_value={"a": 1, "b": 2, " ": 3, "ɲ": 4}):
            self.assertEqual(hu_g2p.unknown_symbols("ab ɲa"), set())
            self.assertEqual(hu_g2p.unknown_symbols("abxɟy"), {"x", "ɟ", "y"})
            self.assertEqual(hu_g2p.unknown_symbols(""), set())

    def test_phonemize_normalizes_applies_fixups_and_strips(self):
        seen = []

        def fake_g2p(text):
            seen.append(text)
            return f"  {text} ʎ ɐ  ", None

        with patch.object(hu_g2p, "_g2p", return_value=fake_g2p), \
                patch.dict(hu_g2p.FIXUPS, {"ʎ": "j", "ɐ": "a"}, clear=True):
            self.assertEqual(hu_g2p.phonemize("„hé” – ok"), '"hé" — ok j a')
        self.assertEqual(seen, ['"hé" — ok'])

    def test_phonemize_without_fixups(self):
        with patch.object(hu_g2p, "_g2p", return_value=lambda text: ("ʎɐ ", None)), \
                patch.dict(hu_g2p.FIXUPS, {}, clear=True):
            self.assertEqual(hu_g2p.phonemize("x"), "ʎɐ")


if __name__ == "__main__":
    unittest.main()
