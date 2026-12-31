"""Run a StyleTTS2 training script with Hungarian TensorBoard previews.

kikiri-tts renders German test sentences through a German G2P for its
TensorBoard audio tab (StyleTTS2/kokoro_tb_utils.py). This wrapper swaps in
hu_g2p's sentences and phonemizer, then runs the script unchanged, so the
vendored code stays identical to the pinned commit.

  (cwd = vendor/kikiri-tts/StyleTTS2)  python hu_launch.py train_first.py --config_path ...
"""
import atexit
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.getcwd())  # StyleTTS2 modules win over anything else

import hu_g2p  # noqa: E402
import kokoro_tb_utils  # noqa: E402


def prepare_test_tokens(text_cleaner):
    out = []
    for text in hu_g2p.TEST_SENTENCES:
        ids = text_cleaner(hu_g2p.phonemize(text))
        if ids and len(ids) <= hu_g2p.MAX_TOKENS:
            out.append((text, ids))
    return out


kokoro_tb_utils.TEST_SENTENCES = hu_g2p.TEST_SENTENCES
kokoro_tb_utils.prepare_test_tokens = prepare_test_tokens

# With several speakers under wavs/, the preview voicepack would be an average of
# all of them. Use the speaker with the most clips.
_extract_voicepack = kokoro_tb_utils.extract_voicepack


def extract_voicepack(model, root_path, *args, **kwargs):
    speakers = [d for d in Path(root_path).iterdir() if d.is_dir()]
    if speakers:
        root_path = str(max(speakers, key=lambda d: sum(1 for _ in d.glob("*.wav"))))
    return _extract_voicepack(model, root_path, *args, **kwargs)


kokoro_tb_utils.extract_voicepack = extract_voicepack


# train_second.py passes wav.squeeze() to the WavLM loss, which drops the batch
# dimension when batch_size is 1 and WavLM then fails on a 1-D input. Restore it.
# No effect for batch_size >= 2. (Only matters on small GPUs, e.g. smoke tests.)
import losses  # noqa: E402


def _keep_batch_dim(fn):
    def wrapped(self, *xs):
        return fn(self, *[x.unsqueeze(0) if x.dim() == 1 else x for x in xs])
    return wrapped


for _name in ("forward", "generator", "discriminator", "discriminator_forward"):
    setattr(losses.WavLMLoss, _name, _keep_batch_dim(getattr(losses.WavLMLoss, _name)))


# ── memory (opt-in: HU_LOW_MEMORY=1, set by train.py --low-memory) ────────────
# At batch_size 4 the decoder and discriminator graphs alone need more than 12 GB.
#  * The decoder is recomputed in the backward pass instead of stored. Same
#    numbers, some extra compute.
#  * Discriminators and WavLM run in bf16. They only provide losses and are never
#    exported; the exported modules keep training in fp32.
#  * WavLM is frozen. Upstream never optimises it but computes its gradients.
if os.environ.get("HU_LOW_MEMORY") == "1":
    import torch

    from low_memory import checkpointed
    from Modules.discriminators import MultiPeriodDiscriminator, MultiResSpecDiscriminator
    from Modules.istftnet import Decoder

    def _to_float(x):
        if isinstance(x, (list, tuple)):
            return type(x)(_to_float(v) for v in x)
        return x.float() if torch.is_tensor(x) and x.is_floating_point() else x

    def _bf16(fn):
        def wrapped(self, *xs, **kw):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fn(self, *xs, **kw)
            return _to_float(out)
        return wrapped

    Decoder.forward = checkpointed(Decoder.forward)
    for _cls in (MultiPeriodDiscriminator, MultiResSpecDiscriminator):
        _cls.forward = _bf16(_cls.forward)

    _wavlm_init = losses.WavLMLoss.__init__

    def _init_frozen_wavlm(self, *a, **kw):
        _wavlm_init(self, *a, **kw)
        self.wavlm.requires_grad_(False)
        inner = self.wavlm.forward

        def forward(*xs, **k):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = inner(*xs, **k)
            out.hidden_states = tuple(h.float() for h in out.hidden_states)
            return out
        self.wavlm.forward = forward

    losses.WavLMLoss.__init__ = _init_frozen_wavlm


def _report_peak_memory():
    import torch

    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved", flush=True)


atexit.register(_report_peak_memory)

script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
