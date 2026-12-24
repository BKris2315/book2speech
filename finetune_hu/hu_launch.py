"""Run a StyleTTS2 training script with Hungarian TensorBoard previews.

kikiri-tts renders German test sentences through a German G2P for its
TensorBoard audio tab (StyleTTS2/kokoro_tb_utils.py). This wrapper swaps in
hu_g2p's sentences and phonemizer, then runs the script unchanged, so the
vendored code stays identical to the pinned commit.

  (cwd = vendor/kikiri-tts/StyleTTS2)  python hu_launch.py train_first.py --config_path ...
"""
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

script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
