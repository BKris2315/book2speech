"""OmniVoice adapter with one generated narrator per engine instance."""
from functools import lru_cache

import numpy as np

from .reference import VoiceReference
from .tts_engines import BaseTTSEngine, cached_snapshot, engine_import_error

MODEL = "k2-fsa/OmniVoice"
SAMPLES = {
    "hu": "Az ablakon túl lassan elcsendesedett a város. A folyó fölött kigyúltak az első csillagok.",
    "en": "Beyond the window, the city slowly fell quiet. The first stars appeared above the river.",
    "de": "Vor dem Fenster wurde die Stadt langsam still. Über dem Fluss erschienen die ersten Sterne.",
    "es": "Al otro lado de la ventana, la ciudad quedó en silencio. Las primeras estrellas brillaron sobre el río.",
}


def fast_half(torch, device):
    """Only GPUs with tensor cores gain from float16. Pascal and the GTX 16 series lack them,
    and there OmniVoice runs about 3.5 times slower in float16 than in float32."""
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 7 and "GTX 16" not in torch.cuda.get_device_name(device)


@lru_cache(maxsize=1)
def load_model(name, device):
    try:
        import torch
        from omnivoice import OmniVoice
    except (ImportError, RuntimeError, OSError) as exc:
        raise engine_import_error("omnivoice", exc) from exc

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") and fast_half(torch, device) else torch.float32
    # A cached model loads from its folder: given a Hub id, OmniVoice asks huggingface.co
    # first, which stalls for minutes on hosts with broken IPv6.
    path = cached_snapshot(name) or name
    return OmniVoice.from_pretrained(path, device_map=device, dtype=dtype, asr_device="cpu")


class OmniVoiceEngine(BaseTTSEngine):
    def __init__(self, model_name, style, language, speed, steps, device, reference: VoiceReference | None = None):
        if not 1 <= steps <= 100 or not 0 < speed <= 3:
            raise ValueError("Choose 1–100 diffusion steps and a positive speed up to 3.")
        if reference and style.strip():
            raise ValueError("Choose either voice design or a reference recording.")
        if reference:
            audio, rate = reference.decode()
        self.model = load_model(model_name or MODEL, device)
        self.options = dict(language=language, num_step=steps, speed=speed)
        self.style = style.strip() or None
        self.prompt = None
        self.sample = SAMPLES.get(language)
        self.voice_sample = None  # (audio, rate, transcript) that defines this voice; saved voices reuse it.
        if reference:
            self.prompt = self.clone_prompt(audio, rate, reference.transcript)
            self.voice_sample = audio, rate, getattr(self.prompt, "ref_text", reference.transcript)

    def clone_prompt(self, audio, rate, transcript):
        import torch

        # OmniVoice runs generate() in inference mode but not this. With autograd on, encoding
        # a 6 s clip keeps 1.8 GB of activations instead of 0.2 GB: too much for a 6 GB GPU.
        with torch.inference_mode():
            return self.model.create_voice_clone_prompt(ref_audio=(torch.as_tensor(audio), rate), ref_text=transcript)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        rate = self.model.sampling_rate
        if self.prompt is None:
            # Use a short known transcript so voice conditioning needs no ASR.
            reference = self.sample or text[:140].strip()
            audio = self.model.generate(
                text=reference, instruct=self.style, language=self.options["language"],
                num_step=self.options["num_step"], speed=1.0,
            )[0]
            self.prompt = self.clone_prompt(audio, rate, reference)
            self.voice_sample = audio, rate, reference
            if text == reference and self.options["speed"] == 1:
                return audio, rate
        audio = self.model.generate(text=text, voice_clone_prompt=self.prompt, **self.options)[0]
        return audio, rate
