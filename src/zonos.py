"""ZONOS3-Mini adapter: built-in voices or a cloned recording, 43 languages, Apache 2.0."""
from functools import lru_cache

import numpy as np

from .hungarian import spoken_numbers
from .reference import VoiceReference
from .tts_engines import BaseTTSEngine, ZONOS_VOICES, cached_snapshot, engine_import_error

MODEL = "Zyphra/ZONOS3-Mini"
CODEC = "Zyphra/ZAC-1"
FILES = ("*.json", "*.jinja", "model.safetensors", "voices/*")
CODEC_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
FRAMES_PER_SECOND = 15
SLOWEST = 6.5  # Text bytes per second in the slowest bucket the model knows.
TYPICAL = 15.0  # Its middle bucket, for voices whose own pace is unknown.
ATTEMPTS = 3
encoded_clips: dict[bytes, object] = {}  # The last recording only: encoding takes ~15 s on the CPU.


@lru_cache(maxsize=1)
def load_model(name, device):
    try:
        import torch
        import zyphra_textnorm  # noqa: F401  (the processor needs it to read numbers and dates)
        from transformers import Zonos3MiniForConditionalGeneration
    except ModuleNotFoundError as exc:
        raise RuntimeError("ZONOS is not installed. Install book2speech[zonos] in the active environment.") from exc
    except ImportError as exc:
        raise RuntimeError("ZONOS needs a newer Transformers. Install book2speech[zonos] to get it.") from exc
    except (RuntimeError, OSError) as exc:
        raise engine_import_error("zonos", exc) from exc

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    half = device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
    path = cached_snapshot(name, FILES) or name
    model = Zonos3MiniForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16 if half else torch.float32).to(device).eval()
    return model, path


class ZonosEngine(BaseTTSEngine):
    def __init__(self, model_name, voice, language, speed, device, reference: VoiceReference | None = None):
        if not 0 < speed <= 3:
            raise ValueError("Choose a positive speed up to 3.")
        clip = reference.decode() if reference else None
        self.model, path = load_model(model_name or MODEL, device)
        self.language = language
        self.voice_sample = None
        from transformers import AutoProcessor

        # Loaded on the CPU: the codec's encoder takes 5 GB and is needed once, for a recording.
        self.processor = AutoProcessor.from_pretrained(path)
        pace = TYPICAL
        if clip:
            if reference.data not in encoded_clips:
                codes = self.encode(*clip)
                encoded_clips.clear()
                encoded_clips[reference.data] = codes
            self.codes = encoded_clips[reference.data]
            if reference.transcript:
                pace = len(reference.transcript.encode()) / (len(clip[0]) / clip[1])
                self.voice_sample = *clip, reference.transcript
        else:
            self.codes = self.built_in(path, voice or ZONOS_VOICES[0]["id"])
        codec = self.processor.audio_tokenizer
        codec.encoder = None
        codec.to(self.model.device)
        # At normal speed the voice sets its own pace.
        self.rate = None if speed == 1 else pace * speed

    def encode(self, audio, rate):
        import torch
        from torchaudio.functional import resample

        extractor, codec = self.processor.codec_feature_extractor, self.processor.audio_tokenizer
        audio = resample(torch.as_tensor(audio), rate, extractor.sampling_rate).numpy()
        inputs = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="pt")
        with torch.inference_mode():
            encoded = codec.encode(**inputs.to(codec.device, dtype=codec.dtype))
        return encoded.audio_codes[0][:, encoded.audio_codes_mask[0].bool()].T

    @staticmethod
    def built_in(path, voice):
        from pathlib import Path

        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        name = f"voices/{voice}.safetensors"
        local = Path(path) / name
        return load_file(local if local.is_file() else hf_hub_download(path, name))["codes"]

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        import torch

        if self.language == "hu":
            text = spoken_numbers(text)
        options = dict(language=self.language, speaker_audio_codes=[self.codes])
        if self.rate:
            options["condition_values"] = {"speaking_rate": self.rate}
        chat = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text}]}]
        inputs = self.processor.apply_chat_template(
            chat, tokenize=True, return_dict=True, processor_kwargs=options).to(self.model.device)
        # Sampling can miss the end and ramble on. No real reading is slower than this limit.
        limit = int(FRAMES_PER_SECOND * (len(text.encode()) / SLOWEST + 4))
        for _ in range(ATTEMPTS):
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=limit, return_dict_in_generate=True)
                audio = self.processor.decode(out.audio_sequences, out.sequences)[0]
            finished = out.sequences.shape[-1] - inputs["input_ids"].shape[-1] < limit
            if finished and audio.numel():
                break
        else:
            raise RuntimeError("ZONOS could not finish this passage. Try a smaller chunk size or another voice.")
        return audio.float().cpu().numpy().reshape(-1), self.processor.audio_tokenizer.config.sampling_rate
