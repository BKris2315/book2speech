from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
import logging
from typing import Any

import numpy as np
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
from transformers import pipeline as hf_pipeline

KOKORO_VOICES: list[dict[str, str]] = [
    {"id": "af_heart", "gender": "female", "age": "adult", "notes": "warm expressive"},
    {"id": "af_bella", "gender": "female", "age": "adult", "notes": "clear neutral"},
    {"id": "af_nicole", "gender": "female", "age": "adult", "notes": "soft bright"},
    {"id": "af_sarah", "gender": "female", "age": "adult", "notes": "natural narration"},
    {"id": "am_adam", "gender": "male", "age": "adult", "notes": "neutral male"},
    {"id": "am_eric", "gender": "male", "age": "adult", "notes": "deep male"},
    {"id": "am_michael", "gender": "male", "age": "adult", "notes": "calm male"},
    {"id": "bf_emma", "gender": "female", "age": "adult", "notes": "british-style female"},
    {"id": "bf_isabella", "gender": "female", "age": "adult", "notes": "british-style female"},
    {"id": "bm_george", "gender": "male", "age": "adult", "notes": "british-style male"},
    {"id": "bm_lewis", "gender": "male", "age": "adult", "notes": "british-style male"},
]

XTTS_LANGUAGE_MAP = {
    "en": "en",
    "english": "en",
    "es": "es",
    "spanish": "es",
    "de": "de",
    "german": "de",
    "hu": "hu",
    "hungarian": "hu",
}


class BaseTTSEngine(ABC):
    @abstractmethod
    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        raise NotImplementedError


class ParlerEngine(BaseTTSEngine):
    def __init__(
        self,
        model_name: str = "parler-tts/parler-tts-mini-v1",
        style_prompt: str = (
            "A warm, expressive narrator voice for an audiobook. "
            "Natural pacing, subtle emotional tone, clear pronunciation."
        ),
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.style_prompt = style_prompt

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        description_ids = self.tokenizer(self.style_prompt, return_tensors="pt").input_ids.to(
            self.device
        )
        prompt_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            audio = self.model.generate(
                input_ids=description_ids,
                prompt_input_ids=prompt_ids,
                do_sample=True,
                temperature=1.0,
            )

        audio_np = audio.detach().cpu().numpy().squeeze().astype(np.float32)
        sr = int(self.model.config.sampling_rate)
        return audio_np, sr


class KokoroEngine(BaseTTSEngine):
    def __init__(self, voice: str = "af_heart", speed: float = 1.0, lang_code: str = "a", device: str | None = None):
        try:
            from kokoro import KPipeline  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Kokoro engine selected, but `kokoro` is not installed. Install it first."
            ) from exc

        # If a GPU device is requested, prefer it when KPipeline supports a device arg.
        self.voice = voice
        self.speed = speed
        try:
            if device and device.startswith("cuda"):
                # Some KPipeline versions accept a `device` or `use_cuda` argument.
                # Try common parameter names; fall back to default ctor if unsupported.
                try:
                    self.pipeline = KPipeline(lang_code=lang_code, device=device)  # type: ignore
                except TypeError:
                    try:
                        self.pipeline = KPipeline(lang_code=lang_code, use_cuda=True)  # type: ignore
                    except TypeError:
                        self.pipeline = KPipeline(lang_code=lang_code)  # type: ignore
            else:
                self.pipeline = KPipeline(lang_code=lang_code)  # type: ignore
        except Exception:
            # If anything goes wrong, fall back to a basic pipeline init.
            self.pipeline = KPipeline(lang_code=lang_code)  # type: ignore

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        segments = []
        for _, _, audio in self.pipeline(
            text,
            voice=self.voice,
            speed=self.speed,
            split_pattern=r"\n+",
        ):
            arr = np.asarray(audio, dtype=np.float32).squeeze()
            if arr.size:
                segments.append(arr)

        if not segments:
            return np.array([], dtype=np.float32), 24000

        return np.concatenate(segments), 24000


class XTTSEngine(BaseTTSEngine):
    def __init__(
        self,
        model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        speaker: str = "Ana Florence",
        language: str = "en",
        device: str | None = None,
    ):
        try:
            from TTS.api import TTS  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "XTTS engine selected, but `TTS` is not installed. Install it first."
            ) from exc

        _configure_xtts_runtime_logging()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tts = _load_xtts_with_torch26_fallback(TTS, model_name=model_name).to(self.device)
        self.speaker = speaker
        self.language = XTTS_LANGUAGE_MAP.get(language.strip().lower(), "en")
        self.sample_rate = int(getattr(self.tts.synthesizer, "output_sample_rate", 24000))
        # Validate speaker exists in the loaded model; if not, fallback to a safe default.
        available_speakers = getattr(self.tts, "speakers", None)
        if available_speakers and self.speaker not in available_speakers:
            # Try a simple name mapping: kokoro ids (af_*, am_*) are not XTTS speakers.
            # Prefer a neutral fallback speaker if present, otherwise first speaker.
            preferred = None
            for cand in ["Ana Florence", "Gracie Wise", "Alfie"]:
                if cand in available_speakers:
                    preferred = cand
                    break
            if preferred is None:
                preferred = available_speakers[0]

            import warnings

            warnings.warn(
                f"Requested speaker '{self.speaker}' not available in XTTS model; "
                f"falling back to '{preferred}'.",
                UserWarning,
            )
            self.speaker = preferred

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        wav = self.tts.tts(text=text, speaker=self.speaker, language=self.language)
        arr = np.asarray(wav, dtype=np.float32).squeeze()
        return arr, self.sample_rate


class TransformersHFEngine(BaseTTSEngine):
    """Use Hugging Face `transformers` text-to-speech pipelines for arbitrary models.

    Expects a `model_name` compatible with `transformers.pipeline("text-to-speech")`.
    """

    def __init__(self, model_name: str, device: str | None = None):
        if model_name is None:
            raise RuntimeError("Transformers HF engine requires a model_name (Hugging Face model id).")
        # device: 'cuda' -> device_index 0, otherwise -1 for CPU
        device_index = 0 if device and device.startswith("cuda") and torch.cuda.is_available() else -1
        try:
            self._pipe = hf_pipeline("text-to-speech", model=model_name, device=device_index)
        except Exception as exc:
            raise RuntimeError(f"Failed to create transformers TTS pipeline for model {model_name}: {exc}")
        self.model_name = model_name

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        out = self._pipe(text)
        if isinstance(out, list):
            out = out[0]
        if not isinstance(out, dict) or "audio" not in out:
            raise RuntimeError("Unexpected output from transformers TTS pipeline; expected dict with 'audio'.")
        audio = out.get("audio")
        sr = int(out.get("sampling_rate", 24000))
        arr = np.asarray(audio, dtype=np.float32).squeeze()
        return arr, sr


class SupertronicEngine(BaseTTSEngine):
    """Wrapper for local `supertronic` Python package if installed.

    If the package is not present, callers can fall back to providing a
    Hugging Face model id and using `TransformersHFEngine` instead.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._impl = None
        # Try to import the supertronic package (different distributions use
        # slightly different names). Accept either `supertronic` or
        # `supertonic` so the engine works regardless of pip package name.
        _supertronic = None
        import_errs = []
        for pkg in ("supertronic", "supertonic"):
            try:
                _supertronic = __import__(pkg)
                break
            except Exception as exc:  # pragma: no cover - environment dependent
                import_errs.append((pkg, exc))

        if _supertronic is None:
            raise RuntimeError(
                "Supertronic engine selected but no supported package found (tried 'supertronic' and 'supertonic'). "
                "Install one (pip install supertronic) or pass a Hugging Face model id via --model."
            )

        # Attempt to initialize common entrypoints in the supertronic package
        # These are best-effort; provide clear errors if none are available.
        try:
            if hasattr(_supertronic, "load_model"):
                # common API: load_model(model_name=None, device=...)
                self._impl = _supertronic.load_model(model_name or None, device=self.device)
            elif hasattr(_supertronic, "SuperTronic"):
                self._impl = _supertronic.SuperTronic(model_name or None, device=self.device)
            elif hasattr(_supertronic, "SuperTTS"):
                self._impl = _supertronic.SuperTTS(model_name or None, device=self.device)
            else:
                # fallback: try package-level callable
                if callable(_supertronic):
                    self._impl = _supertronic
                else:
                    raise RuntimeError("Cannot find a usable constructor in the supertronic package.")
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Failed to initialize supertronic package: {exc}") from exc

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if self._impl is None:
            return np.array([], dtype=np.float32), 24000

        # Try common synthesize/generate interfaces
        try:
            if hasattr(self._impl, "synthesize"):
                out = self._impl.synthesize(text)
            elif hasattr(self._impl, "generate"):
                out = self._impl.generate(text)
            elif callable(self._impl):
                out = self._impl(text)
            else:
                raise RuntimeError("Supertronic implementation has no callable synthesize method.")

            # Normalize output to (array, sr)
            if isinstance(out, tuple) and len(out) >= 2:
                audio, sr = out[0], int(out[1])
            elif isinstance(out, dict) and "audio" in out:
                audio = out["audio"]
                sr = int(out.get("sampling_rate", 24000))
            else:
                # If returned raw bytes or array-like, coerce and assume default sr
                audio = out
                sr = 24000

            arr = np.asarray(audio, dtype=np.float32).squeeze()
            return arr, sr
        except Exception as exc:
            raise RuntimeError(f"Supertronic synthesis failed: {exc}") from exc


@contextmanager
def _torch_load_weights_only_disabled_temporarily():
    """Temporarily force torch.load(..., weights_only=False).

    PyTorch 2.6 changed torch.load default `weights_only` from False to True.
    Some Coqui XTTS checkpoints/config objects require full unpickling.
    """

    original_torch_load = torch.load

    def _patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = _patched_torch_load
    try:
        yield
    finally:
        torch.load = original_torch_load


def _load_xtts_with_torch26_fallback(tts_cls: Any, model_name: str):
    """Load XTTS model and recover from torch>=2.6 `weights_only` default errors."""
    try:
        return tts_cls(model_name=model_name)
    except Exception as exc:
        message = str(exc)
        needs_fallback = (
            "Weights only load failed" in message
            or "Unsupported global" in message
            or "weights_only" in message
        )
        if not needs_fallback:
            raise

        with _torch_load_weights_only_disabled_temporarily():
            return tts_cls(model_name=model_name)


def _configure_xtts_runtime_logging() -> None:
    """Silence known non-actionable transformers warnings in XTTS runtime.

    These warnings currently originate from upstream dependencies and do not
    affect normal inference in this app.
    """

    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)


def list_engine_models() -> list[dict[str, Any]]:
    return [
        {
            "engine": "parler",
            "default_model": "parler-tts/parler-tts-mini-v1",
            "languages": ["en (best)", "multilingual not guaranteed"],
            "voice_type": "style-prompt conditioned",
        },
        {
            "engine": "kokoro",
            "default_model": "hexgrad/Kokoro-82M (via kokoro package)",
            "languages": ["en (best)"],
            "voice_type": "preset voice IDs",
        },
        {
            "engine": "xtts",
            "default_model": "tts_models/multilingual/multi-dataset/xtts_v2",
            "languages": ["en", "es", "de", "hu"],
            "voice_type": "preset speakers (or cloning with reference audio, not wired here)",
        },
        {
            "engine": "moss",
            "default_model": "(provide HuggingFace model id for MOSS TTS nano, e.g. owner/model)",
            "languages": ["hu", "en", "other depending on model"],
            "voice_type": "model-specific speakers",
        },
        {
            "engine": "supertronic",
            "default_model": "(provide HuggingFace model id for Supertronic-3, e.g. owner/model)",
            "languages": ["hu", "en", "other depending on model"],
            "voice_type": "model-specific speakers",
        },
    ]


def list_engine_voices(name: str) -> list[dict[str, str]]:
    normalized = name.strip().lower()
    if normalized == "kokoro":
        return KOKORO_VOICES
    if normalized == "xtts":
        return [
            {"id": "Ana Florence", "gender": "female", "age": "adult", "notes": "default preset"},
            {"id": "Claribel Dervla", "gender": "female", "age": "adult", "notes": "clear"},
            {"id": "Daisy Studious", "gender": "female", "age": "adult", "notes": "calm"},
            {"id": "Gracie Wise", "gender": "female", "age": "adult", "notes": "mature tone"},
            {"id": "Tammie Ema", "gender": "female", "age": "adult", "notes": "narrative"},
            {"id": "Alfie", "gender": "male", "age": "adult", "notes": "neutral male"},
            {"id": "Albert", "gender": "male", "age": "adult", "notes": "deep male"},
            {"id": "Andrew", "gender": "male", "age": "adult", "notes": "neutral male"},
            {"id": "Brandon", "gender": "male", "age": "adult", "notes": "confident male"},
            {"id": "Manuel", "gender": "male", "age": "adult", "notes": "warm male"},
        ]
    return []


def create_engine(
    name: str,
    style_prompt: str,
    model_name: str | None = None,
    voice: str = "af_heart",
    speed: float = 1.0,
    lang_code: str = "a",
    language: str = "en",
    device: str | None = None,
) -> BaseTTSEngine:
    normalized = name.strip().lower()
    if normalized == "parler":
        return ParlerEngine(model_name=model_name or "parler-tts/parler-tts-mini-v1", style_prompt=style_prompt, device=device)
    if normalized == "kokoro":
        return KokoroEngine(voice=voice, speed=speed, lang_code=lang_code, device=device)
    if normalized == "xtts":
        return XTTSEngine(
            model_name=model_name or "tts_models/multilingual/multi-dataset/xtts_v2",
            speaker=voice or "Ana Florence",
            language=language,
            device=device,
        )
    if normalized in {"supertronic", "supertonic"}:
        # Prefer a local supertronic/supertonic package if installed; fall back
        # to the transformers HF pipeline if a model_name is provided.
        try:
            return SupertronicEngine(model_name=model_name, device=device)
        except RuntimeError:
            # If a HF model id was provided, fall back to HF pipeline.
            if model_name:
                return TransformersHFEngine(model_name=model_name, device=device)
            raise RuntimeError(
                "Engine 'supertronic' requires the local `supertronic`/`supertonic` package, "
                "or a Hugging Face model id via --model. Example: --model owner/model-name"
            )

    if normalized in {"moss", "transformers", "hf"}:
        # Use transformers pipeline for these engines. Require model_name if unspecified.
        if not model_name:
            raise RuntimeError(
                f"Engine '{name}' requires a Hugging Face model id via --model. Example: --model owner/model-name"
            )
        return TransformersHFEngine(model_name=model_name, device=device)

    raise ValueError(
        f"Unknown engine '{name}'. Supported: parler, kokoro, xtts"
    )
