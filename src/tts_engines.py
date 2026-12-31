from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from importlib.util import find_spec
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np

from .hungarian import spoken_numbers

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

# Voices from the ZONOS3-Mini repository, narrators first. Each can read any language.
# Older Transformers releases lack it.
ZONOS_MODULE = "transformers.models.zonos3_mini"
ZONOS_VOICES: list[dict[str, str]] = [
    {"id": "Rupert", "gender": "male", "age": "adult", "notes": "British"},
    {"id": "Imogen", "gender": "female", "age": "adult", "notes": "British"},
    {"id": "Wyatt", "gender": "male", "age": "adult", "notes": "American"},
    {"id": "Savannah", "gender": "female", "age": "adult", "notes": "American"},
    {"id": "Cillian", "gender": "male", "age": "adult", "notes": "Irish"},
    {"id": "Thaddeus", "gender": "male", "age": "adult", "notes": "announcer"},
    {"id": "Willow", "gender": "female", "age": "adult", "notes": "soft, whispery"},
    {"id": "Jett", "gender": "male", "age": "adult", "notes": "energetic"},
    {"id": "Morgana", "gender": "female", "age": "adult", "notes": "witch character"},
    {"id": "Wolfgang", "gender": "male", "age": "adult", "notes": "German"},
    {"id": "Liesel", "gender": "female", "age": "adult", "notes": "German"},
    {"id": "Rodrigo", "gender": "male", "age": "adult", "notes": "Spanish"},
    {"id": "Ximena", "gender": "female", "age": "adult", "notes": "Spanish"},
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


def _normalize_text_for_supertonic(text: str, drop_chars: set[str] | None = None) -> str:
    """Normalize punctuation so Supertonic won't reject otherwise valid input."""
    replacements = {
        "\u201e": '"',  # low double quote: „
        "\u201c": '"',  # left double quote: “
        "\u201d": '"',  # right double quote: ”
        "\u00ab": '"',  # «
        "\u00bb": '"',  # »
        "\u2018": "'",  # left single quote: ‘
        "\u2019": "'",  # right single quote: ’
        "\u2013": "-",  # en dash: –
        "\u2014": "-",  # em dash: —
        "\u2026": "...",  # ellipsis: …
    }
    normalized = "".join(replacements.get(ch, ch) for ch in text)
    if drop_chars:
        normalized = "".join(ch for ch in normalized if ch not in drop_chars)
    return normalized


def _extract_unsupported_chars(error_message: str) -> set[str]:
    """Parse Supertonic error like: Found 1 unsupported character(s): ['„']"""
    match = re.search(r"unsupported character\(s\):\s*(\[[^\]]*\])", error_message, flags=re.IGNORECASE)
    if not match:
        return set()
    try:
        parsed = ast.literal_eval(match.group(1))
    except Exception:
        return set()
    if not isinstance(parsed, list):
        return set()
    return {ch for ch in parsed if isinstance(ch, str) and ch}


CLONING = {"omnivoice", "zonos"}  # Engines that can copy a recorded or saved voice.


def engine_import_error(engine: str, exc: Exception) -> RuntimeError:
    """Expose the underlying error when Transformers wraps a failed lazy import."""
    if isinstance(exc, ModuleNotFoundError) and exc.name == engine:
        return RuntimeError(f"Missing {engine}. Install book2speech[{engine}] in the active environment.")
    cause = exc
    while cause.__cause__ is not None:
        cause = cause.__cause__
    detail = str(cause)
    if "torchvision" in detail.lower():
        detail += " Check that torchvision matches PyTorch with python -m pip check."
    return RuntimeError(f"Could not load {engine}. {detail}")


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
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.description_ids = self.tokenizer(style_prompt, return_tensors="pt").input_ids.to(self.device)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        import torch
        prompt_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            audio = self.model.generate(
                input_ids=self.description_ids,
                prompt_input_ids=prompt_ids,
                do_sample=True,
                temperature=1.0,
            )

        audio_np = audio.detach().cpu().numpy().squeeze().astype(np.float32)
        sr = int(self.model.config.sampling_rate)
        return audio_np, sr


def _cached_hub_file(repo_id: str, filename: str) -> str | None:
    """Path of a file already in the Hugging Face cache, found without network access."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo_id, filename)
    return path if isinstance(path, str) else None


def cached_snapshot(repo_id: str, files: tuple[str, ...] | None = None) -> str | None:
    """Folder of a model repo already in the Hugging Face cache, found without network access.
    Name the files when the app uses only part of the repo: otherwise a partial copy does not count."""
    from huggingface_hub import snapshot_download

    try:
        only = {"allow_patterns": list(files)} if files else {}
        return snapshot_download(repo_id, local_files_only=True, **only)
    except Exception:  # Not cached yet, or not a Hub id at all.
        return None


class KokoroEngine(BaseTTSEngine):
    def __init__(self, voice: str = "af_heart", speed: float = 1.0, lang_code: str = "a", device: str | None = None):
        try:
            from kokoro import KPipeline  # type: ignore
        except (ImportError, RuntimeError, OSError) as exc:
            raise engine_import_error("kokoro", exc) from exc
        # Kokoro asks the Hub about every file on each load, even when cached; on a host
        # with broken IPv6 each request stalls for tens of seconds. Use cached copies directly.
        repo = "hexgrad/Kokoro-82M"
        config, weights = (_cached_hub_file(repo, name) for name in ("config.json", "kokoro-v1_0.pth"))
        model = True
        if config and weights:
            from kokoro import KModel  # type: ignore
            import torch
            model = KModel(repo, config, weights).to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()
        self.voice = ",".join(_cached_hub_file(repo, f"voices/{v}.pt") or v for v in voice.split(","))
        self.speed = speed
        self.pipeline = KPipeline(lang_code=lang_code, repo_id=repo, model=model, **({"device": device} if device else {}))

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
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tts = TTS(model_name=model_name).to(self.device)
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
        import torch
        from transformers import pipeline as hf_pipeline
        device_index = 0 if (device or "cuda").startswith("cuda") and torch.cuda.is_available() else -1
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
    """Wrapper for the official `supertonic` Python package.

    This wrapper follows the public `supertonic.TTS` API documented in
    https://supertone-inc.github.io/supertonic-py/. It initializes the
    `TTS` class (auto-downloading assets on first use) and exposes a
    `synthesize(text)` method returning `(wav_array, sample_rate)`.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        voice: str = "M1",
        speed: float = 1.0,
        language: str = "en",
    ):
        self.device = device or "cpu"
        self.voice_name = voice
        self.speed = speed
        self.language = language
        self._impl = None

        # Try to import official package (preferred name: 'supertonic')
        _mod = None
        import_errs = []
        for pkg in ("supertonic", "supertronic"):
            try:
                _mod = __import__(pkg)
                break
            except Exception as exc:  # pragma: no cover - environment dependent
                import_errs.append((pkg, exc))

        if _mod is None:
            raise RuntimeError(
                "Supertonic engine selected but `supertonic` package not found. "
                "Install it with `pip install supertonic` or provide a different engine."
            )

        # Prefer the documented `TTS` entrypoint.
        try:
            if hasattr(_mod, "TTS"):
                TTS_cls = getattr(_mod, "TTS")
                # Try flexible constructor patterns: accept model_name, auto_download, device.
                try:
                    if model_name:
                        self._impl = TTS_cls(model_name=model_name, auto_download=True)
                    else:
                        self._impl = TTS_cls(auto_download=True)
                except TypeError:
                    # Fallback: try without kwargs
                    try:
                        self._impl = TTS_cls()
                    except Exception as exc:
                        raise
            else:
                # As a last resort, look for other common constructors.
                if hasattr(_mod, "load_model"):
                    self._impl = _mod.load_model(model_name or None)
                elif hasattr(_mod, "SuperTronic"):
                    self._impl = _mod.SuperTronic(model_name or None)
                elif hasattr(_mod, "SuperTTS"):
                    self._impl = _mod.SuperTTS(model_name or None)
                else:
                    raise RuntimeError("Cannot find a usable TTS constructor in the supertonic package.")
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Failed to initialize supertonic package: {exc}") from exc
        # Pre-resolve a voice style object if available and store it for reuse.
        self._voice_style = None
        try:
            if self._impl is not None and hasattr(self._impl, "get_voice_style"):
                try:
                    self._voice_style = self._impl.get_voice_style(voice_name=self.voice_name)
                except Exception:
                    # keep None and resolve lazily in synthesize
                    self._voice_style = None
        except Exception:
            self._voice_style = None

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if self._impl is None:
            return np.array([], dtype=np.float32), 44100

        if self.language == "hu":
            text = spoken_numbers(text)
        prepared_text = _normalize_text_for_supertonic(text)

        try:
            # Ensure we have a valid `voice_style` object required by Supertonic.
            if self._voice_style is None:
                if hasattr(self._impl, "get_voice_style"):
                    try:
                        self._voice_style = self._impl.get_voice_style(voice_name=self.voice_name)
                    except Exception as exc:
                        raise RuntimeError(
                            "Failed to obtain voice_style from supertonic.TTS; ensure the requested voice exists"
                        ) from exc
                else:
                    raise RuntimeError(
                        "The installed supertonic package does not expose `get_voice_style()`; please install the official `supertonic` package."
                    )

            # Call the documented synthesize signature. Pass required voice_style.
            out = self._impl.synthesize(text=prepared_text, voice_style=self._voice_style, speed=float(self.speed), lang=self.language)

            # Expected: (wav ndarray, duration)
            if isinstance(out, tuple) and len(out) >= 1:
                audio = out[0]
                sr = 44100
            elif isinstance(out, dict) and "audio" in out:
                audio = out["audio"]
                sr = int(out.get("sampling_rate", 44100))
            else:
                audio = out
                sr = 44100

            arr = np.asarray(audio, dtype=np.float32).squeeze()
            return arr, sr
        except Exception as exc:
            # Retry once by removing exactly the unsupported characters reported by Supertonic.
            unsupported = _extract_unsupported_chars(str(exc))
            if unsupported:
                retry_text = _normalize_text_for_supertonic(prepared_text, drop_chars=unsupported)
                if retry_text and retry_text != prepared_text:
                    try:
                        out = self._impl.synthesize(
                            text=retry_text,
                            voice_style=self._voice_style,
                            speed=float(self.speed),
                            lang=self.language,
                        )
                        if isinstance(out, tuple) and len(out) >= 1:
                            audio = out[0]
                            sr = 44100
                        elif isinstance(out, dict) and "audio" in out:
                            audio = out["audio"]
                            sr = int(out.get("sampling_rate", 44100))
                        else:
                            audio = out
                            sr = 44100
                        arr = np.asarray(audio, dtype=np.float32).squeeze()
                        return arr, sr
                    except Exception:
                        pass
            raise RuntimeError(f"Supertonic synthesis failed: {exc}") from exc


def _configure_xtts_runtime_logging() -> None:
    """Silence known non-actionable transformers warnings in XTTS runtime.

    These warnings currently originate from upstream dependencies and do not
    affect normal inference in this app.
    """

    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)


def has_module(name: str) -> bool:
    """Whether a module is installed, without importing the packages around it."""
    package, *inner = name.split(".")
    spec = find_spec(package)
    return spec is not None and (not inner or any(
        Path(folder, *inner).is_dir() for folder in spec.submodule_search_locations or ()))


def studio_engine() -> str:
    """Choose an installed backend without importing its model stack."""
    for module, name in (("omnivoice", "omnivoice"), ("kokoro", "kokoro"),
                         ("TTS", "xtts"), ("supertonic", "supertonic"), (ZONOS_MODULE, "zonos"),
                         ("parler_tts", "parler")):
        if has_module(module):
            return name
    return "omnivoice"


def list_engine_models() -> list[dict[str, Any]]:
    return [
        {
            "engine": "omnivoice",
            "default_model": "k2-fsa/OmniVoice",
            "languages": ["hu", "en", "es", "de", "other OmniVoice language codes"],
            "voice_type": "voice design or reference recording",
        },
        {
            "engine": "zonos",
            "default_model": "Zyphra/ZONOS3-Mini",
            "languages": ["hu", "en", "es", "de", "other ZONOS language codes"],
            "voice_type": "preset voice IDs or reference recording",
        },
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
            "engine": "supertonic",
            "default_model": "Supertone/supertonic-3 (via supertonic package)",
            "languages": ["hu", "en", "es", "de", "other Supertonic language codes"],
            "voice_type": "preset voice IDs",
        },
        {
            "engine": "f5",
            "default_model": "sarpba/F5-TTS_hun",
            "languages": ["hu (Hungarian)", "other depending on model"],
            "voice_type": "model-specific Hungarian TTS (F5)",
        },
    ]


def list_engine_voices(name: str) -> list[dict[str, str]]:
    normalized = name.strip().lower()
    if normalized == "kokoro":
        return KOKORO_VOICES
    if normalized == "zonos":
        return ZONOS_VOICES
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
    if normalized in {"supertonic", "supertronic"}:
        return [
            {"id": f"{prefix}{i}", "gender": gender, "age": "adult", "notes": "built-in"}
            for prefix, gender in [("M", "male"), ("F", "female")]
            for i in range(1, 6)
        ]
    return []


def create_engine(name: str, style_prompt: str, **options):
    """Build the named engine. Text too long for GPU memory is split into smaller chunks."""
    from .gpu import FittedEngine

    return FittedEngine(_build_engine(name, style_prompt, **options))


def _build_engine(
    name: str,
    style_prompt: str,
    model_name: str | None = None,
    voice: str = "",
    speed: float = 1.0,
    lang_code: str = "a",
    language: str = "en",
    device: str | None = None,
    steps: int = 32,
    reference=None,
) -> BaseTTSEngine:
    normalized = name.strip().lower()
    if reference and normalized not in CLONING:
        raise ValueError("Reference recordings require OmniVoice or ZONOS.")
    if normalized == "omnivoice":
        from .omni import OmniVoiceEngine
        return OmniVoiceEngine(model_name, style_prompt, language, speed, steps, device, reference)
    if normalized == "zonos":
        if (model_name or "").startswith(("http://", "https://")):
            from .zonos_server import ZonosServerEngine
            return ZonosServerEngine(model_name, voice, style_prompt, language, speed, reference)
        if style_prompt.strip():
            raise ValueError("Voice controls need Zyphra's ZONOS server. Enter its address as the model, "
                             "such as http://127.0.0.1:1919, or clear the controls.")
        from .zonos import ZonosEngine
        return ZonosEngine(model_name, voice, language, speed, device, reference)
    if normalized == "parler":
        return ParlerEngine(model_name=model_name or "parler-tts/parler-tts-mini-v1", style_prompt=style_prompt, device=device)
    if normalized == "kokoro":
        return KokoroEngine(voice=voice or "af_heart", speed=speed, lang_code=lang_code, device=device)
    if normalized == "xtts":
        return XTTSEngine(
            model_name=model_name or "tts_models/multilingual/multi-dataset/xtts_v2",
            speaker=voice or "Ana Florence",
            language=language,
            device=device,
        )
    if normalized in {"supertonic", "supertronic"}:
        # Prefer the local `supertonic` package (official Python SDK). If that
        # fails and a Hugging Face model id was provided, fall back to the HF
        # transformers text-to-speech pipeline.
        try:
            return SupertronicEngine(
                model_name=model_name,
                device=device,
                voice=voice or "M1",
                speed=speed,
                language=language,
            )
        except RuntimeError:
            if model_name:
                return TransformersHFEngine(model_name=model_name, device=device)
            raise RuntimeError(
                "Engine 'supertonic' requires the local `supertonic` package, "
                "or a Hugging Face model id via --model. Example: --model owner/model-name"
            )

    if normalized in {"moss", "transformers", "hf"}:
        # Use transformers pipeline for these engines. Require model_name if unspecified.
        if not model_name:
            raise RuntimeError(
                f"Engine '{name}' requires a Hugging Face model id via --model. Example: --model owner/model-name"
            )
        return TransformersHFEngine(model_name=model_name, device=device)

    if normalized in {"f5", "f5-hun", "f5_tts", "f5-tts"}:
        # F5-TTS Hungarian models (e.g. sarpba/F5-TTS_hun) are typically
        # usable via the Hugging Face transformers/text-to-speech pipeline.
        # Accept an explicit --model to override the default HF id.
        model = model_name or "sarpba/F5-TTS_hun"
        return TransformersHFEngine(model_name=model, device=device)

    raise ValueError(
        f"Unknown engine '{name}'. See --list-models"
    )
