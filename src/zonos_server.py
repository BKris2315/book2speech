"""ZONOS3 through Zyphra's own server, which adds voice controls and a guard against skipped or repeated words.

Start it from https://github.com/Zyphra/ZONOS3-Mini and pass its address as the model name."""
from base64 import b64encode
from io import BytesIO
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave

import numpy as np

from .hungarian import spoken_numbers
from .reference import VoiceReference
from .tts_engines import BaseTTSEngine, ZONOS_VOICES

LANGUAGES = {"en": "en_us", "fr": "fr_fr", "pt": "pt_br", "zh": "cmn"}  # The rest use their plain code.
TYPICAL = 15.0  # Text bytes per second of an average voice.
TIMEOUT = 900  # Seconds. A long passage takes minutes on a processor.


class ZonosServerEngine(BaseTTSEngine):
    def __init__(self, address, voice, style_prompt, language, speed, reference: VoiceReference | None = None):
        if not 0 < speed <= 3:
            raise ValueError("Choose a positive speed up to 3.")
        self.address = address.rstrip("/")
        self.language = language
        self.voice_sample = None
        clip = reference.decode() if reference else None
        features = self.ask("/v2/capabilities")
        self.request = {"language": LANGUAGES.get(language, language), "stream": False, "format": "wav"}
        self.request["laci"] = self.request["language"] in features["laci_languages"]
        pace = TYPICAL
        if clip:
            self.request["speaker_audio_base64"] = b64encode(reference.data).decode()
            if reference.transcript:
                pace = len(reference.transcript.encode()) / (len(clip[0]) / clip[1])
                self.voice_sample = *clip, reference.transcript
        else:
            self.request["speaker_embedding_id"] = self.speaker(voice or ZONOS_VOICES[0]["id"])
        if speed != 1:
            self.request["condition_values"] = {"speaking_rate": pace * speed}
        if style_prompt.strip():
            self.request.update(self.controls(style_prompt))

    def ask(self, path, body=None):
        headers = {"Content-Type": "application/json"}
        if token := os.getenv("ZONOS3_ACCESS_TOKEN"):
            headers["Authorization"] = f"Bearer {token}"
        data = None if body is None else json.dumps(body).encode()
        try:
            with urlopen(Request(self.address + path, data, headers), timeout=TIMEOUT) as response:
                answer = response.read()
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise RuntimeError(f"The ZONOS server refused the request ({exc.code}): {detail}") from exc
        except (URLError, OSError) as exc:
            raise RuntimeError(f"Cannot reach the ZONOS server at {self.address}. Is it running?") from exc
        return answer if body is not None else json.loads(answer)

    def speaker(self, name):
        speakers = self.ask("/v2/speakers")["speakers"]
        for speaker in speakers:
            if name.casefold() in (speaker["id"], speaker["label"].replace("_", " ").split()[0].casefold()):
                return speaker["id"]
        raise ValueError(f"The ZONOS server has no voice called {name}.")

    def controls(self, text):
        """Turn "raspy=3, age=1" into the server's directions."""
        document = self.ask("/v2/controls")
        known = {control["id"]: control["map"] for control in document["ui"]["controls"]}
        doses = {}
        for item in filter(None, (part.strip() for part in text.split(","))):
            name, _, amount = (part.strip() for part in item.partition("="))
            try:
                amount = float(amount)
            except ValueError:
                raise ValueError(f"Write voice controls as name=amount, such as raspy=3, not “{item}”.") from None
            directions = known.get(name.lower(), {}).get("+" if amount >= 0 else "-")
            if directions is None:
                raise ValueError(f"“{item}” is not a voice control. Available: {', '.join(known)}. "
                                 "Only some accept a negative amount.")
            for direction, weight in directions.items():
                doses[direction] = doses.get(direction, 0) + weight * abs(amount)
        # Some directions move the speaker's fingerprint, which the usual cloning from raw audio does not use.
        raw = any(document["sets"][name.split(".")[0]]["space"] == "raw" for name in doses)
        return {"controls": doses, **({"speaker_mode": "embedding"} if raw else {})}

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if self.language == "hu":
            text = spoken_numbers(text)
        with wave.open(BytesIO(self.ask("/v2/generate", {**self.request, "text": text}))) as clip:
            audio = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
            if not len(audio):
                raise RuntimeError("The ZONOS server returned no speech for this passage.")
            return audio.astype(np.float32) / 32768, clip.getframerate()
