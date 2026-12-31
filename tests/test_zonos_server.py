from base64 import b64decode
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import threading
import unittest
from unittest.mock import patch
import wave

import numpy as np

from src.reference import VoiceReference
from src.tts_engines import create_engine

CONTROLS = {
    "sets": {"texture": {"space": "raw"}, "mood": {"space": "attnres_source"}, "delivery": {"space": "attnres_source"}},
    "ui": {"controls": [
        {"id": "raspy", "map": {"+": {"texture.raspy": 1}}},
        {"id": "emphasis", "map": {"+": {"delivery.emphasis": 4, "mood.arousal": 1}}},
        {"id": "arousal", "map": {"+": {"mood.arousal": 1}, "-": {"mood.arousal": -1}}},
    ]},
}


def recording(transcript=""):
    clip = BytesIO()
    with wave.open(clip, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes((np.sin(np.arange(32000) / 20) * 9000).astype("<i2").tobytes())
    return VoiceReference(clip.getvalue(), transcript or None)


class ServerTests(unittest.TestCase):
    """The client against a small stand-in for Zyphra's server."""

    def setUp(self):
        test = self
        self.requests, self.refusal, self.tokens = [], None, set()

        class Handler(BaseHTTPRequestHandler):
            def reply(self, body, status=200):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                test.tokens.add(self.headers["Authorization"])
                self.reply(json.dumps({
                    "/v2/capabilities": {"laci_languages": ["hu"]},
                    "/v2/speakers": {"speakers": [{"id": "default_1", "label": "Rupert en British M 1"}]},
                    "/v2/controls": CONTROLS}[self.path]).encode())

            def do_POST(self):
                test.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if test.refusal:
                    return self.reply(json.dumps({"detail": test.refusal}).encode(), 400)
                self.reply(recording().data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.address = f"http://127.0.0.1:{self.server.server_port}/"

    def engine(self, style="", **options):
        return create_engine("zonos", style, model_name=self.address, **{"language": "hu", **options})

    def test_built_in_voice(self):
        audio, rate = self.engine(voice="Rupert").synthesize("Szia.")
        self.assertEqual((audio.shape, audio.dtype, rate), ((32000,), np.float32, 16000))
        self.assertLessEqual(np.abs(audio).max(), 1)
        self.assertEqual(self.requests, [{"text": "Szia.", "language": "hu", "stream": False, "format": "wav",
                                          "laci": True, "speaker_embedding_id": "default_1"}])

    def test_unknown_voice(self):
        with self.assertRaisesRegex(ValueError, "no voice called Imogen"):
            self.engine(voice="Imogen")

    def test_clone_and_speed(self):
        ref = recording("x" * 20)  # 10 bytes a second.
        engine = self.engine(reference=ref, speed=.8, language="en")
        engine.synthesize("Hello.")
        sent = self.requests[0]
        self.assertEqual(b64decode(sent["speaker_audio_base64"]), ref.data)
        self.assertAlmostEqual(sent["condition_values"]["speaking_rate"], 8)
        self.assertEqual((sent["language"], sent["laci"]), ("en_us", False))
        self.assertNotIn("speaker_mode", sent)
        self.assertEqual(engine.voice_sample[2], "x" * 20)

    def test_controls(self):
        self.engine("raspy=2, arousal=-1.5").synthesize("Szia.")
        self.engine("emphasis=1, arousal=1").synthesize("Szia.")
        self.assertEqual(self.requests[0]["controls"], {"texture.raspy": 2, "mood.arousal": -1.5})
        self.assertEqual(self.requests[0]["speaker_mode"], "embedding")
        self.assertEqual(self.requests[1]["controls"], {"delivery.emphasis": 4, "mood.arousal": 2})
        self.assertNotIn("speaker_mode", self.requests[1])
        for bad, message in (("raspy", "name=amount"), ("nope=1", "Available: raspy"), ("raspy=-1", "not a voice control")):
            with self.assertRaisesRegex(ValueError, message):
                self.engine(bad)

    def test_controls_need_a_server(self):
        with self.assertRaisesRegex(ValueError, "need Zyphra's ZONOS server"):
            create_engine("zonos", "raspy=2")

    def test_errors_and_token(self):
        self.refusal = "text too long"
        with patch.dict("os.environ", ZONOS3_ACCESS_TOKEN="abc"):
            engine = self.engine()
        self.assertEqual(self.tokens, {"Bearer abc"})
        with self.assertRaisesRegex(RuntimeError, "text too long"):
            engine.synthesize("Szia.")
        with self.assertRaisesRegex(RuntimeError, "Cannot reach the ZONOS server"):
            create_engine("zonos", "", model_name="http://127.0.0.1:1")


if __name__ == "__main__":
    unittest.main()
