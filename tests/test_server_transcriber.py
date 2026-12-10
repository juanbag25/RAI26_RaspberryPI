"""Backend STT «server»: usa el server, filtra como Groq y cae a Groq si no contesta."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {"__init__": lambda self, *a, **k: None})


for _name in ("webrtcvad", "groq"):
    if _name not in sys.modules and importlib.util.find_spec(_name) is None:
        sys.modules[_name] = _Stub(_name)
os.environ["LOG_COLOR"] = "0"

import server_transcriber  # noqa: E402
from server_transcriber import ServerTranscriber  # noqa: E402


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class FakeClient:
    def __init__(self, body=None, fail=False):
        self.body, self.fail, self.calls = body, fail, []

    def post(self, url, files=None, data=None):
        self.calls.append(url)
        if self.fail:
            raise ConnectionError("sin red")
        return FakeResponse(self.body)


def seg(text, logprob=-0.2, no_speech=0.0, comp=1.2):
    return {"text": text, "avg_logprob": logprob, "no_speech_prob": no_speech, "compression_ratio": comp}


AUDIO = np.zeros(16000, dtype=np.float32)


class ServerTranscriberTest(unittest.TestCase):
    def make(self, client):
        t = ServerTranscriber(urls=("http://a:8100", "http://b:8100"), client=client, fallback=False)
        return t

    def test_uses_the_server_and_its_segments(self):
        c = FakeClient({"text": "Sentate.", "segments": [seg("Sentate.")], "x_server_ms": 70})
        t = self.make(c)
        text, conf = t.transcribe(AUDIO)
        self.assertEqual(text, "Sentate.")
        self.assertGreater(conf, 0.5)
        self.assertEqual(t.last_metrics["stt_backend"], "server")
        self.assertEqual(c.calls, ["http://a:8100/v1/audio/transcriptions"])

    def test_same_hallucination_filter_as_groq(self):
        c = FakeClient({"text": "Gracias.", "segments": [seg("Gracias.", logprob=-1.5, no_speech=0.9)]})
        text, _ = self.make(c).transcribe(AUDIO)
        self.assertEqual(text, "")

    def test_silence_dropped_even_if_whisper_is_sure(self):
        # Silero dice «no hay voz» (0.96) y Whisper inventa «Gracias.» seguro.
        c = FakeClient({"text": "Gracias.", "segments": [seg("Gracias.", logprob=-0.38, no_speech=0.96)]})
        self.assertEqual(self.make(c).transcribe(AUDIO)[0], "")
        c = FakeClient({"text": "Sentate.", "segments": [seg("Sentate.", logprob=-0.3, no_speech=0.13)]})
        self.assertEqual(self.make(c).transcribe(AUDIO)[0], "Sentate.")

    def test_server_down_backs_off_and_falls_back(self):
        c = FakeClient(fail=True)
        t = ServerTranscriber(urls=("http://a:8100",), client=c, fallback=True)
        called = []
        # respaldo: la transcripción de la clase base (Groq) sin red
        server_transcriber.GroqTranscriber.transcribe = lambda self, a: (called.append(1) or ("de groq", 0.8))
        text, _ = t.transcribe(AUDIO)
        self.assertEqual(text, "de groq")
        self.assertEqual(t.last_metrics["stt_backend"], "groq")
        t.transcribe(AUDIO)  # dentro de STT_SERVER_RETRY_S: no vuelve a probar el server
        self.assertEqual(len(c.calls), 1)
        self.assertEqual(len(called), 2)


if __name__ == "__main__":
    unittest.main()
