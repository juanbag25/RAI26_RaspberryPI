"""Backend STT «server»: Whisper large-v3-turbo en la GPU del LLM server.

Mismo modelo y prompt que Groq, pero local en el server del equipo
(`llm-server-rai-026/stt/`, puerto 8100), con la misma API que Groq/OpenAI:
la respuesta trae los segmentos con avg_logprob / no_speech_prob /
compression_ratio, así que los filtros de alucinaciones de
groq_transcriber.py se reusan tal cual.

Por qué: en las grabaciones reales del robot (benchmark 2026-12, ver
llm-server-rai-026/docs/AUDIO_BENCHMARK_2026-12.md) se equivoca en la mitad de
palabras que Groq (9 % vs 16,5 %) y tarda ~0,1 s en vez de ~0,7 s.

Si el server no contesta (WiFi, servicio caído) la frase se transcribe con
Groq y, por STT_SERVER_RETRY_S, las siguientes van directo a Groq sin esperar
otro timeout. El campo `stt_backend` de last_metrics dice cuál se usó.
"""

from __future__ import annotations

import io
import time
import types
import wave

import numpy as np

from config import LANGUAGE, SAMPLE_RATE, STT_PROMPT, STT_SERVER_RETRY_S, STT_SERVER_TIMEOUT_S, STT_SERVER_URLS
from groq_transcriber import GroqTranscriber
from log import dim, warn


def wav_bytes(audio_np: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.clip(audio_np * 32768.0, -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class ServerTranscriber(GroqTranscriber):
    """Transcribe en el server; si no anda, cae a Groq (la clase base)."""

    def __init__(self, urls: tuple[str, ...] = STT_SERVER_URLS, client=None, fallback: bool = True) -> None:
        self.urls = [u.rstrip("/") for u in urls]
        self._fallback_ok = fallback
        if fallback:
            super().__init__()  # cliente de Groq para el respaldo
        else:
            self.last_metrics = {}
        if client is None:
            import httpx

            client = httpx.Client(timeout=STT_SERVER_TIMEOUT_S)
        self._http = client
        self._down_until = 0.0
        self._good = 0  # índice de la URL que contestó la última vez
        dim("STT", f"server {', '.join(self.urls)} (respaldo: {'groq' if fallback else 'ninguno'})")

    def _post(self, data: bytes):
        order = self.urls[self._good:] + self.urls[:self._good]
        last_exc: Exception | None = None
        for url in order:
            try:
                r = self._http.post(f"{url}/v1/audio/transcriptions",
                                    files={"file": ("audio.wav", data, "audio/wav")},
                                    data={"language": LANGUAGE, "prompt": STT_PROMPT,
                                          "response_format": "verbose_json"})
                r.raise_for_status()
                self._good = self.urls.index(url)
                return r.json()
            except Exception as exc:  # noqa: BLE001 - red, timeout, 5xx
                last_exc = exc
        raise last_exc or RuntimeError("sin URLs")

    def available(self) -> bool:
        """¿Vale intentar el server? (False tras un fallo, por STT_SERVER_RETRY_S)."""
        return time.monotonic() >= self._down_until

    def transcribe(self, audio_np: np.ndarray, fallback: bool = True) -> tuple[str, float]:
        """`fallback=False`: si el server no contesta, "" en vez de Groq (las
        frases de dormido no gastan Groq, ver ASLEEP_STT)."""
        self.last_metrics = {}
        if self.available():
            t0 = time.monotonic()
            try:
                body = self._post(wav_bytes(audio_np))
            except Exception as exc:  # noqa: BLE001
                self._down_until = time.monotonic() + STT_SERVER_RETRY_S
                warn("STT", f"server no contesta ({type(exc).__name__}: {exc}); "
                     f"{'uso Groq' if self._fallback_ok else 'sin texto'} por {STT_SERVER_RETRY_S:.0f} s")
            else:
                result = types.SimpleNamespace(text=body.get("text", ""), segments=body.get("segments") or [])
                text = self._filter(result)
                conf = self._confidence(result)
                self.last_metrics = {**self._metrics(result, text), "stt_backend": "server",
                                     "server_ms": body.get("x_server_ms"),
                                     "rtt_ms": round((time.monotonic() - t0) * 1000, 1)}
                return text, conf
        if not (self._fallback_ok and fallback):
            return "", 0.0
        text, conf = super().transcribe(audio_np)
        self.last_metrics = {**self.last_metrics, "stt_backend": "groq"}
        return text, conf
