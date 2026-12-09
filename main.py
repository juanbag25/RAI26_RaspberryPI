import json
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

load_dotenv()

# Si stdout no es una terminal (systemd, nohup, `> log.txt`), Python bufferea
# por bloques y los prints aparecen minutos después o nunca. Forzar line
# buffering acá evita tener que acordarse de `python -u`.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

from collections import deque

import numpy as np

from audio_capture import LinuxAudioCapture
from battery import POWER_LOG_S, report_power
from config import (
    ATTENTION_LEVEL_RATIO,
    ATTENTION_LEVEL_RATIO_ARRAY,
    ASLEEP_STT,
    BACKEND,
    CTRL_PORT,
    DOA_MIN_IN_FOCUS,
    DOA_POLL_HZ,
    DOA_SPEAKER_SECTOR,
    DOA_TOLERANCE_DEG,
    FRAME_MS,
    GROQ_MODEL,
    BRAKE_PHRASES,
    LAUNCH_PHRASES,
    LAUNCH_UP_ORDER,
    LAUNCHER_PORT,
    MIC_MODE,
    MIX_TRIM_ENABLED,
    ORCH_EVENT_PREFIX,
    RESPEAKER_ENABLED,
    RESPEAKER_LED_BRIGHTNESS,
    RESPEAKER_PARAMS,
    SPEAK_BARGE_RATIO,
    SPEAK_LISTEN_MODE,
    SPEAK_STOP_PHRASES,
    SPEAKER_MIN_SIMILARITY_KNOWN,
    SPEAKER_MIN_SIMILARITY_NEW,
    STT_PROMPT,
    WAKE_ACK_DECIDE_MS,
    WAKE_DOA_WINDOW_S,
    WAKE_FOLLOW_SPEECH_MS,
    NAME_WAKE_MAX_NO_SPEECH,
    NAME_WAKE_MIN_LOGPROB,
    WAKE_MODE,
    WAKE_PHRASES,
    WAKE_WINDOW_S,
    WAKE_WORD_ENABLED,
)
from ctrl_server import SpeakMute, start_in_background
from doa import DoaFocus, DoaReading, in_any_sector, parse_sectors, to_robot_frame
from launch_request import LaunchRequest
from recorder import Recorder
from changelog import CHANGES
from log import (DEBUG, dbg, dim, drop, err, event, fmt, info, ok, perf, persist, run_id,
                 previous_run_end, warn)
import rai_perf
from mix_trim import MixContext, MixTrimmer, doa_by_segment
from respeaker import ReSpeaker
from speaker_id import SpeakerLock, load_embedder, load_memory
from vad import VoiceActivityDetector
from wake_clips import WakeClips
from wake_word import WakeWord, normalize

if BACKEND == "server":
    from server_transcriber import ServerTranscriber as Transcriber
elif BACKEND == "groq":
    from groq_transcriber import GroqTranscriber as Transcriber
elif BACKEND == "local":
    from transcriber import Transcriber
else:
    raise ValueError(f"Unknown BACKEND: {BACKEND!r} (expected 'server', 'groq' or 'local')")

Target_IP = "192.168.68.60"

# Timeout de conexion al orquestador: sin esto, socket.connect() usa el
# retry de TCP del SO (puede tardar minutos) si el host no responde ni
# rechaza ni acepta (IP vieja, firewall, WSL que cambio de IP al reiniciar
# el orquestador). Eso colgaba el hilo que lo llama indefinidamente.
# Es por IP: con varias (LAN + Tailscale) el peor caso es la suma.
ORCHESTRATOR_CONNECT_TIMEOUT_S = 1.5

# Si ninguna IP del orquestador contesta, durante este tiempo los envíos
# fallan al instante en vez de esperar el timeout de nuevo: si no, cada frase
# frena la cola de STT y las siguientes llegan viejas.
ORCHESTRATOR_RETRY_S = float(os.getenv("ORCHESTRATOR_RETRY_S", "5") or 5)

# Cada cuánto imprimir el resumen de "qué está viendo el mic" (0 = nunca).
# Es la línea a mirar cuando "se queda escuchando y no pasa nada".
HEARTBEAT_S = float(os.getenv("LOG_HEARTBEAT_S", "10") or 0)

# Si una utterance lleva más de esto esperando en la cola de STT, se descarta
# en vez de transcribirla: sin este tope, si STT+red tardan más que el ritmo
# al que habla la gente, se arma un backlog y el robot termina contestando
# cosas viejas mucho después de que se dijeron.
MAX_QUEUE_AGE_S = float(os.getenv("MAX_QUEUE_AGE_S", "4") or 4)

_NORMALIZED_PROMPT = normalize(STT_PROMPT)


def is_prompt_echo(text: str) -> bool:
    """Whisper devolvió (parte de) STT_PROMPT en vez de transcribir.

    Pasa con audio flojo o ruido: el modelo se agarra del prompt y lo repite.
    Sin este chequeo, ese eco despertaría al robot solo. Se piden >=4 palabras
    para no descartar frases cortas legítimas ("rai", "hola") que casualmente
    aparecen en el prompt.
    """
    normalized = normalize(text)
    return len(normalized.split()) >= 4 and normalized in _NORMALIZED_PROMPT


# --- NUEVA FUNCIÓN DE RED ---
def send_to_orchestrator(text: str, ip: str, port: int, *, quiet: bool = False) -> bool:
    """
    Envía el string al orquestador respetando el protocolo:
    [4 bytes de tamaño en Big Endian] + [N bytes del string]
    Devuelve True si se envió. `quiet` no loguea el envío exitoso (eventos
    de wake: la línea WAKE ya lo cuenta).
    """
    t0 = time.monotonic()
    try:
        encoded_text = text.encode('utf-8')

        # '!I' empaqueta un entero sin signo (I) de 32 bits en Big Endian (!)
        length_prefix = struct.pack('!I', len(encoded_text))

        # Abrimos el socket, enviamos y cerramos en cada mensaje (matchea
        # tcp_receiver.accept()), con timeout de conexión y de envío para no
        # quedarnos colgados si el orquestador no está realmente accesible
        # (antes usaba socket.connect() a secas, sin timeout: si el host no
        # respondía ni con un rechazo, se podía colgar minutos).
        with socket.create_connection(
            (ip, port), timeout=ORCHESTRATOR_CONNECT_TIMEOUT_S
        ) as s:
            s.settimeout(ORCHESTRATOR_CONNECT_TIMEOUT_S)
            s.sendall(length_prefix + encoded_text)
        elapsed = time.monotonic() - t0
        if quiet:
            dbg(f"enviado {text!r} a {ip}:{port} ({len(encoded_text)} B, {elapsed:.2f}s)", "NET")
        else:
            ok("NET", f"enviado «{text}» ({elapsed:.2f}s)")
        return True

    except ConnectionRefusedError:
        err("NET", f"{ip}:{port} rechazó la conexión (¿orquestador encendido?)")
    except socket.timeout:
        err("NET", f"timeout ({ORCHESTRATOR_CONNECT_TIMEOUT_S}s) conectando a "
            f"{ip}:{port} (¿IP correcta? ¿misma red? ¿firewall?)")
    except OSError as e:
        err("NET", f"no se pudo hablar con el orquestador en {ip}:{port}: {e}")
    return False
# -----------------------------


class OrchestratorLink:
    """A dónde mandar: una o varias IPs del orquestador (`ORCHESTRATOR_IP`
    separadas por coma, ej. LAN y Tailscale). Se usa la última que anduvo; si
    falla se prueban las otras y la que conteste queda como actual, así no hay
    que editar el .env cuando el orquestador cambia de red.

    Si no contesta ninguna, durante ORCHESTRATOR_RETRY_S los envíos fallan sin
    intentar (ver ORCHESTRATOR_RETRY_S).
    """

    def __init__(self, hosts: list[str], port: int) -> None:
        self.hosts = hosts
        self.port = port
        self._lock = threading.Lock()
        self._current = hosts[0]
        self._down_until = 0.0
        # Se llama con "texto"/"ack" (y el id del turno) cuando llegó algo
        # que debería hacer hablar al robot (SpeakMute.expect_reply: latencia
        # en el log y en la métrica pi.reply).
        self.on_reply_expected = None

    def reply_expected(self, kind: str, turn_id: str | None = None) -> None:
        if self.on_reply_expected is not None:
            self.on_reply_expected(kind, turn_id)

    def describe(self) -> str:
        return ", ".join(f"{h}:{self.port}" for h in self.hosts)

    def probe(self) -> bool:
        """¿Contesta el orquestador? Prueba todas las IPs ignorando el
        backoff, con un evento que el orquestador ignora (`ping`). Lo usa
        launch_request.py para no reiniciar un stack que ya corre."""
        for ip in [self._current] + [h for h in self.hosts if h != self._current]:
            if send_to_orchestrator(ORCH_EVENT_PREFIX + "ping", ip, self.port, quiet=True):
                with self._lock:
                    self._down_until = 0.0
                    self._current = ip
                return True
        return False

    def reset_backoff(self) -> None:
        """El orquestador acaba de levantar: reintentar ya."""
        with self._lock:
            self._down_until = 0.0

    def send(self, text: str, *, quiet: bool = False) -> bool:
        with self._lock:
            if time.monotonic() < self._down_until:
                dbg("orquestador caído hace poco: no reintento todavía", "NET")
                return False
            current = self._current
        for ip in [current] + [h for h in self.hosts if h != current]:
            if send_to_orchestrator(text, ip, self.port, quiet=quiet):
                with self._lock:
                    self._down_until = 0.0
                    if self._current != ip:
                        self._current = ip
                        ok("NET", f"orquestador ahora en {ip}:{self.port}")
                return True
        with self._lock:
            self._down_until = time.monotonic() + ORCHESTRATOR_RETRY_S
        warn("NET", f"orquestador inalcanzable ({self.describe()}): no reintento "
             f"por {ORCHESTRATOR_RETRY_S:g}s")
        return False

    def send_transcript(self, text: str, stt_confidence: float,
                        pi_latency_s: float | None = None,
                        turn_id: str | None = None) -> bool:
        """Envuelve una transcripción (texto + confianza del STT) en JSON. Los
        eventos de wake (`ORCH_EVENT_PREFIX`) NO pasan por acá: siguen yendo
        como string plano, que es como el orquestador los distingue de una
        transcripción.

        `pi_latency_s`: desde que el VAD cerró la frase hasta este envío
        (cola + STT + huella de voz). El orquestador sólo lo loguea, para
        ver de punta a punta cuánto tarda cada turno.

        `turn_id`: id del turno para las métricas de los tres equipos (lo
        sigue el orquestador y el LLM server, ver rai_perf.py); si no viene se
        crea uno."""
        turn_id = turn_id or rai_perf.new_turn_id()
        payload = {"text": text, "stt_confidence": stt_confidence, "turn_id": turn_id}
        if pi_latency_s is not None:
            payload["pi_latency_s"] = round(pi_latency_s, 3)
        if self.send(json.dumps(payload)):
            self.reply_expected("texto", turn_id)
            return True
        return False


def config_snapshot() -> dict:
    """Todos los knobs de config.py (MAYÚSCULAS, tipos simples) con el valor
    con que arrancó: para el log persistente, así cada análisis sabe con qué
    parámetros se midió. config.py no tiene secretos (la API key va por env)."""
    import config
    snap = {}
    for name in dir(config):
        if not name.isupper() or name.endswith("_PATH"):
            continue
        value = getattr(config, name)
        if isinstance(value, (bool, int, float, str)):
            snap[name] = value
        elif isinstance(value, (tuple, list)) and all(isinstance(v, (str, int, float)) for v in value):
            snap[name] = list(value)
        elif isinstance(value, dict):
            snap[name] = {str(k): v for k, v in value.items()}
    return snap


def _boot_uptime_s() -> float | None:
    """Segundos desde que arrancó la Pi (None fuera de Linux)."""
    try:
        with open("/proc/uptime") as f:
            return round(float(f.read().split()[0]), 1)
    except (OSError, ValueError, IndexError):
        return None


class Counters:
    """Totales del proceso, para el heartbeat."""

    def __init__(self) -> None:
        self.transcribed = 0    # llamadas a STT
        self.empty = 0          # STT devolvió vacío
        self.sent = 0           # mensajes que llegaron al orquestador
        self.send_failed = 0
        self.muted_frames = 0   # frames descartados por SPEAK_START
        self.unfocused = 0      # utterances más flojas que quien nos llamó
        self.wakes = 0          # disparos del spotter de audio
        self.asleep = 0         # utterances descartadas por estar dormido (modo audio)
        self.off_focus = 0      # utterances descartadas por dirección (DoA)
        self.barge_ins = 0      # órdenes de corte enviadas mientras el robot hablaba
        self.dropped_stale = 0  # utterances descartadas por vieja/atrasada en cola
        self.other_voice = 0    # utterances descartadas por voz distinta (speaker_id)
        self.mix_trimmed = 0    # frases mezcladas de las que se mandó sólo una parte


def transcribe_worker(
    audio_queue: "queue.Queue",
    transcriber,
    wake: WakeWord,
    orchestrator: OrchestratorLink,
    counters: Counters,
    speaker: SpeakerLock,
    text_wake: bool,
    launch: LaunchRequest,
    clips: WakeClips,
) -> None:
    """Consume utterances cerradas por el VAD y hace el trabajo lento (STT +
    red) fuera del hilo de captura de audio.

    Antes, transcribe() + send_to_orchestrator() corrían inline en el mismo
    loop que lee del stream de PortAudio: mientras esperaban a Whisper/Groq o
    a la conexión TCP, no se drenaban frames del mic y el buffer de captura
    se atrasaba/perdía contenido, sumando desfase a las respuestas del robot.

    Despierto, la huella de voz (speaker_id.py) se calcula en paralelo con
    Groq: no suma latencia, y si es otra voz se tira la transcripción.
    `text_wake`: sin spotter, el wake (y la referencia de voz) sale del texto,
    y también la frase de arranque («rai, arriba», ver launch_request.py).

    MIX_TRIM_ENABLED: una frase rechazada entera por dirección o por voz se
    juzga por tramos (mix_trim.py) y, si se puede, se transcribe sólo la
    parte de quien llamó.
    """
    judge_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker")
    mixer = MixTrimmer(speaker)

    def timed_judge(audio):
        t0 = time.monotonic()
        verdict = speaker.judge(audio)
        return verdict, time.monotonic() - t0

    def process(item, rec: dict) -> str:
        """Una utterance: STT + voz + wake + envío. Devuelve su destino
        (outcome del evento "stt" del log persistente) y va llenando `rec`."""
        # wake_prefix: la frase empieza con el «oye rai» que oyó el spotter
        # (la persona siguió hablando sin esperar el «Sí, dime»).
        # mix: contexto para recortar frases mezcladas (MIX_TRIM_ENABLED).
        # spot: lo que fue oyendo Vosk durante la frase (wake_spotter.take_heard).
        # asleep: la frase se cerró con el robot dormido (ASLEEP_STT): sólo
        # sirve si lo llama por su nombre.
        audio, level, queued_at, wake_prefix, mix, spot, asleep = item
        age = time.monotonic() - queued_at
        seconds = len(audio) / 16000.0
        rec.update(audio_s=round(seconds, 2), level=round(level, 5), age_s=round(age, 2),
                   wake_prefix=wake_prefix, awake=wake.is_awake(), asleep=asleep)
        if spot:
            rec["spot"] = spot
        if age > MAX_QUEUE_AGE_S:
            counters.dropped_stale += 1
            drop("STT", "vieja en cola", edad_s=f"{age:.1f}", nivel=level)
            return "vieja"
        # Recorte: lo que se manda es sólo una parte de la frase. Ya se
        # verificó contra quien llamó dentro de mixer.trim(), y no se suma a
        # la referencia de voz (los bordes pueden traer algo de la otra).
        trimmed = None
        if mix is not None and mix.doa_rejected:
            # La dirección la rechazó entera (hilo de captura): ¿hay un pedazo
            # que sí venga de quien llamó?
            trimmed = mixer.trim(audio, mix.doa_rejected, mix)
            rec.update(mix=trimmed.summary, doa=mix.doa_values)
            if trimmed.audio is None:
                counters.off_focus += 1
                if not trimmed.mixed:
                    drop("DOA", "fuera de foco", **mix.doa_values)
                return "fuera_de_foco"
            counters.mix_trimmed += 1
            audio = trimmed.audio
        pending = audio_queue.qsize()
        if pending:
            warn("STT", f"{pending} utterances esperando en cola (Groq lento?)")
        dbg(f"transcribiendo {seconds:.1f}s de audio...", "STT")
        # La frase del «oye rai» (wake_prefix) es la referencia misma: no se
        # compara. Dormido no hay referencia contra la cual comparar.
        judging = speaker.enabled and wake.is_awake() and not wake_prefix and trimmed is None
        verdict = judge_pool.submit(timed_judge, audio) if judging else None
        t0 = time.monotonic()
        if asleep and BACKEND == "server":
            # Dormido no se cae a Groq: sería pagar por la charla ajena.
            text, stt_confidence = transcriber.transcribe(audio, fallback=False)
        else:
            text, stt_confidence = transcriber.transcribe(audio)
        elapsed = time.monotonic() - t0
        counters.transcribed += 1
        rec.update(text=text, stt_s=round(elapsed, 3), conf=stt_confidence, stt_calls=1,
                   **(getattr(transcriber, "last_metrics", None) or {}))
        if verdict is not None:
            # spk_wait_s: lo que la huella de voz atrasó la frase (corre en
            # paralelo con Groq; si es > 0, la Pi es el cuello de botella).
            t_wait = time.monotonic()
            verdict, spk_s = verdict.result()
            rec.update(spk_s=round(spk_s, 3), spk_wait_s=round(time.monotonic() - t_wait, 3))
            rec.update(spk_sim=verdict.similarity, spk_ok=verdict.accepted,
                       spk_th=None if verdict.threshold is None else round(verdict.threshold, 3),
                       spk_why=verdict.why, spk_ref_s=round(speaker.ref_seconds(), 1),
                       voice=speaker.voice_label())
        if (text and MIX_TRIM_ENABLED and verdict is not None and not verdict.accepted
                and not (text_wake and wake.says_name(text))):
            # Otra voz en la frase entera: ¿hay un pedazo de quien llamó? La
            # transcripción entera no se loguea suelta: va dentro del bloque
            # MIX, y la línea STT de abajo es la del recorte.
            trimmed = mixer.trim(audio, f"otra voz sim={verdict.similarity:.2f}", mix,
                                 full_text=text)
            rec["mix"] = trimmed.summary
            if trimmed.audio is None:
                counters.other_voice += 1
                if not trimmed.mixed:
                    speaker.report(verdict, level)
                return "otra_voz"
            counters.mix_trimmed += 1
            audio = trimmed.audio
            verdict = None
            t0 = time.monotonic()
            text, stt_confidence = transcriber.transcribe(audio)
            elapsed = time.monotonic() - t0
            counters.transcribed += 1
            rec.update(text=text, stt_s=round(elapsed, 3), conf=stt_confidence, stt_calls=2,
                       **(getattr(transcriber, "last_metrics", None) or {}))
        if asleep and not wake.is_awake() and not text:
            counters.asleep += 1
            return "dormido"
        if not text:
            counters.empty += 1
            drop("STT", "Groq no devolvió texto (error arriba, o audio inaudible)",
                 audio_s=f"{len(audio) / 16000.0:.1f}", nivel=level)
            return "vacia"
        tag = (f"  [recortada {trimmed.kept_s:.1f}/{trimmed.total_s:.1f} s]"
               if trimmed is not None else "")
        info("STT", f"«{text}» ({elapsed:.2f}s, confianza={stt_confidence:.2f}){tag}")
        if is_prompt_echo(text):
            drop("STT", "eco del prompt de Whisper: es ruido, no habló nadie")
            return "eco_prompt"
        if asleep and not wake.is_awake():
            # Dormido (y el spotter no lo despertó mientras tanto): sólo pasa
            # si lo LLAMA por su nombre, y entonces es 100 % para él.
            metrics = getattr(transcriber, "last_metrics", None) or {}
            if not wake.says_name(text):
                counters.asleep += 1
                drop("WAKE", "dormido y no me llamó", texto=f"«{text}»")
                rec["clip"] = clips.save(audio, "dormido", spot=spot, text=text,
                                         level=round(level, 5))
                return "dormido"
            no_speech, logprob = metrics.get("no_speech_max"), metrics.get("logprob_min")
            if ((no_speech is not None and no_speech > NAME_WAKE_MAX_NO_SPEECH)
                    or (logprob is not None and logprob < NAME_WAKE_MIN_LOGPROB)):
                # Con audio flojo Whisper puede inventar «RAI» (está en el prompt).
                drop("WAKE", f"«{text}» nombra a RAI pero Whisper no está seguro",
                     no_speech=no_speech, logprob=logprob)
                return "nombre_dudoso"
            rec["name_wake"] = True
            info("WAKE", f"me llamaron por el nombre sin que lo oyera el spotter: «{text}»")
        if text_wake and launch.matches(text):
            # Modo texto: la frase sigue su camino (va al LLM con el resto).
            launch.request(text, order_on_up=False)
        if wake_prefix:
            text = wake.strip_wake(text)
            if not text:
                # Al final era sólo el nombre: ahora sí, «Sí, dime».
                dim("WAKE", "la frase era sólo el «oye rai»: pido el «Sí, dime»")
                wake.announce()
                return "solo_wake"
        if (verdict is not None and not verdict.accepted
                and text_wake and wake.says_name(text)):
            # Modo texto: otra persona que lo llama por su nombre toma el foco
            # (en modo audio eso lo decide el spotter, en handle_wake).
            info("SPK", f"otra voz (sim={verdict.similarity:.2f}) pero me llamó "
                 "por mi nombre: le paso el foco")
        elif verdict is not None and not speaker.report(verdict, level):
            counters.other_voice += 1
            return "otra_voz"
        # Wake word: hasta que lo llamen por su nombre, no sale nada de acá.
        wakes_before = wake.wake_count()
        window_before = wake.window_deadline()
        payload = wake.filter(text, level)
        if wake.wake_count() != wakes_before:
            # Esta frase lo despertó (modo texto, o «rai» dicho estando
            # despierto): su voz es la nueva referencia.
            speaker.lock(audio)
            rec["woke"] = True
            if not wake_prefix:
                # Whisper oyó el nombre: muestra para medir el spotter (si
                # `spot` no trae la frase, Vosk no la reconoció).
                rec["clip"] = clips.save(audio, "nombre", spot=spot, text=text,
                                         level=round(level, 5))
        elif payload and trimmed is None:
            # Para la memoria de voces sólo cuenta lo bien verificado: la
            # frase del wake o una aceptada con similitud alta.
            speaker.follow(audio, verdict.similarity if verdict is not None else None,
                           trusted=wake_prefix)
        if not payload:
            return "filtrada_wake"
        rec["sent_text"] = payload
        pi_latency_s = time.monotonic() - queued_at
        rec["pi_latency_s"] = round(pi_latency_s, 3)
        t_send = time.monotonic()
        sent = orchestrator.send_transcript(payload, stt_confidence, pi_latency_s,
                                            turn_id=rec["turn"])
        rec["send_s"] = round(time.monotonic() - t_send, 3)
        if sent:
            counters.sent += 1
            # No dormirse mientras el robot piensa la respuesta.
            wake.await_reply()
            return "enviada"
        counters.send_failed += 1
        if wake.wake_count() == wakes_before:
            # No llegó al robot: no cuenta como charla, la ventana no se
            # estira (si no, queda «despierto» hablando con nadie).
            wake.restore_window(window_before)
        return "envio_fallido"

    while True:
        item = audio_queue.get()
        if item is None:  # señal de shutdown
            return
        # Si mientras esperábamos se acumularon más utterances, sólo nos
        # importa la más nueva: si no, se responde tarde a algo que la
        # persona ya dio por perdido (y probablemente repitió).
        # Salvo que esta sea de dormido: puede ser el «hola RAI» que despierta
        # y la siguiente su orden; se procesan en orden (el STT del server
        # tarda ~0,1 s, la cola no crece).
        while not item[6]:
            try:
                newer = audio_queue.get_nowait()
            except queue.Empty:
                break
            if newer is None:  # señal de shutdown
                return
            if newer[6] and not item[6]:
                # Una de dormido (sólo vale si nombra a RAI) no le gana el
                # lugar a una de la conversación.
                counters.dropped_stale += 1
                event("stt", outcome="superada", asleep=True,
                      audio_s=round(len(newer[0]) / 16000.0, 2), level=round(newer[1], 5))
                continue
            if _doa_rejected(newer) and not _doa_rejected(item):
                # Una que la dirección rechazó (en cola sólo para intentar el
                # recorte) no le gana el lugar a una que sí pasó.
                counters.off_focus += 1
                drop("DOA", "fuera de foco", **newer[4].doa_values)
                event("stt", outcome="fuera_de_foco", audio_s=round(len(newer[0]) / 16000.0, 2),
                      level=round(newer[1], 5), doa=newer[4].doa_values)
                continue
            counters.dropped_stale += 1
            drop("STT", "superada por una más nueva en cola")
            event("stt", outcome="superada", audio_s=round(len(item[0]) / 16000.0, 2),
                  level=round(item[1], 5))
            item = newer
        # `turn`: id del turno (métricas de los tres equipos, rai_perf.py).
        rec: dict = {"turn": rai_perf.new_turn_id()}
        try:
            outcome = process(item, rec)
        except Exception as exc:  # noqa: BLE001 - que una frase rara no mate el hilo
            err("STT", f"error procesando la frase: {type(exc).__name__}: {exc}")
            outcome = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        event("stt", outcome=outcome, **rec)
        perf_utterance(outcome, rec, queued_at=item[2])


def perf_utterance(outcome: str, rec: dict, queued_at: float) -> None:
    """Métrica `pi.utterance` de una frase que procesó el worker: desde que el
    VAD la cerró hasta que se mandó (o se descartó), con el desglose. Sin
    texto: sólo su largo (ver R-AI-026/observability/PERF.md)."""
    sent_text = rec.get("sent_text")
    perf("pi.utterance", rai_perf.ms_since(queued_at), rec.get("turn"), outcome=outcome,
         audio_s=rec.get("audio_s"), queue_ms=rai_perf.to_ms(rec.get("age_s")),
         stt_ms=rai_perf.to_ms(rec.get("stt_s")), stt_calls=rec.get("stt_calls", 0),
         spk_ms=rai_perf.to_ms(rec.get("spk_s")), spk_wait_ms=rai_perf.to_ms(rec.get("spk_wait_s")),
         send_ms=rai_perf.to_ms(rec.get("send_s")), conf=rec.get("conf"),
         logprob_min=rec.get("logprob_min"), no_speech_max=rec.get("no_speech_max"),
         segs_drop=rec.get("segs_drop"), awake=rec.get("awake"), wake_prefix=rec.get("wake_prefix"),
         trimmed="mix" in rec, chars=None if sent_text is None else len(sent_text))


# Cada cuánto el emisor de eventos mira si se durmió (eso es tiempo que pasa,
# no un evento). Los wakes no esperan a este polling: `WakeWord.on_announce`
# despierta al emisor en el momento (ver OrchestratorEvents.kick).
WAKE_EVENT_POLL_S = 0.1


def _doa_rejected(item) -> bool:
    """¿La dirección rechazó esta frase entera? (en cola sólo para el recorte)"""
    mix = item[4]
    return mix is not None and bool(mix.doa_rejected)


_KICK = object()  # OrchestratorEvents.kick(): no es un evento, sólo despierta el loop


class OrchestratorEvents:
    """Eventos para el orquestador (`@@event:<nombre>`, mismo socket que el
    texto). La Pi no tiene parlante: así se entera el orquestador de que tiene
    que decir «Sí, dime» (awake), sonar el chime de dormirse (asleep), cortar
    lo que está diciendo (stop) o registrar la dirección (doa:<grados>).

    `awake` sale por CADA wake (`WakeWord.wake_seq`), también estando ya
    despierto: otra persona dijo «oye rai» y toma el foco. `asleep` sale al
    vencerse la ventana: no es un evento, es tiempo que pasa, por eso se mira
    por polling. Los envíos bloquean hasta el timeout si el orquestador no
    responde: corren en su propio hilo, en orden.
    """

    def __init__(self, wake: WakeWord, orchestrator: OrchestratorLink, on_asleep=None,
                 launch: LaunchRequest | None = None) -> None:
        self._wake = wake
        self._orchestrator = orchestrator
        self._on_asleep = on_asleep
        self._launch = launch
        self._queue: "queue.Queue[str]" = queue.Queue()

    def send(self, name: str) -> None:
        self._queue.put(name)

    def kick(self) -> None:
        """Hubo un wake: revisar ya, sin esperar el próximo polling."""
        self._queue.put(_KICK)

    def start(self) -> None:
        threading.Thread(target=self._run, name="orch-events", daemon=True).start()

    def _run(self) -> None:
        seen_seq = self._wake.wake_seq()
        was_awake = self._wake.is_awake()
        while True:
            try:
                name = self._queue.get(timeout=WAKE_EVENT_POLL_S)
            except queue.Empty:
                name = None
            if name is _KICK:
                name = None
            seq = self._wake.wake_seq()
            if seq != seen_seq:
                seen_seq = seq
                dim("WAKE", "aviso al orquestador: despierto («Sí, dime»)")
                self._post("awake")
            awake = self._wake.is_awake()
            if was_awake and not awake:
                info("WAKE", f"DORMIDO (pasaron {WAKE_WINDOW_S:.0f}s sin hablarme), aviso al orquestador")
                if self._on_asleep is not None:
                    self._on_asleep()
                self._post("asleep")
            was_awake = awake
            if name is not None:
                self._post(name)

    def _post(self, name: str) -> None:
        if self._launch is not None and self._launch.stack_starting():
            dim("WAKE", f"no aviso «{name}» al orquestador: el stack está arrancando")
            return
        t0 = time.monotonic()
        sent = self._orchestrator.send(ORCH_EVENT_PREFIX + name, quiet=True)
        if sent and name == "awake":
            self._orchestrator.reply_expected("ack")
        event("orch_ev", name=name, ok=sent, send_s=round(time.monotonic() - t0, 3))


class Spatial:
    """Dirección de la voz con el ReSpeaker (None-safe: sin array, todo pasa).

    Junta respeaker.py (lecturas de DoA) y doa.py (foco) para lo que main
    necesita: dirección del «oye rai», juicio de cada frase y LEDs.
    """

    def __init__(self, array: ReSpeaker | None) -> None:
        self.array = array
        self.focus = DoaFocus()
        self.speaker_sector = parse_sectors(DOA_SPEAKER_SECTOR)

    @property
    def enabled(self) -> bool:
        return self.array is not None and self.array.polling

    def angles(self, t0: float, t1: float) -> list[float]:
        """Ángulos (marco del robot) de las lecturas CON VOZ en [t0, t1]."""
        if not self.enabled:
            return []
        return [to_robot_frame(s.angle) for s in self.array.samples_between(t0, t1) if s.voice]

    def reading(self, t0: float, t1: float) -> DoaReading:
        return self.focus.summarize(self.angles(t0, t1))

    def from_speaker(self, t0: float, t1: float) -> bool:
        """¿La voz de [t0, t1] viene mayormente del parlante del robot?"""
        angles = self.angles(t0, t1)
        if not self.speaker_sector or len(angles) < 2:
            return False
        return sum(in_any_sector(a, self.speaker_sector) for a in angles) / len(angles) >= 0.5

    def leds_awake(self) -> None:
        if self.array is not None:
            self.array.leds_listen()

    def leds_asleep(self) -> None:
        if self.array is not None:
            self.array.leds_off()

    def on_asleep(self) -> None:
        self.focus.clear()
        self.leds_asleep()


def _deg(angle: float | None) -> str:
    return "?" if angle is None else f"{angle:.0f}°"


class BargeIn:
    """SPEAK_LISTEN_MODE=keyword: mientras el robot habla, el spotter sigue
    escuchando sólo las órdenes de corte. Para no cortarse solo con su propia
    voz, una detección vale si (1) no viene del sector del parlante y (2) en el
    último ~0.8 s hubo un pico SPEAK_BARGE_RATIO veces más fuerte que el nivel
    típico del parlante durante este mute (mediana de los frames anteriores)."""

    _RECENT_S = 0.8

    def __init__(self) -> None:
        self._levels: deque[float] = deque(maxlen=int(10_000 / FRAME_MS))  # ~10 s

    def reset(self) -> None:
        self._levels.clear()

    def feed(self, rms: float) -> None:
        self._levels.append(rms)

    def loud_enough(self) -> tuple[bool, float, float]:
        recent_n = max(1, int(self._RECENT_S * 1000 / FRAME_MS))
        levels = list(self._levels)
        if len(levels) <= recent_n + 5:
            return False, 0.0, 0.0
        recent, before = levels[-recent_n:], sorted(levels[:-recent_n])
        speaker = before[len(before) // 2]
        peak = max(recent)
        return peak >= speaker * SPEAK_BARGE_RATIO, peak, speaker


def heartbeat_worker(
    vad: VoiceActivityDetector,
    mute: SpeakMute,
    wake: WakeWord,
    spotter,
    spatial: Spatial,
    speaker: SpeakerLock,
    audio_queue: "queue.Queue",
    counters: Counters,
) -> None:
    """Cada HEARTBEAT_S imprime un resumen del estado del pipeline.

    Con esto se ve de un vistazo dónde se traba: `SIN AUDIO DEL MIC`, el mic
    no entrega audio; `sin voz` mientras hablás, webrtcvad no la detecta (¿mic
    equivocado?); `voz` sube pero `fuerte` queda en 0, el nivel no llega al
    umbral de apertura (subí la ganancia o bajá RMS_THRESHOLD); `utt desc` sin
    `ok`, mirá los `VAD ✗ DESCARTADO` de arriba. Sale en gris si todo está
    bien y en amarillo si detecta un problema.
    """
    last_muted = 0
    last_power = time.monotonic()
    while True:
        time.sleep(HEARTBEAT_S)
        st = vad.pop_stats()
        muted_delta, last_muted = counters.muted_frames - last_muted, counters.muted_frames
        got_frames = st.frames + muted_delta
        expected = int(HEARTBEAT_S * 1000 / FRAME_MS)

        problem = False
        parts: list[str] = []

        # 1. ¿Llega audio?
        if got_frames == 0:
            parts.append("SIN AUDIO DEL MIC")
            problem = True
        elif got_frames < expected * 0.8:
            parts.append(f"pocos frames: {got_frames} de ~{expected}")
            problem = True
        if muted_delta:
            parts.append(f"mute {muted_delta * FRAME_MS / 1000:.1f}s")

        # 2. ¿webrtcvad ve voz y llega al umbral de apertura?
        if st.speech_frames == 0:
            parts.append(f"sin voz (rms max {st.max_rms:.4f})")
        else:
            parts.append(f"voz {st.speech_frames * FRAME_MS / 1000:.1f}s, "
                         f"fuerte {st.loud_speech_frames * FRAME_MS / 1000:.1f}s")
        parts.append(fmt(ruido=vad.noise_floor, abre=vad.open_threshold(),
                         cerca=vad.near_threshold()))

        # 3. Utterances de la ventana.
        if st.opened or st.accepted or st.rejected:
            parts.append(f"utt ok={st.accepted} desc={st.rejected}"
                         + (" (una abierta)" if vad.in_speech else ""))
        if st.weak:
            parts.append(f"voz floja sin abrir x{st.weak}")
            problem = True

        # 4. Totales del proceso.
        totals = f"total stt={counters.transcribed} env={counters.sent}"
        if counters.empty:
            totals += f" vacías={counters.empty}"
        if counters.send_failed:
            totals += f" FALLIDAS={counters.send_failed}"
            problem = True
        if audio_queue.qsize():
            totals += f" cola={audio_queue.qsize()}"
        if counters.dropped_stale:
            totals += f" descartadas_viejas={counters.dropped_stale}"
        if counters.off_focus:
            totals += f" fuera_de_foco={counters.off_focus}"
        if counters.other_voice:
            totals += f" otra_voz={counters.other_voice}"
        if counters.mix_trimmed:
            totals += f" recortadas={counters.mix_trimmed}"
        if counters.barge_ins:
            totals += f" cortes={counters.barge_ins}"
        parts.append(totals)

        # 5. Estado.
        if mute.is_muted():
            parts.append("MUTE")
        if wake.is_awake():
            awake = "despierto"
            if spatial.enabled:
                awake += f" foco={_deg(spatial.focus.focus)}±{DOA_TOLERANCE_DEG:.0f}"
            if wake.min_level() > 0:
                awake += " " + fmt(nivel_ref=wake.focus_level(), minimo=wake.min_level())
            if speaker.enabled:
                ref_s = speaker.ref_seconds()
                awake += f" voz_ref={ref_s:.1f}s" if ref_s else " voz_ref=ninguna"
                known = speaker.voice_label()
                if known:
                    awake += f" ({known})"
            parts.append(awake)
        else:
            parts.append("dormido")
        if spatial.array is not None:
            if not spatial.enabled:
                parts.append("DoA CAÍDO")
                problem = True
            else:
                last = spatial.array.latest()
                if last is not None:
                    parts.append(f"doa {_deg(to_robot_frame(last.angle))}"
                                 f"{' voz' if last.voice else ''} ({spatial.array.poll_hz:.0f}/s)")
        if spotter is not None:
            sp = spotter.pop_stats()
            if sp.last_text:
                parts.append(f"spotter oyó «{sp.last_text}»")
            if sp.dropped:
                parts.append(f"spotter atrasado: {sp.dropped} frames perdidos (¿CPU?)")
                problem = True

        event("hb", frames=st.frames, muted_frames=muted_delta,
              speech_s=round(st.speech_frames * FRAME_MS / 1000, 2),
              loud_s=round(st.loud_speech_frames * FRAME_MS / 1000, 2),
              rms_max=round(st.max_rms, 5), rms_mean=round(st.mean_rms, 5),
              noise=round(vad.noise_floor, 5), open=round(vad.open_threshold(), 5),
              near=round(vad.near_threshold(), 5), opened=st.opened, accepted=st.accepted,
              rejected=st.rejected, weak=st.weak, awake=wake.is_awake(),
              muted=mute.is_muted(), queue=audio_queue.qsize(),
              voice=speaker.voice_label(), voice_ref_s=round(speaker.ref_seconds(), 1),
              totals=dict(vars(counters)))
        line = " · ".join(parts)
        if problem:
            warn("HB", line)
        else:
            dim("HB", line)
        if POWER_LOG_S > 0 and time.monotonic() - last_power >= POWER_LOG_S:
            last_power = time.monotonic()
            report_power()


def start_recorder(capture: LinuxAudioCapture) -> Recorder | None:
    """Grabación continua del mic (recorder.py), o None si está apagada, ya
    llegó al tope acumulado o no se pudo crear la carpeta."""
    import config
    if not config.RECORD_AUDIO:
        dim("REC", "grabación del mic apagada (RECORD_AUDIO=0)")
        return None
    multi = config.RECORD_CHANNELS == "all" and capture.is_array
    if config.RECORD_CHANNELS == "all" and not capture.is_array:
        warn("REC", "RECORD_CHANNELS=all sin el ReSpeaker: grabo mono")
    try:
        rec = Recorder(config.RECORD_DIR, max_bytes=int(config.RECORD_MAX_GB * 1e9),
                       channels=6 if multi else 1, sample_rate=config.SAMPLE_RATE,
                       segment_s=config.RECORD_SEGMENT_S, run=run_id(),
                       min_free_bytes=int(config.RECORD_MIN_FREE_GB * 1e9), frame_ms=FRAME_MS)
    except OSError as exc:
        warn("REC", f"no pude crear {config.RECORD_DIR} ({exc}): sin grabación")
        return None
    if not rec.start():
        return None
    capture.keep_multi = multi
    return rec


def main() -> None:
    # --- CONFIGURACIÓN DE RED ---
    # Lee la(s) IP(s) desde tu archivo .env, o usa una IP fija de respaldo.
    # Varias separadas por coma (ej. LAN,Tailscale): se usa la que conteste.
    ORCHESTRATOR_IP = os.getenv("ORCHESTRATOR_IP", Target_IP)  # <-- ¡Cambia esto por la IP de tu PC!
    ORCHESTRATOR_PORT = 9000
    orchestrator = OrchestratorLink(
        [h.strip() for h in ORCHESTRATOR_IP.split(",") if h.strip()] or [Target_IP],
        ORCHESTRATOR_PORT)

    log_dir = persist()
    prev = previous_run_end()
    info("MAIN", "=== STT Pi arrancando ===")
    if log_dir:
        dim("LOG", f"log persistente en {log_dir} (stt-AAAA-MM-DD.jsonl; ver log_report.py)")
    boot_uptime_s = _boot_uptime_s()
    if prev is not None:
        # Sin `exit`, la corrida anterior murió sin pasar por el finally:
        # apagón, desenchufe, kill -9 o cuelgue. boot_uptime_s chico = la Pi
        # también arrancó de cero.
        clean = prev.get("ev") == "exit"
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(prev.get("t", 0)))
        if clean:
            dim("MAIN", f"corrida anterior {prev.get('run')}: cerró bien ({prev.get('reason')}) {when}")
        else:
            warn("MAIN", f"corrida anterior {prev.get('run')} terminó SIN cierre; último "
                 f"registro {when} (apagón, desenchufe, kill -9 o cuelgue)"
                 + (f"; la Pi arrancó hace {boot_uptime_s:.0f}s" if boot_uptime_s is not None
                    and boot_uptime_s < 600 else ""))
        event("prev_run", run=prev.get("run"), last_t=prev.get("t"), clean=clean,
              reason=prev.get("reason"), last_ev=prev.get("ev"), last_tag=prev.get("tag"),
              boot_uptime_s=boot_uptime_s)
    started = time.monotonic()
    exit_reason = "fin"

    # systemctl stop/restart manda SIGTERM: tratarlo como Ctrl+C para que el
    # finally corra (aprende la conversación abierta, apaga los LEDs).
    def _on_sigterm(_signum, _frame):
        nonlocal exit_reason
        exit_reason = "sigterm"
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _on_sigterm)

    # Alimentación: tensión de entrada y flags de undervoltage de la Pi.
    report_power()

    dim("AUDIO", "dispositivos de audio:")
    LinuxAudioCapture.list_devices()

    # Mic opcional por .env (AUDIO_INPUT_DEVICE = índice de sounddevice).
    # Vacío = dispositivo default del sistema, igual que siempre en la Pi.
    device_env = os.getenv("AUDIO_INPUT_DEVICE", "").strip()
    audio_device = int(device_env) if device_env else None

    transcriber = Transcriber()
    vad = VoiceActivityDetector()
    capture = LinuxAudioCapture(device_id=audio_device)

    # Mic array: parámetros DSP + lecturas de dirección (DoA) por USB.
    info("AUDIO", f"MIC_MODE={MIC_MODE} "
         + ("(ReSpeaker: foco por dirección)" if MIC_MODE == "array" else "(mic común, mono)"))
    if MIC_MODE == "array" and not capture.is_array:
        warn("AUDIO", "MIC_MODE=array pero no encontré el ReSpeaker: uso el mic default "
             "como mono, con los umbrales *_ARRAY (¿era MIC_MODE=normal?)")
    array = ReSpeaker.open() if RESPEAKER_ENABLED else None
    if array is not None and not capture.is_array:
        warn("ARRAY", "el ReSpeaker está conectado pero el audio sale de otro mic "
             "(AUDIO_INPUT_DEVICE): su DoA no sirve para ese audio, lo ignoro")
        array = None
    if array is not None:
        array.apply_params(RESPEAKER_PARAMS)
        array.leds_brightness(RESPEAKER_LED_BRIGHTNESS)
        array.leds_off()
        array.start_polling(DOA_POLL_HZ)
        ok("ARRAY", f"ReSpeaker: foco por dirección activo (DoA a {DOA_POLL_HZ:.0f} Hz)")
    elif capture.is_array:
        warn("ARRAY", "audio del ReSpeaker pero sin control USB (pyusb/permisos, ver "
             "README): sin DoA ni parámetros DSP, foco sólo por nivel")
    spatial = Spatial(array)
    recorder = start_recorder(capture)
    # Huella de voz de quien despertó al robot (speaker_id.py).
    embedder = load_embedder()
    speaker = SpeakerLock(embedder, load_memory(embedder))
    if speaker.enabled:
        ok("SPK", "verificación de hablante activa: despierto, sólo escucho la voz "
           f"que me llamó (sim>={SPEAKER_MIN_SIMILARITY_NEW:g} voz nueva … "
           f"{SPEAKER_MIN_SIMILARITY_KNOWN:g} voz conocida)")

    wake = WakeWord(level_ratio=(ATTENTION_LEVEL_RATIO_ARRAY if spatial.enabled
                                 else ATTENTION_LEVEL_RATIO))
    counters = Counters()

    # Mute remoto: el orquestador avisa SPEAK_START/SPEAK_END mientras habla
    # y acá se descartan los frames, así el robot no se transcribe a sí mismo.
    # El SPEAK_END además renueva la ventana del wake word: el robot acaba de
    # contestar, lo natural es que le sigan hablando sin repetir el nombre.
    # El SPEAK_START congela la ventana mientras el robot habla (sólo corre
    # con el mic escuchando); BUSY_START/BUSY_END hacen lo mismo mientras el
    # robot hace una acción callada (pasos, postura, truco).
    mute = SpeakMute(on_speak_end=lambda: wake.resume("speak"),
                     on_speak_start=lambda: wake.pause("speak"))
    # Arranque por voz («rai, arriba»): el launcher de la Jetson corre
    # start_orchestrator.sh. Mientras arranca, la Pi vuelve a dormirse; al
    # terminar avisa ORCH_READY / LAUNCH_FAILED por el puerto de control.
    # LAUNCHER_IP vacío = las IPs del orquestador (con dev_orchestrator.sh,
    # la PC: sin launcher ahí, la frase queda como un «oye rai» común).
    launcher_ip = os.getenv("LAUNCHER_IP", "").strip() or ORCHESTRATOR_IP

    def on_launch_ready() -> None:
        orchestrator.reset_backoff()
        # El robot acaba de saludar con «¿qué hacemos hoy?»: se le puede
        # contestar sin decir «oye rai».
        wake.open_window()

    def on_launch_up(heard: str) -> None:
        # «rai, arriba» con el stack andando = la orden de pararse.
        if LAUNCH_UP_ORDER and orchestrator.send_transcript(LAUNCH_UP_ORDER, 1.0):
            wake.await_reply()

    launch = LaunchRequest([h.strip() for h in launcher_ip.split(",") if h.strip()],
                           LAUNCHER_PORT, LAUNCH_PHRASES if WAKE_WORD_ENABLED else (),
                           on_starting=wake.sleep, on_ready=on_launch_ready,
                           is_up=orchestrator.probe, on_up=on_launch_up)
    def on_busy(start: bool) -> None:
        if start:
            wake.pause("busy")
            dim("WAKE", "el robot hace una acción: la ventana no corre"
                if wake.paused() else "acción del robot (dormido: no despierto)")
        else:
            wake.resume("busy")
            dim("WAKE", "terminó la acción del robot")
        event("busy", start=start, awake=wake.is_awake())

    def on_silence() -> None:
        # «rai, silencio» (LLM `silence` -> SLEEP del orquestador): a dormir
        # ya. El aviso `asleep` (chime) lo manda OrchestratorEvents solo.
        was_awake = wake.is_awake()
        wake.sleep()
        events.kick()
        info("WAKE", "«silencio»: me duermo hasta el próximo «oye rai»")
        event("silence", was_awake=was_awake)

    start_in_background(CTRL_PORT, mute, handlers={"ORCH_READY": launch.ready,
                                                   "LAUNCH_FAILED": launch.failed,
                                                   "BUSY_START": lambda: on_busy(True),
                                                   "BUSY_END": lambda: on_busy(False),
                                                   "SLEEP": on_silence})
    orchestrator.on_reply_expected = mute.expect_reply
    dim("CTRL", f"espero SPEAK_START/SPEAK_END del orquestador en :{CTRL_PORT}")

    # Wake por audio: spotter local (Vosk). Si no puede arrancar, el robot
    # sigue funcionando con el wake por texto de siempre.
    barge_mode = SPEAK_LISTEN_MODE == "keyword"
    if SPEAK_LISTEN_MODE not in ("mute", "keyword"):
        warn("CTRL", f"SPEAK_LISTEN_MODE={SPEAK_LISTEN_MODE!r} desconocido, uso 'mute'")
        barge_mode = False
    spotter = None
    if WAKE_WORD_ENABLED and WAKE_MODE == "audio":
        try:
            from wake_spotter import WakeSpotter
            spotter = WakeSpotter(stop_phrases=SPEAK_STOP_PHRASES if barge_mode else (),
                                  launch_phrases=LAUNCH_PHRASES, brake_phrases=BRAKE_PHRASES)
        except Exception as exc:  # noqa: BLE001 - ImportError, modelo ausente...
            warn("SPOT", f"no pude arrancar el wake por audio ({type(exc).__name__}: {exc}); "
                 f"caigo a WAKE_MODE=text")
    elif WAKE_WORD_ENABLED and WAKE_MODE != "text":
        warn("SPOT", f"WAKE_MODE={WAKE_MODE!r} desconocido, uso 'text'")
    # Dormido también se transcribe (wake por nombre en el texto, ver config).
    asleep_stt = ASLEEP_STT == "always" or (ASLEEP_STT == "server" and BACKEND == "server")
    if ASLEEP_STT not in ("server", "always", "off"):
        warn("WAKE", f"ASLEEP_STT={ASLEEP_STT!r} desconocido, uso 'off'")

    if not WAKE_WORD_ENABLED:
        warn("WAKE", "wake word DESACTIVADO (WAKE_WORD_ENABLED=False): se envía todo")
    elif spotter is not None:
        info("WAKE", f"modo AUDIO: decí «{WAKE_PHRASES[0]}» y esperá el «Sí, dime» del robot; "
             + ("dormido igual transcribo y despierto si me llaman por el nombre; "
                if asleep_stt else "dormido no transcribo nada; ")
             + f"ventana {WAKE_WINDOW_S:.0f}s")
    else:
        info("WAKE", f"modo TEXTO: llamame por el nombre («RAI, …», «hola RAI»); "
             f"ventana {WAKE_WINDOW_S:.0f}s")
    if barge_mode and spotter is None:
        warn("CTRL", "SPEAK_LISTEN_MODE=keyword necesita el spotter de audio: uso 'mute'")
        barge_mode = False
    elif barge_mode:
        info("CTRL", "mientras el robot habla escucho órdenes de corte: "
             + ", ".join(f"«{p}»" for p in SPEAK_STOP_PHRASES))
    if spotter is not None and BRAKE_PHRASES:
        info("CTRL", "freno por voz (siempre, sin LLM): "
             + ", ".join(f"«{p}»" for p in BRAKE_PHRASES[:2]))
    elif BRAKE_PHRASES:
        warn("CTRL", "sin spotter de audio no hay freno por voz (BRAKE_PHRASES)")
    if launch.enabled:
        info("LAUNCH", "con el stack apagado, " + " / ".join(f"«{p}»" for p in LAUNCH_PHRASES[:2])
             + f" lo arranca (launcher en {launch.describe()})")
    dim("MAIN", f"heartbeat cada {HEARTBEAT_S:.0f}s (LOG_HEARTBEAT_S), "
        f"debug {'ON' if DEBUG else 'off'} (LOG_DEBUG=1)")

    # STT + envío al orquestador corren en un hilo aparte (ver
    # transcribe_worker): son las dos operaciones lentas/bloqueantes del
    # pipeline y no deben frenar la lectura del stream de audio.
    audio_queue: "queue.Queue" = queue.Queue()
    clips = WakeClips()
    worker = threading.Thread(
        target=transcribe_worker,
        args=(audio_queue, transcriber, wake, orchestrator, counters,
              speaker, spotter is None, launch, clips),
        daemon=True,
    )
    worker.start()

    # Eventos al orquestador: él habla por el parlante de la Jetson («Sí,
    # dime» en cada wake, chime al dormirse). La Pi no emite sonido.
    def on_asleep() -> None:
        spatial.on_asleep()
        speaker.clear()

    events = OrchestratorEvents(wake, orchestrator, on_asleep=on_asleep, launch=launch)
    if WAKE_WORD_ENABLED:
        wake.on_announce = events.kick
        events.start()

    event("config", **config_snapshot(), git=rai_perf.git_version(__file__), host=socket.gethostname(),
          orchestrator=orchestrator.describe(), launcher=launch.describe(), vad_engine=vad.engine,
          spotter=spotter is not None, speaker=speaker.enabled,
          voices=[v.label for v in speaker.known_voices()], heartbeat_s=HEARTBEAT_S,
          max_queue_age_s=MAX_QUEUE_AGE_S, boot_uptime_s=boot_uptime_s, changes=CHANGES)
    # Con qué se midió (métricas perf-*: R-AI-026/observability/PERF.md).
    perf("config", backend=BACKEND, stt_model=(GROQ_MODEL if BACKEND == "groq" else "whisper-large-v3-turbo@server" if BACKEND == "server" else None),
         wake_mode=WAKE_MODE if WAKE_WORD_ENABLED else "off", spotter=spotter is not None,
         vad_engine=vad.engine, mic_mode=MIC_MODE, speaker=speaker.enabled,
         spk_sim_new=SPEAKER_MIN_SIMILARITY_NEW, spk_sim_known=SPEAKER_MIN_SIMILARITY_KNOWN,
         max_queue_age_s=MAX_QUEUE_AGE_S, boot_uptime_s=boot_uptime_s,
         changes=",".join(c["id"] for c in CHANGES))

    if HEARTBEAT_S > 0:
        threading.Thread(
            target=heartbeat_worker,
            args=(vad, mute, wake, spotter, spatial, speaker, audio_queue, counters),
            daemon=True,
        ).start()

    def handle_wake(heard: str, now: float, announce: bool = True,
                    voice: "np.ndarray | None" = None,
                    level: float | None = None) -> bool:
        """El spotter oyó la frase de wake. Despierta (o pasa el foco a quien
        la dijo) y fija la dirección. False si no corresponde atenderla.
        `announce=False`: el «Sí, dime» lo decide el loop (WAKE_ACK_DECIDE_MS).
        `voice`: audio del «oye rai» para la huella de voz; None = no tocar la
        referencia (orden de corte: el audio trae la voz del robot).
        `level`: nivel de quien habló, si el VAD no lo sabe. Muteado el VAD no
        recibe frames y su nivel es 0: sin esto, un «oye rai» de corte nunca
        pasaba el filtro de traspaso (2026-10-16, ver changelog.py).
        Sin `level` y sin frase abierta en el VAD (el spotter disparó antes de
        que abriera, o justo después de que cerrara) se usa el p90 del RMS del
        último ~1.5 s: antes quedaba en 0 y el traspaso se rechazaba siempre
        como «lejano» (2026-11-06, los 12 wakes rechazados del 22/10 al 30/10)."""
        level_src = "dado"
        if level is None:
            level, level_src = vad.current_level(), "vad"
            if level <= 0 and recent_rms:
                level, level_src = float(np.percentile(recent_rms, 90)), "reciente"
        reading = spatial.reading(now - WAKE_DOA_WINDOW_S, now)
        if spatial.enabled and reading.n >= 2 and reading.blocked >= 0.6:
            drop("WAKE", f"«{heard}» desde un sector de ruido del robot",
                 dir=_deg(reading.direction))
            event("wake", heard=heard, accepted=False, reason="sector_ruido",
                  dir=reading.direction)
            perf("pi.wake", accepted=False, reason="sector_ruido", was_awake=wake.is_awake(),
                 level=round(level, 5))
            return False
        if wake.is_awake():
            # Traspaso: otra persona (o la misma) vuelve a llamarlo. Tiene que
            # sonar cerca (filtro general) o venir del foco actual: un «rai»
            # de fondo no se roba el robot.
            near = vad.near_threshold()
            same_place = (spatial.focus.focus is not None
                          and reading.in_focus >= DOA_MIN_IN_FOCUS)
            if level < near and not same_place:
                drop("WAKE", f"otro «{heard}» pero lejano: no cambio el foco",
                     nivel=level, umbral=near, dir=_deg(reading.direction))
                event("wake", heard=heard, accepted=False, reason="traspaso_lejano",
                      level=round(level, 5), level_src=level_src, near=round(near, 5))
                perf("pi.wake", accepted=False, reason="traspaso_lejano", was_awake=True,
                     level=round(level, 5))
                return False
        perf("pi.wake", accepted=True, reason=None, was_awake=wake.is_awake(),
             level=round(level, 5))
        event("wake", heard=heard, accepted=True, was_awake=wake.is_awake(),
              level=round(level, 5), level_src=level_src, near=round(vad.near_threshold(), 5),
              noise=round(vad.noise_floor, 5), in_speech=vad.in_speech,
              voice_s=None if voice is None else round(len(voice) / 16000.0, 2),
              dir=reading.direction if spatial.enabled else None)
        if voice is not None:
            clips.save(voice, "wake", spot=[heard], level=round(level, 5),
                       was_awake=wake.is_awake())
        old_focus = spatial.focus.focus
        wake.wake_from_audio(announce=announce)
        if voice is not None:
            speaker.lock(voice)
        if spatial.enabled:
            new_focus = reading.direction if reading.n >= 2 else None
            spatial.focus.lock(new_focus)
            if old_focus is not None and new_focus is not None:
                ok("DOA", f"NUEVO FOCO dir {_deg(old_focus)}→{_deg(new_focus)} "
                   f"({reading.n} lecturas)")
            else:
                ok("DOA", f"foco en {_deg(new_focus)} ({reading.n} lecturas con voz)")
            if new_focus is not None:
                events.send(f"doa:{new_focus:.0f}")
            spatial.leds_awake()
        return True

    barge = BargeIn()

    def brake(heard: str, now: float, *, speaking: bool) -> None:
        """«rai frena»: lo decide el spotter, no el LLM. Vale dormido o
        despierto; sólo se ignora si vino del parlante del robot."""
        if speaking and spatial.from_speaker(now - WAKE_DOA_WINDOW_S, now):
            drop("CTRL", f"«{heard}» (freno) vino del parlante del robot")
            event("brake", heard=heard, outcome="parlante", speaking=speaking)
            return
        ok("CTRL", f"FRENO «{heard}»")
        events.send("brake")
        if speaking:
            mute.note_stop()
        event("brake", heard=heard, outcome="freno", speaking=speaking)

    info("NET", f"orquestador en {orchestrator.describe()}")

    # «Oye rai» y después ¿siguió hablando? (ver WAKE_ACK_DECIDE_MS)
    # ack_pending_t: cuándo disparó el spotter, mientras se decide.
    # wake_utt_open: la utterance abierta empieza con el «oye rai» y trae la
    # orden: al cerrarse va entera a Whisper (y se le saca el nombre).
    ack_pending_t: float | None = None
    wake_utt_open = False
    # Último ~1.5 s de audio: huella del «oye rai» si el spotter dispara con
    # la utterance ya cerrada (si está abierta, se usa la utterance).
    recent_pcm: deque[bytes] = deque(maxlen=int(1500 / FRAME_MS))
    # RMS de esos mismos frames: nivel del «oye rai» cuando el VAD no tiene
    # la frase abierta (handle_wake).
    recent_rms: deque[float] = deque(maxlen=int(1500 / FRAME_MS))

    try:
        first_frame = True
        was_muted = False
        for af in capture.frames():
            frame = af.pcm
            if recorder is not None:
                # Todo, también muteado: la hora es la de pared, como el log.
                recorder.push(af.multi or frame, time.time())
            if first_frame:
                first_frame = False
                ok("AUDIO", "primer frame del mic: escuchando")
            # El robot está hablando: ignorar audio (evita el autoescucha).
            if mute.is_muted():
                if not was_muted:
                    was_muted = True
                    barge.reset()
                    # Lo que quedó a medio decir cuando el robot arrancó a
                    # hablar es viejo: no dejar que se cierre (y se envíe)
                    # recién al desmutear.
                    vad.discard_open_utterance()
                    ack_pending_t = None
                    wake_utt_open = False
                    # Utterances que ya se habían cerrado y encolado antes de
                    # este mute también son viejas: sin esto, se transcriben
                    # y mandan igual, recién cuando el robot ya terminó de
                    # hablar, como si fueran del turno actual.
                    drained = 0
                    while True:
                        try:
                            audio_queue.get_nowait()
                        except queue.Empty:
                            break
                        drained += 1
                    if drained:
                        counters.dropped_stale += drained
                        info("MAIN", f"{drained} utterance(s) en cola descartada(s) "
                             "por mute (robot empezó a hablar)")
                counters.muted_frames += 1
                if spotter is not None and not barge_mode and BRAKE_PHRASES:
                    # Sin barge-in el spotter igual escucha, sólo para frenar.
                    spotter.feed(frame)
                    heard = spotter.take_detection()
                    if heard and spotter.is_brake(heard):
                        brake(heard, af.t, speaking=True)
                    continue
                if barge_mode:
                    # Orden de corte: el spotter sigue oyendo mientras habla.
                    barge.feed(af.rms if af.rms is not None else vad.frame_rms(frame))
                    spotter.feed(frame)
                    heard = spotter.take_detection()
                    if heard and spotter.is_brake(heard):
                        brake(heard, af.t, speaking=True)
                    elif heard:
                        loud, peak, robot_level = barge.loud_enough()
                        rewake = None
                        if spatial.from_speaker(af.t - WAKE_DOA_WINDOW_S, af.t):
                            outcome = "parlante"
                            drop("CTRL", f"«{heard}» vino del parlante del robot")
                        elif not loud:
                            outcome = "flojo"
                            drop("CTRL", f"«{heard}» no se destaca sobre la voz del robot",
                                 pico=peak, parlante=robot_level, factor=SPEAK_BARGE_RATIO)
                        else:
                            outcome = "corte"
                            counters.barge_ins += 1
                            ok("CTRL", f"ORDEN DE CORTE «{heard}» " + fmt(pico=peak, parlante=robot_level))
                            events.send("stop")
                            mute.note_stop()
                            # «oye rai» en vez de «para rai»: además re-despierta
                            # (el orquestador contesta «Sí, dime»). El nivel es
                            # el pico que ya pasó loud_enough (el VAD, muteado,
                            # da 0).
                            if not spotter.is_stop(heard):
                                rewake = handle_wake(heard, af.t, level=peak)
                                if rewake:
                                    counters.wakes += 1
                        event("barge", heard=heard, outcome=outcome, peak=round(peak, 5),
                              robot=round(robot_level, 5), rewake=rewake,
                              speaking_s=mute.speaking_s())
                continue
            was_muted = False
            recent_pcm.append(frame)
            recent_rms.append(af.rms if af.rms is not None else vad.frame_rms(frame))
            if spotter is not None:
                spotter.feed(frame)
                heard = spotter.take_detection()
                if heard and spotter.is_brake(heard):
                    brake(heard, af.t, speaking=False)
                    # «rai frena» no va a Whisper/LLM: ya está resuelto.
                    vad.discard_open_utterance(reason="era la orden de freno")
                    ack_pending_t = None
                    wake_utt_open = False
                # Las órdenes de corte sólo valen mientras el robot habla.
                elif heard and not spotter.is_stop(heard):
                    voice = vad.open_audio()
                    if voice is None:
                        voice = (np.frombuffer(b"".join(recent_pcm), dtype=np.int16)
                                 .astype(np.float32) / 32768.0)
                    is_launch = spotter.is_launch(heard)
                    if is_launch:
                        launch.expect()
                    if handle_wake(heard, af.t, announce=False, voice=voice):
                        counters.wakes += 1
                        wake_utt_open = False
                        if is_launch:
                            # «rai, arriba»: con el stack caído lo arranca;
                            # levantado es la orden «arriba» (pararse), que
                            # manda launch_request. Sin «Sí, dime».
                            launch.request(heard)
                            vad.discard_open_utterance(reason="era «rai arriba»")
                            ack_pending_t = None
                        else:
                            # No se tira la utterance: si la persona sigue de
                            # largo ("oye rai, sentate"), la orden ya empezó
                            # acá y cortarla se comía la primera palabra. Se
                            # marca y en WAKE_ACK_DECIDE_MS se decide (abajo).
                            # (Del 23/10 al 13/11 esto quedó por error bajo el
                            # `elif is_launch` y el «Sí, dime» casi no salía.)
                            if vad.mark():
                                ack_pending_t = af.t
                            else:
                                ack_pending_t = None
                                wake.announce()
                    elif is_launch:
                        launch.cancel()
            opened_before = vad.in_speech
            closed, audio = vad.process_frame(frame, af.rms, af.t)
            if spotter is not None and vad.in_speech and not opened_before:
                spotter.take_heard()  # arranca una frase: lo de antes no es de ella
            if ack_pending_t is not None:
                if closed or not vad.in_speech:
                    # Se cerró antes de decidir: era sólo el nombre.
                    ack_pending_t = None
                    wake.announce()
                    if closed:
                        dim("WAKE", "era sólo el «oye rai», no lo transcribo")
                        continue
                elif af.t - ack_pending_t >= WAKE_ACK_DECIDE_MS / 1000.0:
                    ack_pending_t = None
                    follow_ms = vad.speech_ms_since_mark()
                    if follow_ms >= WAKE_FOLLOW_SPEECH_MS:
                        wake_utt_open = True
                        info("WAKE", f"siguió hablando tras el «oye rai» ({follow_ms} ms de voz): "
                             "mando la frase entera, sin «Sí, dime»")
                    else:
                        wake.announce()
                        vad.discard_open_utterance(
                            reason="era el «oye rai», no hace falta transcribirlo")
            # Mientras le están hablando no se duerme: si la ventana vence a
            # mitad de frase, al cerrarla se descartaría por "dormido".
            if vad.in_speech:
                wake.refresh()
            wake_prefix = False
            if wake_utt_open and not vad.in_speech:
                # La frase del «oye rai» terminó: si el VAD la rechazó, igual
                # está despierto, así que «Sí, dime» y que repita la orden.
                wake_prefix, wake_utt_open = True, False
                if not closed:
                    wake.announce()
            if closed and audio is not None:
                level = vad.last_level
                spot = spotter.take_heard() if spotter is not None else []
                # Modo audio, dormido: con ASLEEP_STT la frase va igual a
                # Whisper (en el server) por si lo llaman por el nombre; si
                # no, como antes, sólo el spotter escucha.
                asleep = spotter is not None and not wake.is_awake()
                if asleep and asleep_stt and (BACKEND != "server" or transcriber.available()):
                    # Dormido igual se transcribe: Whisper oye el nombre
                    # mejor que Vosk de lejos (el worker decide).
                    audio_queue.put((audio, level, time.monotonic(), False, None, spot, True))
                    continue
                if asleep:
                    counters.asleep += 1
                    drop("WAKE", f"dormido: no transcribo hasta oír «{WAKE_PHRASES[0]}»",
                         nivel=level)
                    clip = clips.save(audio, "dormido", spot=spot, level=round(level, 5))
                    event("stt", outcome="dormido", level=round(level, 5),
                          audio_s=round(len(audio) / 16000.0, 2), spot=spot, clip=clip)
                    continue
                # Recorte de frases mezcladas: la dirección por tramo se lee
                # ahora, mientras las lecturas siguen en el buffer del array.
                mix = None
                if MIX_TRIM_ENABLED and wake.is_awake() and not wake_prefix:
                    doa_segs = (doa_by_segment(spatial.angles, spatial.focus,
                                               vad.last_span[0], len(audio))
                                if spatial.enabled and vad.last_span is not None else None)
                    mix = MixContext(doa_segs, spatial.focus.focus)
                # Dirección: ¿viene de quien lo llamó? (y nunca de un sector
                # de ruido propio del robot). Sin array, no decide nada.
                if spatial.enabled and vad.last_span is not None:
                    reading = spatial.reading(*vad.last_span)
                    accepted, why = spatial.focus.judge(reading)
                    if not accepted and mix is not None and why == "fuera de foco":
                        # No se tira todavía: el hilo de STT intenta quedarse
                        # con los tramos de quien llamó (y loguea el bloque MIX).
                        mix.doa_rejected = f"dirección: {reading.in_focus:.0%} en foco"
                        mix.doa_values = dict(
                            dir=_deg(reading.direction),
                            foco=f"{_deg(spatial.focus.focus)}±{DOA_TOLERANCE_DEG:.0f}",
                            en_foco=f"{reading.in_focus:.0%}", lecturas=reading.n)
                    elif not accepted:
                        counters.off_focus += 1
                        drop("DOA", why, dir=_deg(reading.direction),
                             foco=f"{_deg(spatial.focus.focus)}±{DOA_TOLERANCE_DEG:.0f}",
                             en_foco=f"{reading.in_focus:.0%}", lecturas=reading.n)
                        event("stt", outcome="fuera_de_foco", level=round(level, 5),
                              dir=reading.direction, focus=spatial.focus.focus,
                              in_focus=round(reading.in_focus, 2), readings=reading.n)
                        continue
                    elif wake.is_awake() and reading.n >= 2:
                        spatial.focus.follow(reading.direction)
                    dbg(f"dirección {_deg(reading.direction)} ({why}, "
                        f"{reading.in_focus:.0%} en foco, {reading.n} lecturas)", "DOA")
                # Atención por nivel (sin array): despierto, sólo lo que llega
                # al nivel de esta conversación (el fondo no gasta Whisper).
                if not wake.accepts_level(level):
                    counters.unfocused += 1
                    event("stt", outcome="nivel_atencion", level=round(level, 5),
                          min_level=round(wake.min_level(), 5),
                          audio_s=round(len(audio) / 16000.0, 2))
                    continue
                audio_queue.put((audio, level, time.monotonic(), wake_prefix, mix, spot, False))

    except KeyboardInterrupt:
        if exit_reason == "fin":
            exit_reason = "ctrl_c"
        info("MAIN", "Stopped.")
    except BaseException as exc:
        exit_reason = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        # Marca de cierre limpio: si falta, el próximo arranque avisa (prev_run).
        event("exit", reason=exit_reason, ran_s=round(time.monotonic() - started, 1),
              totals=dict(vars(counters)))
        if recorder is not None:
            recorder.close()
        # Aprende la conversación abierta antes de salir (Ctrl+C, systemd).
        speaker.close()
        if array is not None:
            array.stop_polling()
            array.leds_off()


if __name__ == "__main__":
    main()
