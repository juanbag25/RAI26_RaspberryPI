import os

from dotenv import load_dotenv

from log import warn

# Los knobs de tuning se pueden pisar desde .env sin tocar código (útil
# para calibrar en la Pi por SSH). main.py ya llama load_dotenv(); acá se
# repite para que mic_level.py y cualquier script suelto vean lo mismo.
load_dotenv()


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        warn("CONFIG", f"{name}={raw!r} no es un número: uso {default}")
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on", "si", "sí")


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return default if raw is None else raw.strip()


def _env_mic_float(name: str, default: float, array_default: float) -> float:
    """Knob de NIVEL que depende del mic: la escala del ReSpeaker (mics
    crudos) es ~10 dB más baja que la del mic común, así que cada modo tiene
    su valor. En modo array se lee `<NAME>_ARRAY`; en modo normal, `<NAME>`."""
    if MIC_MODE == "array":
        return _env_float(f"{name}_ARRAY", array_default)
    return _env_float(name, default)


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Lista separada por comas en .env ("oye rai, oye ray")."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


SAMPLE_RATE = 16000
FRAME_MS = 30

# --- Micrófono ----------------------------------------------------------------
# "normal": mic USB común, mono, omnidireccional (default; el foco lo hacen el
#           nivel y el wake word).
# "array":  ReSpeaker USB Mic Array v2.0: foco por dirección (DoA), DSP del
#           chip, LEDs. Ver "Mic array" más abajo.
# Los umbrales de nivel (RMS_THRESHOLD, NEAR_RMS_THRESHOLD, NEAR_SNR_RATIO,
# NOISE_FLOOR_MAX) tienen un valor por modo: en .env, el del array lleva el
# sufijo _ARRAY (NEAR_RMS_THRESHOLD_ARRAY=...). Así se cambia de mic tocando
# sólo MIC_MODE.
MIC_MODE = _env_str("MIC_MODE", "normal").lower()
if MIC_MODE not in ("normal", "array"):
    warn("CONFIG", f"MIC_MODE={MIC_MODE!r} desconocido (normal|array): uso normal")
    MIC_MODE = "normal"
if os.getenv("RESPEAKER_ENABLED", "").strip():
    warn("CONFIG", "RESPEAKER_ENABLED ya no se usa: elegí el mic con MIC_MODE=normal|array")

# Backend STT: "server" (Whisper large-v3-turbo en la GPU del LLM server,
# default desde 2026-12-04; si no contesta cae a Groq), "groq" (Groq cloud
# API) o "local" (faster-whisper en CPU). Ver server_transcriber.py.
BACKEND = _env_str("BACKEND", "server").lower()

# --- Backend server (llm-server-rai-026/stt/) --------------------------------
# URLs del servicio, se prueba en orden (Tailscale primero: la LAN del server
# es DHCP y cambia). Si ninguna contesta, la frase va a Groq y las siguientes
# también durante STT_SERVER_RETRY_S, sin esperar otro timeout.
STT_SERVER_URLS = _env_list("STT_SERVER_URLS", ("http://100.104.86.8:8100",))
STT_SERVER_TIMEOUT_S = _env_float("STT_SERVER_TIMEOUT_S", 3.0)
STT_SERVER_RETRY_S = _env_float("STT_SERVER_RETRY_S", 30.0)

# --- Backend local (faster-whisper) ------------------------------------------
# Opciones: "tiny", "base", "small", "medium", "large-v3"
# Debe coincidir con una carpeta models/faster-whisper-<MODEL_SIZE>
MODEL_SIZE = "small"
COMPUTE_TYPE = "int8"

# --- Backend groq ------------------------------------------------------------
# Opciones: "whisper-large-v3-turbo" (default: decoder recortado, contesta
# más rápido) o "whisper-large-v3" (algo más preciso en español y en frases
# cortas tipo «sí»/«dale»). Si con turbo aparecen más transcripciones malas en
# log_report.py, volver con GROQ_MODEL=whisper-large-v3 en el .env.
# La API key se lee de la variable de entorno GROQ_API_KEY.
GROQ_MODEL = _env_str("GROQ_MODEL", "whisper-large-v3-turbo")

# --- Común -------------------------------------------------------------------
LANGUAGE = "es"
# Pista de vocabulario para Whisper (prompt / initial_prompt). Sirve para dos
# cosas: que escriba "RAI" y no "rai/ray/rey" (importante para el wake word) y
# que se sesgue al dominio en vez de alucinar.
# Además lleva el vocabulario de las órdenes que entiende el LLM server
# (app/models.py: posturas, movimiento, waypoints): Whisper se sesga a
# escribir "sentate" y no "sentarte/sé tate".
# Ojo: mantenerlo corto, como LISTA de palabras y SIN frases imperativas de
# ejemplo — con audio flojo Whisper tiende a devolver el prompt tal cual, y un
# "RAI, vení" alucinado sería un comando falso. Un eco de >=4 palabras seguidas
# del prompt se descarta (main.is_prompt_echo); el resto lo filtran las
# métricas de confianza (STT_MAX_NO_SPEECH_PROB y compañía).
# Sin rótulos tipo "Vocabulario:": con audio flojo Whisper devolvía la palabra
# rótulo sola («¡Vocabulario!», «Vocabulario, o xerray.», log del 2026-10-16) y
# como eco de 1-3 palabras pasaba el filtro. Por si se cuela igual, está en
# STT_HALLUCINATIONS.
STT_PROMPT = _env_str(
    "STT_PROMPT",
    "Conversación en español con RAI, un perro robot del ITBA: "
    "sentate, parate, levantate, caminá, avanzá, retrocedé, girá, frená, "
    "saludá, izquierda, derecha, adelante, atrás, aula, ascensor, entrada.",
)

# --- Filtro de alucinaciones (métricas de Whisper por segmento) ----------------
# Groq devuelve, con response_format=verbose_json, la confianza de cada
# segmento. Se descarta un segmento si Whisper cree que no hubo voz
# (no_speech_prob > STT_MAX_NO_SPEECH_PROB) y además no está seguro del texto
# (avg_logprob < STT_NO_SPEECH_LOGPROB): el criterio estándar de Whisper.
# También si el texto es muy poco probable (avg_logprob < STT_MIN_LOGPROB) o
# repetitivo (compression_ratio > STT_MAX_COMPRESSION, "sí sí sí sí...").
STT_MAX_NO_SPEECH_PROB = _env_float("STT_MAX_NO_SPEECH_PROB", 0.6)
STT_NO_SPEECH_LOGPROB = _env_float("STT_NO_SPEECH_LOGPROB", -0.7)
# Y con no_speech_prob por encima de esto se descarta aunque Whisper esté
# seguro del texto. Desde 2026-12-10 el STT del server lo calcula con Silero
# VAD (Whisper turbo no lo da): voz real 0.00-0.13, silencio/ruido ~0.92-0.96,
# y Whisper inventa «Gracias.» sobre silencio con logprob ~-0.4 (la regla de
# arriba lo dejaba pasar). 1.0 = desactivado.
STT_MAX_NO_SPEECH_ALONE = _env_float("STT_MAX_NO_SPEECH_ALONE", 0.8)
STT_MIN_LOGPROB = _env_float("STT_MIN_LOGPROB", -1.2)
STT_MAX_COMPRESSION = _env_float("STT_MAX_COMPRESSION", 2.4)
# Frases que Whisper inventa con silencio/ruido (vienen de los subtítulos con
# los que se entrenó). Se comparan normalizadas (minúsculas, sin acentos ni
# puntuación): si la frase entera es una de éstas, o CONTIENE una de las
# marcadas con "*" al principio, se descarta.
STT_HALLUCINATIONS = _env_list("STT_HALLUCINATIONS", (
    "gracias por ver", "gracias por ver el video", "gracias por mirar",
    "muchas gracias por ver", "suscribete", "no olvides suscribirte",
    "musica", "aplausos", "risas",
    "*amara org", "*subtitulos realizados por", "*subtitulado por",
    "*suscribete al canal", "*dale like", "*gracias por ver el video",
    # Eco del rótulo del STT_PROMPT viejo (ver arriba): nadie le dice esto al perro.
    "*vocabulario",
))

# --- Control de mute (aviso del orquestador) ----------------------------------
# Puerto donde este script escucha SPEAK_START / SPEAK_END del orquestador
# (= MIC_CTRL_PORT del orchestrator). Mientras el robot habla, el mic se
# silencia para no transcribirse a sí mismo.
CTRL_PORT = 9001
# Auto-desmute si se pierde el SPEAK_END (segundos).
MUTE_TIMEOUT_S = 30.0
# El mic sigue muteado este tiempo después del SPEAK_END: el SPEAK_END llega
# antes de que termine de sonar el parlante de la Jetson (y queda la cola de
# reverberación). Sin esto se transcribía el final del «Sí, dime» como «Sí.».
SPEAK_END_TAIL_S = 0.3
# BUSY_START / BUSY_END del orquestador: el robot está haciendo una acción
# callada (pasos, una postura, un truco). Mientras tanto la ventana de
# despierto no corre (igual que mientras habla). Tope por si se pierde el END.
BUSY_TIMEOUT_S = _env_float("BUSY_TIMEOUT_S", 90.0)

# Qué decide "¿esto es voz humana?" (el filtro de cercanía por nivel va
# encima en los dos casos):
#   "silero": red neuronal (silero_vad.py, onnxruntime, local en la Pi). No
#             confunde pasos, motores ni ventiladores con voz. Necesita
#             models/silero_vad.onnx (ver README); si falta, cae a webrtc.
#   "webrtc": webrtcvad, el de siempre (estadístico: el ruido le parece voz).
VAD_ENGINE = _env_str("VAD_ENGINE", "silero").lower()
# Probabilidad mínima de voz para Silero (0-1). Bajala (0.35) si se come el
# arranque de frases dichas bajo; subila (0.6) si todavía abre con ruido.
SILERO_THRESHOLD = _env_float("SILERO_THRESHOLD", 0.5)
SILERO_MODEL_NAME = _env_str("SILERO_MODEL_NAME", "silero_vad.onnx")
# Sólo para VAD_ENGINE=webrtc (0-3).
VAD_AGGRESSIVENESS = 3
# Silencio que cierra la frase: es tiempo muerto fijo en cada turno antes de
# que arranque el STT. Si corta a la gente que hace pausas largas, el
# orquestador igual junta los pedazos (UTTERANCE_MERGE_WINDOW_S); subilo
# (700) si aun así se parten demasiado.
SILENCE_MS = int(_env_float("SILENCE_MS", 500))
# De los SILENCE_MS de silencio que cierran la frase, cuánto se manda a
# Whisper. El resto se recorta: con cola larga de silencio/ruido Whisper
# tiende a inventar un final ("gracias", "...y nada").
TRAIL_SILENCE_KEEP_MS = int(_env_float("TRAIL_SILENCE_KEEP_MS", 250))
# Para CERRAR una utterance cuenta como silencio todo frame que no sea voz
# fuerte: webrtcvad solo, con ruido de fondo (ventiladores, motores, gente)
# dice "voz" casi todo el tiempo y la frase queda abierta para siempre. Un
# frame sigue la utterance si es voz Y su RMS llega a umbral_apertura × este
# factor. 1.0 = hace falta la misma fuerza que para abrir; bajalo si corta
# frases a la mitad cuando alguien baja la voz.
CLOSE_RMS_RATIO = _env_float("CLOSE_RMS_RATIO", 1.0)
# Además, relativo a la VOZ de la propia utterance: un frame sólo la sigue si
# llega a nivel_de_la_frase (p90 de su voz hasta ahora) × este factor. Con el
# robot caminando el ruido de motores/pasos está muy por debajo de quien le
# habla de cerca: eso cuenta como silencio y la frase cierra. Subilo (0.5) si
# el ruido sigue estirando frases; bajalo (0.2) si corta cuando bajás la voz.
# 0 = desactivado.
CONTINUE_LEVEL_RATIO = _env_float("CONTINUE_LEVEL_RATIO", 0.35)
# Tope de duración de una utterance: pasado esto se cierra igual y se evalúa
# (va a Groq si pasa el filtro). Red de seguridad por si el cierre no llega.
MAX_UTTERANCE_MS = int(_env_float("MAX_UTTERANCE_MS", 12000))
# Audio que se agrega ANTES de que el VAD abra. Con ONSET_SPEECH_FRAMES=3 el
# onset ya ocupa 90 ms: con 350 quedan ~260 ms para consonantes flojas del
# arranque ("s", "f", "p") que no llegan al umbral.
PRE_SPEECH_PADDING_MS = int(_env_float("PRE_SPEECH_PADDING_MS", 350))
# Duración mínima de voz real dentro de una utterance para enviarla a Whisper.
# Descarta golpes y falsos positivos cortos. 300 deja pasar un "sí"/"no"
# (respuestas cortas en la ventana de conversación); las alucinaciones las
# frena el filtro de confianza de arriba.
MIN_UTTERANCE_MS = int(_env_float("MIN_UTTERANCE_MS", 300))

# --- Umbrales de nivel (rechazo de campo lejano) -------------------------------
# Desde la fase 3 del plan de escucha a distancia (2026-12-09) el mic de
# conferencias (modo normal) NO filtra por volumen: decide Silero (voz sí/no).
# Los umbrales cortaban justo lo que se quiere (que lo llamen de lejos) y, según
# la fase 0, sacarlos sólo suma ~9 % de frases. Dormido sólo pasa lo que nombra
# a RAI; despierto, si la frase era para el robot lo juzga el LLM (`addressed`,
# fase 4). Se pueden volver a prender por .env (avisa al arrancar).
#
# Piso absoluto para abrir una utterance (audio normalizado [-1, 1]).
# (Éste y los tres siguientes van por modo de mic: en modo array se leen con
# sufijo _ARRAY, ver MIC_MODE; el array conserva sus valores.)
RMS_THRESHOLD = _env_mic_float("RMS_THRESHOLD", 0.0, 0.025)
# Nivel que la utterance tiene que alcanzar (percentil 90 de sus frames de voz)
# para contar como "de cerca". Antes era el knob principal (0.055).
NEAR_RMS_THRESHOLD = _env_mic_float("NEAR_RMS_THRESHOLD", 0.0, 0.025)
# Factor por encima del piso de ruido medido en vivo (antes 3; en la Pi, 1.2).
NEAR_SNR_RATIO = _env_mic_float("NEAR_SNR_RATIO", 0.0, 1.0)
# Frames de voz fuerte CONSECUTIVOS para abrir una utterance (30 ms c/u): evita
# que un golpe o una sílaba lejana abran la ventana.
ONSET_SPEECH_FRAMES = int(_env_float("ONSET_SPEECH_FRAMES", 3))
# Piso de ruido: EMA por frame descartado. Sube rápido, baja lento y está
# topeado para que un ruido fuerte no deje al robot sordo.
NOISE_FLOOR_INIT = 0.005
NOISE_FLOOR_ALPHA = 0.05
# Tope del piso. Con el robot caminando (motores, pasos) el fondo sube mucho:
# 0.05 deja que el umbral para abrir llegue a 0.05 × NEAR_SNR_RATIO = 0.15.
# Ojo: con ese ruido hay que hablarle más fuerte/cerca; si te ignora caminando,
# bajá NEAR_SNR_RATIO (2) antes que este tope.
NOISE_FLOOR_MAX = _env_mic_float("NOISE_FLOOR_MAX", 0.05, 0.05)
# Además el piso se estima SIEMPRE (también con una frase abierta) como el
# percentil 10 del RMS de esta ventana: al hablar siempre hay pausas, así que
# ese mínimo es el ruido. Sin esto, un ruido que arranca de golpe (el robot
# empieza a caminar) abre una frase antes de que el piso lo aprenda.
NOISE_WINDOW_MS = int(_env_float("NOISE_WINDOW_MS", 2000))

# --- Mic array: ReSpeaker USB Mic Array v2.0 (XVF-3000) -----------------------
# Sólo con MIC_MODE=array (si no está conectado, cae al mic mono). Firmware de 6
# canales: ch0 = audio procesado por el chip (beamforming + supresión de ruido
# + AGC) -> va al spotter y a Whisper; ch1-4 = mics crudos -> de ahí sale el
# NIVEL que usa el filtro de cercanía de vad.py, porque el AGC de ch0 levanta
# a la gente lejana (medido: ganancia 2-5x en 20 s) y rompería ese filtro.
# Ojo: la escala del nivel crudo es ~10 dB más baja que la de ch0 y que la
# del mic común: por eso los umbrales de nivel tienen su variante _ARRAY.
RESPEAKER_ENABLED = MIC_MODE == "array"
# Parámetros del DSP que se fijan en cada arranque (el chip los olvida al
# cortarle la alimentación). `python respeaker.py` lista todos. Se pueden
# pisar desde .env: RESPEAKER_PARAMS=AGCMAXGAIN=10,HPFONOFF=2
_RESPEAKER_DEFAULT_PARAMS = {
    # Sin referencia de parlante (el parlante está en la Jetson) el AEC no
    # tiene qué restar: apagado para que no meta artefactos.
    "ECHOONOFF": 0,
    # Pasa-altos 125 Hz: corta retumbe de motores/pasos sin tocar la voz.
    "HPFONOFF": 2,
    "STATNOISEONOFF": 1,      # ventiladores y ruido estacionario
    # Ruido no estacionario: apagado. Su supresión mete artefactos ("voz de
    # robot", sílabas comidas) que a Whisper le molestan más que el ruido.
    # Volver a 1 con RESPEAKER_PARAMS=NONSTATNOISEONOFF=1 si el fondo pesa más.
    "NONSTATNOISEONOFF": 0,
    "AGCONOFF": 1,
}


def _env_params(name: str, default: dict[str, float]) -> dict[str, float]:
    params = dict(default)
    for item in _env_str(name, "").split(","):
        key, sep, value = item.partition("=")
        if not sep:
            continue
        try:
            params[key.strip().upper()] = float(value)
        except ValueError:
            warn("CONFIG", f"{name}: {item!r} no es NOMBRE=número, lo ignoro")
    return params


RESPEAKER_PARAMS = _env_params("RESPEAKER_PARAMS", _RESPEAKER_DEFAULT_PARAMS)
# Lecturas de DoA por segundo (cada una son 2 consultas USB, ~2-25 ms).
DOA_POLL_HZ = _env_float("DOA_POLL_HZ", 20)
# Brillo del anillo de LEDs (0-31). Despierto: el firmware ilumina hacia la
# voz; dormido: apagado.
RESPEAKER_LED_BRIGHTNESS = int(_env_float("RESPEAKER_LED_BRIGHTNESS", 8))

# --- Foco espacial (DoA) ----------------------------------------------------------
# Al despertar, el robot fija la dirección de quien dijo «oye rai» y, mientras
# dure la ventana, sólo atiende frases que vengan de ahí (doa.py). Medido: con
# voz, ~2/3 de las lecturas caen sobre la persona y ~1/3 son reflexiones; por
# eso se exige una FRACCIÓN de lecturas en foco y no que toda la frase lo esté.
#
# Cuánto puede apartarse una lectura del foco y seguir contando como "en foco".
DOA_TOLERANCE_DEG = _env_float("DOA_TOLERANCE_DEG", 35)
# Fracción mínima de lecturas con voz dentro del foco para aceptar la frase.
# Bajala si el robot ignora al que lo llamó; subila si entran otras voces.
DOA_MIN_IN_FOCUS = _env_float("DOA_MIN_IN_FOCUS", 0.4)
# Con menos lecturas con voz que esto, la dirección no decide (se acepta):
# una frase cortita no se pierde por falta de datos.
DOA_MIN_SAMPLES = int(_env_float("DOA_MIN_SAMPLES", 4))
# Ancho del bin del histograma de direcciones (grados).
DOA_BIN_DEG = _env_float("DOA_BIN_DEG", 15)
# El foco sigue a la persona si se mueve (EMA circular por frase aceptada).
DOA_FOLLOW_ALPHA = _env_float("DOA_FOLLOW_ALPHA", 0.3)
# Ángulo del chip que corresponde al FRENTE del robot: lo que se resta para
# loguear/avisar en el marco del robot. Calibrar con `python mic_level.py --doa`
# hablándole de frente.
DOA_FORWARD_OFFSET_DEG = _env_float("DOA_FORWARD_OFFSET_DEG", 0)
# Sectores (marco del robot) donde hay ruido propio fijo: ventiladores,
# motores. Frases que vienen mayormente de ahí se descartan siempre. Formato
# "desde-hasta" separados por coma, cruzar 0° vale: "170-200,350-10".
# Se calibran con `mic_level.py --doa` con el robot prendido y sin nadie.
DOA_BLOCKED_SECTORS = _env_str("DOA_BLOCKED_SECTORS", "")
# Para un SEGUNDO «oye rai» estando despierto (otra persona toma el foco): no
# alcanza con que el spotter lo oiga, tiene que pasar el filtro de cercanía
# general (o venir del foco actual). Si no, un «rai» de fondo se robaría el
# robot. Ventana de audio hacia atrás que se mira para la dirección del wake.
WAKE_DOA_WINDOW_S = _env_float("WAKE_DOA_WINDOW_S", 1.2)

# --- Wake word ----------------------------------------------------------------
# Con esto activado el robot ignora TODO lo que se transcribe hasta que alguien
# lo llama por su nombre. Después queda "despierto" una ventana de tiempo para
# seguir la conversación sin repetir el nombre en cada frase.
WAKE_WORD_ENABLED = _env_bool("WAKE_WORD_ENABLED", True)
# Cómo se detecta el nombre:
#   "audio": spotter local (Vosk) escuchando "oye rai" todo el tiempo. Dormido
#            no se manda NADA a Groq; al reconocer la frase el robot dice
#            «Sí, dime» (por el parlante de la Jetson) y recién ahí se
#            transcribe. Es el modo "como Siri" (wake_spotter.py).
#   "text":  se transcribe cada frase que pasa el VAD y se busca "rai" en el
#            texto (wake_word.py). Más lento (~2 s) y gasta Groq dormido, pero
#            no necesita el modelo Vosk. Si "audio" no puede arrancar (vosk no
#            instalado, modelo ausente) se cae a este modo solo.
WAKE_MODE = _env_str("WAKE_MODE", "audio").lower()
# Frases que despiertan al robot en modo "audio". Vosk las reconoce con una
# gramática cerrada (todo lo demás es "[unk]"), así que conviene que sean de
# 2+ palabras: "rai" solo es una sílaba y dispararía con cualquier cosa.
# "rai" no es palabra del español y el modelo suele escucharlo como "ray" o
# "rey": por eso están las tres. Agregá variantes con el prefijo que uses
# ("hola rai", "che rai") en .env: WAKE_PHRASES=oye rai,oye ray,hola rai
# Las de «o sea / oe / oi / ose» (2026-11-06): así transcribe Whisper el «oye»
# dicho rápido («O sea, RAI», «Ose, RAI») y en esos casos el spotter a veces no
# disparaba. Todas las palabras están en el vocabulario del modelo chico.
# «che, rai» y «escuchame, rai» (2026-12-04): «che», «escuchame» y
# «escúchame» están en el vocabulario del modelo chico (verificado).
WAKE_PHRASES = _env_list("WAKE_PHRASES", ("oye rai", "oye ray", "oye rey",
                                          "o sea rai", "o sea ray", "oe ray",
                                          "oi ray", "ose ray",
                                          "che rai", "che ray", "che rey",
                                          "escuchame rai", "escuchame ray",
                                          "escúchame rai", "escúchame ray"))
# Arranque por voz (launch_request.py): con el robot prendido pero el stack
# sin levantar, estas frases le piden al launcher de la Jetson
# (orchestrator/launcher.py, LAUNCHER_PORT) que corra start_orchestrator.sh.
# SÓLO si el stack está caído: antes de pedirle nada al launcher la Pi prueba
# el orquestador (`@@event:ping`); si contesta, la frase es un «oye rai» común
# y no se reinicia nada (2026-11-13). Antes, con el stack levantado era un
# REINICIO completo, y «RAI, sentate» / «RAI, levantate» (órdenes normales)
# salían de Vosk como «rai levántate» y reiniciaban todo: por eso ya no están
# «levántate» ni «reinicia». Se pasan a Vosk TAL CUAL. Vacío = desactivado.
LAUNCH_PHRASES = _env_list("LAUNCH_PHRASES", ("rai arriba", "ray arriba", "rey arriba"))
# Con el stack andando, «rai, arriba» no es un wake sino una orden: se le manda
# este texto al orquestador (el LLM lo traduce a `Stand`, pararse). Así
# «arriba» siempre significa «levantate». Vacío = sólo despierta, sin orden.
LAUNCH_UP_ORDER = _env_str("LAUNCH_UP_ORDER", "levantate")
# Orden de freno («rai frena»): la decide el spotter, NO el LLM. Vale siempre
# (dormido, despierto o mientras el robot habla): manda el evento `brake` al
# orquestador, que se calla, cancela la misión y frena (mission_node `stop`),
# y la frase no se transcribe. "frená" con tilde no está en el vocabulario de
# Vosk: va sin tilde. Vacío = desactivado (frenar queda sólo en el operador).
BRAKE_PHRASES = _env_list("BRAKE_PHRASES", (
    "rai frena", "ray frena", "rey frena",
    "frena rai", "frena ray", "frena rey",
))
# Puerto del launcher; su IP es LAUNCHER_IP (default: las de ORCHESTRATOR_IP).
LAUNCHER_PORT = int(_env_float("LAUNCHER_PORT", 9005))
# Disparar con el resultado PARCIAL del reconocedor (apenas ve la frase) en
# vez de esperar a que Vosk cierre la utterance. Más rápido (~300 ms antes).
WAKE_ON_PARTIAL = _env_bool("WAKE_ON_PARTIAL", True)
# Tras un disparo, ignorar nuevos disparos por este tiempo (la misma frase
# suele aparecer dos veces: parcial y final).
WAKE_COOLDOWN_S = _env_float("WAKE_COOLDOWN_S", 1.5)
# Segundos de audio que puede acumular la cola del spotter si la Pi se
# atrasa; más allá se descartan frames (se pierde un wake, no se traba el mic).
WAKE_QUEUE_S = _env_float("WAKE_QUEUE_S", 3.0)
# Modelo Vosk (carpeta descomprimida). Ver README para descargarlo.
WAKE_MODEL_NAME = _env_str("WAKE_MODEL_NAME", "vosk-model-small-es-0.42")
# La Pi NO emite sonido: todo lo audible sale del parlante de la Jetson. Cada
# «oye rai» se le avisa al orquestador como evento (mismo socket que el texto,
# prefijo ORCH_EVENT_PREFIX) y él contesta «Sí, dime»; al vencerse la ventana,
# un chime grave. Eventos: awake, asleep, stop, doa:<grados>.
# Debe coincidir con EVENT_PREFIX en orchestrator.py. Whisper nunca devuelve
# texto que empiece así, por eso se puede compartir el socket del texto.
ORCH_EVENT_PREFIX = "@@event:"
# Variantes con las que Whisper suele escribir "rai". Se comparan en minúsculas,
# sin acentos ni puntuación (y también sobre las iniciales pegadas: "R.A.I." ->
# "r a i" -> "rai").
WAKE_WORDS = (
    "rai", "ray", "rae", "raid", "rai26", "raii",
    "rye", "wry", "rai's",
)
# Desde 2026-12-05 el nombre vale en cualquier posición si es VOCATIVO (ver
# wake_word._find); esto queda sólo para el «R.A.I.» deletreado al principio.
WAKE_SEARCH_WORDS = int(_env_float("WAKE_SEARCH_WORDS", 3))
# Ventana de conversación en segundos, CORTA a propósito: el uso es «oye rai»
# -> «Sí, dime» -> la orden enseguida; y cuando el robot contesta, la réplica
# enseguida. La ventana se cuenta desde que el robot TERMINA de hablar (el
# SPEAK_END del «Sí, dime» o de la respuesta) y mientras habla no corre. Si
# empezás a hablar dentro de la ventana, no se cierra a mitad de frase.
WAKE_WINDOW_S = _env_float("WAKE_WINDOW_S", 6.0)
# Wake por NOMBRE en el texto, también dormido (2026-12-05, plan de escucha a
# distancia): además del spotter (Vosk, rápido pero flojo de lejos), cada frase
# que pasa el VAD estando dormido se transcribe con Whisper y, si LLAMA a RAI
# por su nombre («RAI, sentate», «hola RAI», «¿estás bien, RAI?»: vocativo,
# ver wake_word._find), se toma como dirigida a él sin más filtros.
#   "server": sólo con BACKEND=server y el server contestando (no se gasta
#             Groq con charla ajena; si el server cae, dormido vuelve a ser
#             sólo el spotter). Default.
#   "always": con cualquier backend (Groq cobra y limita por minuto).
#   "off":    como antes: dormido no se transcribe nada.
ASLEEP_STT = _env_str("ASLEEP_STT", "server").lower()
# El nombre despierta al 100 % sólo si Whisper está seguro de lo que oyó: con
# audio flojo puede inventar «RAI» (está en STT_PROMPT). Peor segmento de la
# frase: no_speech_prob <= esto y avg_logprob >= esto. Ojo (2026-12-05): el
# STT del server devuelve no_speech_prob=0.0 siempre (hasta con silencio), así
# que hoy sólo decide el logprob. En los 269 tramos flojos que entran sin
# umbrales (replay.py) los «RAI» sueltos dieron logprob -0.3 a -1.0.
NAME_WAKE_MAX_NO_SPEECH = _env_float("NAME_WAKE_MAX_NO_SPEECH", 0.5)
NAME_WAKE_MIN_LOGPROB = _env_float("NAME_WAKE_MIN_LOGPROB", -1.0)
# Después de mandarle una orden al orquestador: cuánto se espera a que el
# robot empiece a contestar (LLM + TTS) sin dormirse. Si contesta, al terminar
# de hablar vuelve a correr WAKE_WINDOW_S; si la orden fue sólo movimiento
# (no habla), a los REPLY_WAIT_S se duerme.
REPLY_WAIT_S = _env_float("REPLY_WAIT_S", 12.0)
# «Oye rai» seguido de la orden sin pausa ("oye rai, sentate"): tras el
# disparo del spotter se mira WAKE_ACK_DECIDE_MS si la persona sigue
# hablando. Si en ese lapso hubo >= WAKE_FOLLOW_SPEECH_MS de voz, la frase
# entera (con el «oye rai») va a Whisper y NO se dice «Sí, dime» (la respuesta
# es la confirmación). Si no, «Sí, dime» y se espera la orden.
WAKE_ACK_DECIDE_MS = int(_env_float("WAKE_ACK_DECIDE_MS", 400))
WAKE_FOLLOW_SPEECH_MS = int(_env_float("WAKE_FOLLOW_SPEECH_MS", 210))
# Si la frase es SÓLO el nombre ("rai"), qué mandarle al orquestador como
# turno. Por defecto nada: el orquestador ya contesta «Sí, dime» al evento
# `awake`.
WAKE_ACK_TEXT = _env_str("WAKE_ACK_TEXT", "")
# Sacados el 2026-12-05 (plan de escucha a distancia): huella de voz
# (speaker_id/speaker_memory), recorte de frases mezcladas (mix_trim) y
# atención por nivel. Si el .env los sigue pisando, avisar en vez de callar.
_GONE = [k for k in os.environ if k.startswith(("SPEAKER_", "MIX_TRIM_", "ATTENTION_"))]
if _GONE:
    warn("CONFIG", f"ya no se usan (se sacó la huella de voz y la atención por nivel): "
         f"{', '.join(sorted(_GONE))}")
_LEVEL_KNOBS = [k for k in ("RMS_THRESHOLD", "NEAR_RMS_THRESHOLD", "NEAR_SNR_RATIO")
                if MIC_MODE == "normal" and os.getenv(k, "").strip() and _env_float(k, 0.0) > 0]
if _LEVEL_KNOBS:
    warn("CONFIG", f"el .env vuelve a filtrar por volumen ({', '.join(_LEVEL_KNOBS)}): desde "
         f"2026-12-09 el default es 0 (decide Silero); borralos para oír de lejos")
# --- Mientras el robot habla ----------------------------------------------------
# "mute": se descarta todo el audio (como siempre).
# "keyword": se sigue descartando todo, salvo una ORDEN DE CORTE
#   (SPEAK_STOP_PHRASES o la frase de wake) que reconoce el spotter, viene de
#   fuera del sector del parlante (DOA_SPEAKER_SECTOR) y suena
#   SPEAK_BARGE_RATIO veces más fuerte que el parlante en ese momento. Manda
#   `stop` al orquestador (y si fue «oye rai», además re-despierta). Requiere
#   WAKE_MODE=audio.
SPEAK_LISTEN_MODE = _env_str("SPEAK_LISTEN_MODE", "mute").lower()
# Dos palabras como WAKE_PHRASES (una sola, "para", aparece en cualquier frase
# del propio robot); "rai" suele salir "ray"/"rey" en Vosk, por eso las variantes.
# Sin «para rai» desde 2026-11-13: «Parate, RAI» (pararse) salía de Vosk como
# «para ray» y callaba al robot. Para cortarlo: «basta rai» u «oye rai».
SPEAK_STOP_PHRASES = _env_list("SPEAK_STOP_PHRASES", ("basta rai", "basta ray"))
SPEAK_BARGE_RATIO = _env_float("SPEAK_BARGE_RATIO", 2.0)
# Dónde está el parlante del robot visto desde el array (marco del robot,
# mismo formato que DOA_BLOCKED_SECTORS). Vacío = no se chequea dirección.
DOA_SPEAKER_SECTOR = _env_str("DOA_SPEAKER_SECTOR", "")

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "models", f"faster-whisper-{MODEL_SIZE}")
WAKE_MODEL_PATH = os.path.join(_HERE, "models", WAKE_MODEL_NAME)
SILERO_MODEL_PATH = os.path.join(_HERE, "models", SILERO_MODEL_NAME)

# Clips de audio para ajustar el wake word (wake_clips.py): frases cercanas
# dormido (¿«oye rai» perdidos?), lo que disparó el spotter y las frases donde
# Whisper oyó el nombre. Se guardan los últimos WAKE_CLIPS_KEEP en
# WAKE_CLIPS_DIR (sólo en la Pi, data/ no se versiona); 0 = apagado. Frases de
# más de WAKE_CLIPS_MAX_S no se guardan (un «oye rai» dura ~1 s).
WAKE_CLIPS_KEEP = int(_env_float("WAKE_CLIPS_KEEP", 300))
WAKE_CLIPS_MAX_S = _env_float("WAKE_CLIPS_MAX_S", 4.0)
WAKE_CLIPS_DIR = _env_str("WAKE_CLIPS_DIR", "") or os.path.join(_HERE, "data", "wake_clips")

# Grabación continua del mic para benchmarks (recorder.py): todo lo que entra,
# también con el robot hablando, en RECORD_DIR (data/ no se versiona). Tope
# duro ACUMULADO entre todas las corridas: al llegar a RECORD_MAX_GB no graba
# nunca más (el contador está en RECORD_DIR/budget.json; borrarlo = otra
# tanda). RECORD_CHANNELS: "processed" = ch0 del ReSpeaker, lo que oye el STT
# (2 GB ~ 17 h); "all" = los 6 canales, para probar beamforming/limpieza
# después (2 GB ~ 3 h). Sin array siempre es mono.
RECORD_AUDIO = _env_bool("RECORD_AUDIO", True)
RECORD_MAX_GB = _env_float("RECORD_MAX_GB", 2.0)
RECORD_CHANNELS = _env_str("RECORD_CHANNELS", "processed").lower()
RECORD_SEGMENT_S = _env_float("RECORD_SEGMENT_S", 300.0)
RECORD_MIN_FREE_GB = _env_float("RECORD_MIN_FREE_GB", 2.0)
RECORD_DIR = _env_str("RECORD_DIR", "") or os.path.join(_HERE, "data", "recordings")
