"""Cambios de comportamiento que importan para leer el log persistente.

Cada arranque escribe las entradas de acá en el evento `config` (campo
`changes`), y log_report.py muestra cuáles aparecen por primera vez en el
rango del reporte. Así, mirando un log, se sabe desde cuándo rige cada
cambio sin cruzarlo a mano con el git log (el commit también va: `git`).

Agregar una entrada nueva ARRIBA cuando un cambio altere lo que se ve en el
log (un descarte nuevo, un evento nuevo, un umbral con otro significado).
`id` corto y estable: es lo que se compara entre corridas.
"""

CHANGES: list[dict] = [
    {
        "id": "no-speech-silero",
        "date": "2026-12-10",
        "what": "El STT del server da no_speech_prob con Silero VAD (antes 0.0 siempre: el filtro "
                "de alucinaciones por no_speech no hacía nada). Nuevo STT_MAX_NO_SPEECH_ALONE 0.8: "
                "por encima se descarta el segmento aunque logprob sea bueno («Gracias.» sobre "
                "silencio). `no_speech_max` del `stt` vuelve a tener sentido desde acá.",
    },
    {
        "id": "sin-umbrales-me-hablan",
        "date": "2026-12-09",
        "what": "Fase 3: en MIC_MODE=normal los umbrales de nivel valen 0 (RMS_THRESHOLD, "
                "NEAR_RMS_THRESHOLD, NEAR_SNR_RATIO): decide Silero; descartes `lejana/floja` "
                "sólo si el .env los vuelve a poner. Fase 4: el transcript lleva `called` (la "
                "frase responde a un llamado por nombre) y `level`; el `stt` y `pi.utterance` "
                "llevan `called`. Si el LLM juzga que una frase sin llamado no era para el robot, "
                "el orquestador manda IGNORED: evento `ignored` y la ventana no se estira.",
    },
    {
        "id": "sin-huella",
        "date": "2026-12-05",
        "what": "Sin huella de voz (speaker_id/speaker_memory), sin recorte de frases mezcladas "
                "(mix_trim) y sin atención por nivel: despierto se atiende todo lo que pase el "
                "VAD. Desaparecen los outcomes `otra_voz` y `nivel_atencion`, los campos `spk_*`, "
                "`voice`, `mix` del `stt` y `voice`/`voice_ref_s` del `hb`. Un «oye rai» estando "
                "despierto ya no se rechaza como `traspaso_lejano`.",
    },
    {
        "id": "wake-por-nombre",
        "date": "2026-12-05",
        "what": "Dormido también se transcribe (ASLEEP_STT=server: sólo con el STT del server, "
                "sin caer a Groq) y la frase despierta si LLAMA a RAI por su nombre (vocativo: "
                "«RAI, sentate», «hola RAI», «Saludá, RAI», «¿estás bien, RAI?»; mencionarlo no "
                "cuenta). Vale en cualquier posición de la frase, no sólo en las 3 primeras "
                "palabras, y gana el último llamado. `stt` de dormido: outcome `dormido` ahora "
                "trae `text`; nuevo `nombre_dudoso` (Whisper inseguro: NAME_WAKE_MAX_NO_SPEECH / "
                "NAME_WAKE_MIN_LOGPROB); `name_wake` = lo despertó el texto, no el spotter. "
                "Plan: PLAN_ESCUCHA_A_DISTANCIA.md.",
    },
    {
        "id": "stt-server",
        "date": "2026-12-04",
        "what": "BACKEND=server (default): Whisper large-v3-turbo en la GPU del LLM server "
                "(llm-server-rai-026/stt/, STT_SERVER_URLS) en vez de Groq; si no contesta, Groq "
                "por STT_SERVER_RETRY_S. El evento `stt` lleva `stt_backend`, `server_ms`, `rtt_ms`. "
                "Wake también con «che, rai» y «escuchame, rai».",
    },
    {
        "id": "grabacion-continua",
        "date": "2026-11-20",
        "what": "Graba todo lo que entra por el mic (también muteado) en data/recordings/ "
                "(recorder.py) hasta un tope ACUMULADO de RECORD_MAX_GB (2) entre todas las "
                "corridas; después no graba más. RECORD_AUDIO=0 lo apaga. Evento nuevo `rec` "
                "(start, stop, tope).",
    },
    {
        "id": "ventana-solo-escuchando",
        "date": "2026-11-20",
        "what": "La ventana de despierto sólo corre con el mic escuchando: se pausa "
                "mientras el robot habla (antes SPEAK_START sólo la estiraba) y con "
                "BUSY_START/BUSY_END del orquestador mientras hace una acción callada "
                "(pasos, postura, truco; tope BUSY_TIMEOUT_S). «rai, silencio» (LLM "
                "`silence`) manda SLEEP: la Pi se duerme ya (evento `silence`, después "
                "el `asleep` de siempre). Evento nuevo `busy` (start, awake).",
    },
    {
        "id": "perf-metrics",
        "date": "2026-11-13",
        "what": "Métricas de rendimiento comunes a los tres repos: logs/perf-AAAA-MM-DD.jsonl "
                "(pi.utterance, pi.reply, pi.wake, config; ver "
                "R-AI-026/observability/PERF.md). Cada frase procesada lleva `turn` (también "
                "en el evento stt) y el JSON al orquestador manda `turn_id`.",
    },
    {
        "id": "ack-wake-fix",
        "date": "2026-11-13",
        "what": "Arreglado: desde el 23/10 el bloque que decide el «Sí, dime» tras un "
                "wake del spotter quedó bajo `elif is_launch` y casi no se ejecutaba "
                "(el 06/11, 12 de 16 wakes sin `awake`; los demás ~1 s tarde, vía "
                "Whisper). Ahora todo wake del spotter vuelve a pedir el «Sí, dime».",
    },
    {
        "id": "frases-separadas",
        "date": "2026-11-13",
        "what": "Sin «para rai/ray» en SPEAK_STOP_PHRASES («Parate, RAI» cortaba al "
                "robot): cortar = «basta rai» u «oye rai». «rai arriba» con el stack "
                "andando manda LAUNCH_UP_ORDER («levantate» → LLM Stand) sin «Sí, dime».",
    },
    {
        "id": "launch-solo-caido",
        "date": "2026-11-13",
        "what": "«rai arriba» sólo arranca el stack si el orquestador no contesta "
                "(la Pi lo prueba con `@@event:ping` antes de llamar al launcher); "
                "si contesta vale como «oye rai» (evento launch reply=UP). "
                "LAUNCH_PHRASES queda en «rai/ray/rey arriba»: se sacan «levántate» "
                "y «reinicia» («RAI, sentate» salía «rai levántate» y reiniciaba todo).",
    },
    {
        "id": "wake-clips-spot",
        "date": "2026-11-06",
        "what": "Instrumentación del wake: cada frase lleva `spot` (lo que oyó Vosk "
                "durante ella) y se guardan clips .wav en data/wake_clips "
                "(wake_clips.py, WAKE_CLIPS_KEEP=300; tags dormido | wake | nombre), "
                "con `clip` en el evento stt. log_report.py: sección «Wake».",
    },
    {
        "id": "wake-match-anywhere",
        "date": "2026-11-06",
        "what": "El spotter reconoce la frase en CUALQUIER lugar del resultado de "
                "Vosk (gana la de más a la izquierda), no sólo al final: «oye rai, "
                "sentate» salía «oye ray frena» y no despertaba (y disparaba el "
                "freno). WAKE_PHRASES suma «o sea rai/ray», «oe ray», «oi ray», "
                "«ose ray».",
    },
    {
        "id": "wake-orden-antes-del-nombre",
        "date": "2026-11-06",
        "what": "«Saludá, RAI» / «Parate, RAI»: con el nombre al final se manda lo de "
                "antes (sin muletillas) en vez de tirarlo como `filtrada_wake`.",
    },
    {
        "id": "traspaso-nivel-reciente",
        "date": "2026-11-06",
        "what": "«oye rai» estando despierto con el VAD sin frase abierta: el nivel "
                "del traspaso es el p90 del RMS del último 1.5 s (antes 0 → "
                "rechazo `traspaso_lejano` siempre). Campo nuevo `level_src` en el "
                "evento wake (vad | reciente | dado).",
    },
    {
        "id": "launch-es-reinicio",
        "date": "2026-10-23",
        "what": "«rai arriba» con el stack levantado ya no vale como «oye rai»: el "
                "launcher lo reinicia entero (reply STARTING, no RUNNING). Frases "
                "nuevas en LAUNCH_PHRASES: «rai reinicia» / «rai reiniciar». Con "
                "ORCH_READY la Pi se DESPIERTA sin «Sí, dime» (antes se dormía): "
                "el robot acaba de preguntar «¿qué hacemos hoy?».",
    },
    {
        "id": "freno-por-voz",
        "date": "2026-10-23",
        "what": "Freno por voz sin LLM: «rai frena» (BRAKE_PHRASES, en la gramática "
                "del spotter) manda el evento `brake` al orquestador siempre "
                "(dormido, despierto o mientras habla) y no se transcribe. Evento "
                "nuevo en el log: brake (heard, outcome freno|parlante, speaking).",
    },
    {
        "id": "launch-por-voz",
        "date": "2026-10-23",
        "what": "Arranque por voz: «rai arriba» / «rai levántate» (LAUNCH_PHRASES, en "
                "la gramática del spotter) valen como wake y además le piden al "
                "launcher de la Jetson (LAUNCHER_PORT 9005) que corra "
                "start_orchestrator.sh. Eventos nuevos: launch (heard, host, reply "
                "STARTING|BUSY|RUNNING|null) y launch_done (ok). Con STARTING/BUSY "
                "la Pi se vuelve a dormir sola (sale un asleep sin los 6 s).",
    },
    {
        "id": "speaker-new-012",
        "date": "2026-10-23",
        "what": "SPEAKER_MIN_SIMILARITY_NEW baja de 0.15 a 0.12: con una voz nueva o "
                "poco conocida el umbral del speaker ID arranca en 0.12 (sube "
                "lineal hasta _KNOWN=0.30 con SPEAKER_KNOWN_S de perfil).",
    },
    {
        "id": "rewake-barge-level",
        "date": "2026-10-16",
        "what": "«oye rai» como orden de corte mientras el robot habla ahora "
                "re-despierta: el traspaso usa el pico del barge-in como nivel "
                "(antes el VAD muteado daba 0 y se rechazaba siempre con "
                "traspaso_lejano, con MIC_MODE=normal).",
    },
    {
        "id": "prompt-sin-vocabulario",
        "date": "2026-10-16",
        "what": "STT_PROMPT sin el rótulo «Vocabulario:» (Whisper lo devolvía como "
                "texto: «¡Vocabulario!») y «*vocabulario» en STT_HALLUCINATIONS.",
    },
    {
        "id": "log-turnos-cortes",
        "date": "2026-10-16",
        "what": "Eventos nuevos: speak (cada turno del robot: dur_s, starts, end "
                "end|timeout, reply/reply_s = latencia desde el envío, stops, "
                "after_stop_s), barge (cada orden de corte oída: outcome "
                "corte|flojo|parlante, rewake), orch_ev (cada evento al "
                "orquestador y si llegó), exit / prev_run (cierre limpio o no), "
                "y en stt las métricas de Whisper (segs, segs_drop, logprob_min, "
                "no_speech_max, compression_max, raw_text).",
    },
]
