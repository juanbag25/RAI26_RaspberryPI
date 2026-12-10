# Plan: que RAI escuche de lejos (desde 2026-12-05)

**Problema.** El robot entiende y actúa bien, pero hay que hablarle muy de
cerca. Se quiere poder llamarlo de lejos (gritarle desde 20 m) y que el robot
decida *él* si le hablaban, en vez de filtrar por volumen en la Pi.

**Decisiones de partida (del equipo):**

- Mic: el **de conferencias** (omnidireccional, `MIC_MODE=normal`). El
  ReSpeaker queda fuera por ahora (graba peor y oye menos).
- **«RAI, …» = 100 % para él.** Si la frase lo llama por su nombre («RAI,
  sentate», «hola RAI», «¿estás bien, RAI?») se toma sin más filtros. En
  situaciones difíciles (lejos, ruido) es la vía garantizada; en el peor caso,
  pasa a ser *la* forma estándar de hablarle.
- El wake **sólo despierta**: no fija foco, ni referencia de nivel, ni huella.
- Sacar la **huella de voz** (speaker ID + memoria de voces): casi no rechaza
  a nadie y complica la arquitectura.
- Para lo que no nombra a RAI: un puntaje «¿me hablan?» en el server (fase 4).

Cruza repos: **Pi** (fases 1–3), **LLM server** (fase 4), y el
**orquestador** sólo si cambia el «Sí, dime» o el estado de despierto.

## Fase 0 — Medir sin robot (hecha el 2026-12-05)

`replay.py` pasa las grabaciones de la Pi (7,4 h, 20/11–01/12, **mic de
conferencias**: las 19 corridas tienen `MIC_MODE=normal`; el informe de
diciembre dice «ReSpeaker» por error) por el VAD real y por Vosk, con
variantes de umbrales. Se cruza con las 1377 frases etiquetadas a mano.

Resultados: ver «Resultados de la fase 0» abajo.

Limitación: el dataset no tiene llamados de lejos (las 293 frases para RAI
tienen nivel p90 ≥ 0,116; la gente se acercaba). Mide lo que **cuesta** sacar
umbrales (cuánta charla ajena entra), no lo que se **gana** de lejos. Eso es
la fase 5.

## Fase 1 — «RAI, …» con 100 % de confianza (implementada 2026-12-05, sin probar en el robot)

Hoy, dormido, la Pi no transcribe nada: sólo Vosk (modelo small) busca «oye
rai». De lejos Vosk es lo primero que falla.

1. **Dormido también se transcribe** con el STT del server (Whisper
   large-v3-turbo, ~70 ms, sin costo por llamada) y se busca el nombre en el
   texto. Vosk sigue en paralelo como vía rápida para el «Sí, dime».
2. **Regla de vocativo** (no «el nombre en cualquier lado»): llamada + nombre
   («oye/hola/che RAI»), nombre al inicio de la frase seguido de pausa u orden
   («RAI, sentate»), o «…, RAI» al final («¿estás bien, RAI?»). Hablar *de*
   RAI («el perro Ray durmiendo», «¿dónde está el rey?») no cuenta.
3. **Variantes de Whisper** del «oye rai» que hoy se pierden: «Osher Rai»,
   «Hosha Ray», «José Ray», «O sea, Ray» (ampliar `_WAKE_FILLERS` / la regla).
4. **Protecciones** (sin esto la regla del 100 % no es segura):
   - la voz del propio robot dice «RAI» («Hola, soy RAI»): sigue el mute
     mientras habla + `SPEAK_END_TAIL_S`;
   - el `STT_PROMPT` contiene «RAI»: con audio débil Whisper puede inventar
     el nombre. Exigir `no_speech_prob`/`avg_logprob` dentro de umbral para
     que el vocativo valga 100 %.
5. Frase con nombre + orden → la orden va directo («RAI, sentate» no pide
   «Sí, dime»). Sólo el nombre → «Sí, dime» y ventana abierta.

**Hecho:** `wake_word._find` es la regla de vocativo (nombre en cualquier
posición, gana el último llamado; la orden es lo que sigue o, si no hay, lo de
antes en la misma oración); `ASLEEP_STT=server` (default) manda las frases de
dormido al STT del server **sin** caer a Groq; en el worker, dormido y sin
vocativo → `dormido`, vocativo con Whisper inseguro → `nombre_dudoso`
(`NAME_WAKE_MIN_LOGPROB` -1,0; `NAME_WAKE_MAX_NO_SPEECH` 0,5, que hoy no
filtra por el bug del server); una frase de dormido nunca desplaza en la cola
a una de la conversación. Variantes de Whisper del «oye» en `_WAKE_FILLERS`.
Tests: `tests/test_wake_name.py` y casos nuevos en `tests/test_perf.py`.

**Falta:** probarlo en el robot (latencia del wake por texto: fin de frase +
~0,1 s de STT), y la sesión de grabación de la fase 5 para ver cuánto más lejos
llega.

## Fase 2 — Sacar lo que limita después del wake (hecha 2026-12-05, sin probar en el robot)

- Borrar `speaker_id.py`, `speaker_memory.py`, `mix_trim.py` y sus knobs;
  `sherpa-onnx` fuera de `requirements.txt`.
- Atención por nivel (`ATTENTION_LEVEL_RATIO`) a 0 y luego quitarla.
- El traspaso «otro oye rai lejano» (`traspaso_lejano`) deja de filtrar por
  nivel: un llamado por nombre siempre toma el robot.
- Código del ReSpeaker/DoA: queda, apagado (`MIC_MODE=normal`).

**Hecho:** todo lo de arriba (atención por nivel sacada directo, sin pasar
por 0). Si el `.env` de la Pi sigue pisando `SPEAKER_*`, `MIX_TRIM_*` o
`ATTENTION_*`, avisa al arrancar. En la Pi se pueden borrar
`models/nemo_en_titanet_small.onnx` y `data/speakers/`. Las métricas
`pi.utterance` pierden `spk_ms`, `spk_wait_ms` y `trimmed` (ver
`R-AI-026/observability/PERF.md`).

## Fase 3 — Bajar o sacar los umbrales de nivel (hecha 2026-12-09, sin probar en el robot)

Según la fase 0, mover `RMS_THRESHOLD` / `NEAR_RMS_THRESHOLD` /
`NEAR_SNR_RATIO` hacia 0 y dejar que decida Silero (voz sí/no). Dormido no
cuesta nada (sólo sirve si nombra a RAI); despierto, lo que entra de más es
trabajo de la fase 4. Revisar también la ganancia de captura del mic en ALSA.

**Hecho:** defaults a 0 en modo normal (la variante «sin umbrales» de la fase
0; `CONTINUE_LEVEL_RATIO` queda en 0,35). Si el `.env` de la Pi los pisa (hoy
tiene 0,02 / 0,05 / 1,2), avisa al arrancar: **hay que borrar esas tres
líneas del `.env` de la Pi** antes de la fase 5. Falta: la ganancia de ALSA
(`alsamixer`, captura del mic de conferencias) se revisa en la sesión.
Ojo: hasta que se arregle `no_speech_prob` en el STT del server (otra
sesión, sólo `llm-server-rai-026/stt/`), el filtro de alucinaciones de la Pi
sólo usa `avg_logprob` y la lista `STT_HALLUCINATIONS`.

## Fase 4 — «¿Me hablan?» en el server (frases sin nombre) (hecha 2026-12-09, sin probar con el modelo real)

Para lo que llega con la ventana abierta y no nombra a RAI. Señales en
paralelo, sin sumar latencia en serie: tiempo desde el último turno del
robot, si es respuesta a una pregunta suya, eco de la voz del robot, nivel
como señal blanda, y un juicio del LLM **dentro de la misma llamada** (campo
`addressed` + confianza; como llamada aparte perdía 22–28 % de lo que era para
RAI). Umbral de confianza ajustado con los datos etiquetados. El nombre
siempre gana (100 %).

**Hecho (cruza los 3 repos):**

- Pi: el JSON del transcript lleva `called` (nombre en la frase, «oye rai»
  al principio o la primera frase después de un wake) y `level`. Con
  `IGNORED` del orquestador la ventana vuelve a la de antes de esa frase
  (si no, una sala charlando lo tendría despierto para siempre).
- Orquestador (`feat/mission`): `context.addressing = {called_by_name,
  since_robot_spoke_s, robot_asked}`; con `called` false el sonido de envío y
  el «pensando» esperan al evento `addressed` del stream; `ignored` → no dice
  ni hace nada, no entra al historial, `IGNORED` a la Pi; perf `ignored`.
- LLM server: `app/addressing.py`. El modelo escribe `"addressed"` primero
  (antes de `speech`), así se sabe en los primeros tokens; las oraciones se
  retienen hasta saberlo. Umbral `ADDRESSED_THRESHOLD` 0,5. Sin
  `context.addressing` (orquestador viejo) no se juzga nada.
- Señales que quedaron afuera: nivel (va en el JSON pero no al LLM; números
  crudos no los usa bien) y eco de la voz del robot (la Pi ya mutea mientras
  habla + `SPEAK_END_TAIL_S`).

Deploy en cualquier orden (cada lado ignora lo que no conoce), pero sólo
funciona con los tres actualizados.

**Riesgos a mirar en la fase 5:** el umbral 0,5 y la regla del prompt no se
probaron con gemma4; una frase ajena que llega mientras el LLM piensa la
respuesta a otra la deja vieja (el robot contesta lo último que oyó) — antes
el filtro de nivel lo hacía raro, ahora puede pasar más.

## Fase 5 — Grabación a distancia con el robot (~1 h) (lista para correr)

Mide lo que la fase 0 no puede. Con el mic de conferencias, grabando
(`RECORD_AUDIO=1`, borrar `data/recordings/budget.json` si está lleno):

- distancias 1 / 3 / 5 / 10 / 15 / 20 m; voz normal / alta / grito; de frente
  y de costado; sala tranquila, con charla, robot caminando;
- frases: «hola RAI», «RAI, sentate», «oye RAI» + orden aparte, órdenes sin
  nombre con la ventana abierta, y negativos («mirá a RAI», charla);
- guion impreso en orden; la etiqueta sale de alinear Whisper con el guion.

Métricas: % de llamados tomados por distancia × volumen («distancia máxima
con ≥ 80 %»), falsas activaciones por hora, error de texto por distancia,
latencia fin de voz → acción (p50/p90). Se corre antes y después de cada fase.

**Herramienta:** `fase5.py` (95 intentos ≈ 1 h).

1. `python fase5.py guion --md > guion.md` e imprimirlo.
2. En la Pi: borrar del `.env` `RMS_THRESHOLD`, `NEAR_RMS_THRESHOLD`,
   `NEAR_SNR_RATIO` (y `SPEAKER_*`/`ATTENTION_*` si quedan); `RECORD_AUDIO=1`;
   `sudo systemctl restart rai26-stt`; revisar en `journalctl -u rai26-stt`
   que no haya avisos `CONFIG !`.
3. En la Pi, por SSH: `.venv/bin/python fase5.py marcar --condicion "…"` y
   Enter antes de cada frase.
4. `python fase5.py reporte logs/fase5-….jsonl --detalle` (en la Pi o con
   `logs/` copiado).

## Resultados de la fase 0

**Umbrales de nivel** (`replay.py`, 7,43 h, VAD Silero real de la Pi; frases
tomadas = un segmento cubre ≥ 50 % de la región etiquetada):

| Variante | Frases/h | Audio a Whisper | Para RAI (293) | Ajenas (902) | Robot (182) | Tramos nuevos |
|---|---|---|---|---|---|---|
| En vivo (`RMS` 0,02, `NEAR` 0,05, `SNR` 1,2) | 296 | 74 min | 95 % | 67 % | 79 % | 157 (2,4 min) |
| A la mitad (0,01 / 0,02 / 1,0) | 316 | 84 min | 95 % | 81 % | 86 % | 201 (3,1 min) |
| **Sin umbrales** (sólo Silero) | 323 | 91 min | 95 % | 89 % | 92 % | 269 (4,3 min) |
| Sin umbrales ni `CONTINUE_LEVEL_RATIO` | 283 | 92 min | 97 % | 94 % | 96 % | 267 (4,3 min) |

- Sacar los umbrales **casi no agrega volumen**: +9 % de frases, +17 min de
  audio en 7,4 h. La sala es ruidosa y casi toda la charla ajena ya pasaba.
  El costo real es que entran ~27 frases ajenas más por hora: dormido no
  importa (sólo pasa lo que nombra a RAI); despierto es trabajo de la fase 4.
- Lo que entra de nuevo sin umbrales (269 tramos, transcriptos con el server)
  es casi todo alucinación típica de Whisper sobre audio flojo: «Gracias.»
  (41), «¿Qué?» (20), «¿Qué es lo que se llama?» (15), **«¿Qué es el RAI?»
  (5, sale del `STT_PROMPT`)**. La regla de vocativo no toma ninguna de esas;
  sí toma 8 («RAI» suelto ×4, «RAI, frená.», «¡Gracias, RAI!», «¿Qué pasa,
  RAI?», «Gracias RAI.»), con logprob entre -0,24 y -1,06.
- **Bug del STT del server**: `no_speech_prob` sale 0,0 siempre (2 s de
  silencio → «Gracias por ver el video», no_speech 0,0). El filtro de
  alucinaciones de la Pi por `no_speech` no hace nada desde que se usa el
  server. Hay que arreglarlo en `llm-server-rai-026/stt/server.py`.

**Regla del nombre** (`WakeWord.says_name`, sobre el texto corregido a mano):
dispara en 119 de 293 frases para RAI (todas las que tienen el nombre). En las
902 «ajenas» dispara en 50, y son casi todas «¡Oye RAI!» / «Osher Rai» solos
(llamados reales sin orden, por eso estaban como «no»). No toma «¿Dónde está
el rey?», «aparece el perro Ray durmiendo», «se le reí el sonido».

**Vosk vs. Whisper para el nombre**: (pendiente, corre `replay.py --spot`).
