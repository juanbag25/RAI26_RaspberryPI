# RAI26 — STT de la Raspberry Pi

Oído del robot RAI-026: corre en una **Raspberry Pi 5** con el **ReSpeaker USB
Mic Array v2.0**, espera la wake word («oye rai», «che, rai», «escuchame, rai»),
transcribe lo que se le dice (Whisper large-v3-turbo en la GPU del LLM server
por default, con Groq de respaldo; o faster-whisper local), filtra
voces ajenas (verificación de hablante + foco por dirección) y manda el texto
al **orquestador de la Jetson** (`R-AI-026/orchestrator`, TCP :9000). La Pi no
tiene parlante: todo lo que el robot dice sale por la Jetson.

```
mic → audio_capture / respeaker → vad (+ silero) → wake_spotter / wake_word
    → speaker_id (+ speaker_memory) → transcriber | groq_transcriber
    → main.py ──texto──► orquestador (Jetson :9000)
                ◄─SPEAK_START/END── (ctrl_server :9001, mutea el mic)
```

| Archivo | Qué hace |
|---|---|
| `main.py` | Entry point: loop de captura → transcripción → envío |
| `config.py` | Todas las constantes; las de tuning se pisan desde `.env` |
| `audio_capture.py`, `respeaker.py`, `doa.py` | Captura (ALSA `plughw`), control del array (DSP, LEDs) y dirección de llegada |
| `vad.py`, `silero_vad.py` | Detección de voz y corte de frases |
| `wake_spotter.py`, `wake_word.py` | Wake word por audio (Vosk) o sobre el texto; órdenes de corte y de freno |
| `wake_clips.py` | Clips de audio de wakes y frases dormido para ajustar el spotter |
| `speaker_id.py`, `speaker_memory.py`, `mix_trim.py` | Huella de voz, memoria de voces y recorte de frases mezcladas |
| `server_transcriber.py`, `groq_transcriber.py`, `transcriber.py` | Backends de STT (`BACKEND`: `server` default, `groq`, `local`) |
| `ctrl_server.py`, `launch_request.py` | Mute del mic desde el orquestador; «rai, arriba» / «rai, reinicia» |
| `battery.py`, `mic_level.py`, `calibrate.py` | Alimentación, nivel del mic y calibración |
| `log.py`, `log_report.py`, `changelog.py` | Log persistente en `logs/` y su reporte |
| `rai_perf.py` | Métricas de rendimiento con el formato común de los tres repos (copia de `R-AI-026/observability/rai_perf.py`, no editar acá) |
| `calibrate_stt.sh`, `dev_orchestrator.sh` | Calibrar con el servicio frenado; apuntar la Pi a otro orquestador |
| `99-respeaker.rules` | Regla udev para usar el array sin root |

Carpetas locales (gitignored, se crean en la Pi): `.venv/`, `.env`,
`models/` (Whisper / Vosk / Silero / speaker), `data/speakers/` (memoria de
voces), `data/wake_clips/` (clips del wake) y `logs/`.

## Hardware

- Raspberry Pi 5 (4 GB or 8 GB)
- Raspberry Pi OS 64-bit (Bookworm)
- **ReSpeaker USB Mic Array v2.0** (XMOS XVF-3000, 4 mics, firmware de 6
  canales) — ver [Mic array](#mic-array-respeaker-usb-mic-array-v20). Sin él
  funciona con cualquier mic USB (mono), sin foco por dirección.
- **Sin parlante**: la Pi no emite sonido. Todo lo audible (respuestas, «Sí,
  dime», chimes) sale por el parlante de la Jetson (orquestador).

## 1. Get the code onto the Pi

Pick whichever fits your workflow.

### Option A — Clone from GitHub (recommended)

On the Pi:

```bash
git clone https://github.com/juanbag25/RAI26_RaspberryPI.git
cd RAI26_RaspberryPI
```

To pull updates later: `git pull`.

### Option B — Push from the dev machine with `rsync`

Useful when iterating on the code from the dev machine and you don't want to round-trip through GitHub. From the dev machine:

```bash
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude 'models' \
  /path/to/RAI26_RaspberryPI/ pi@raspberrypi.local:~/RAI26_RaspberryPI/
```

## 2. System dependencies

On the Pi:

```bash
sudo apt update
sudo apt install -y python3-venv python3-dev libportaudio2 libasound2-dev ffmpeg
sudo usermod -a -G audio "$USER"
```

Log out and back in (or reboot) so the `audio` group membership takes effect.

Con el ReSpeaker, además, permiso sobre su interfaz de control USB (DoA,
parámetros DSP, LEDs) sin root:

```bash
sudo cp 99-respeaker.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
sudo usermod -a -G plugdev "$USER"   # y volver a loguearse
python respeaker.py            # tiene que listar los parámetros
```

## 3. Python environment

```bash
cd ~/RAI26_RaspberryPI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Backend de STT

**Default: `BACKEND=server`** (2026-12-04). La Pi manda el WAV de cada frase al
servicio `stt/` del LLM server (`llm-server-rai-026/stt/`, Whisper
large-v3-turbo en su GPU, misma API que Groq) en `STT_SERVER_URLS` (default
`http://100.104.86.8:8100`, Tailscale; varias separadas por coma). Si no
contesta en `STT_SERVER_TIMEOUT_S` (3 s), esa frase va a **Groq** y las
siguientes también durante `STT_SERVER_RETRY_S` (30 s): con el server caído el
robot sigue escuchando. El evento `stt` del log dice cuál se usó
(`stt_backend`). Por qué: en las grabaciones reales del robot se equivoca en la
mitad de palabras que Groq (9 % vs 16,5 %) y contesta en ~0,1 s en vez de
~0,7 s (`llm-server-rai-026/docs/AUDIO_BENCHMARK_2026-12.md`).
`GROQ_API_KEY` sigue haciendo falta para el respaldo.

`BACKEND=groq` usa sólo Groq; `BACKEND=local`, faster-whisper en la CPU de la
Pi (abajo).

### Whisper local en la Pi (`BACKEND=local`)

Download the four files for the desired model size into `models/faster-whisper-<size>/` — Example for `small`:

```bash
mkdir -p models/faster-whisper-small
cd models/faster-whisper-small
# Download config.json, model.bin, tokenizer.json, vocabulary.txt
# from https://huggingface.co/Systran/faster-whisper-small/tree/main
```

Then in `config.py` set:

```python
BACKEND = "local"
MODEL_SIZE = "small"
```

## 4b. Vosk model (wake word por audio)

`WAKE_MODE=audio` (el default) necesita el modelo chico de Vosk en español
(~40 MB, ~100 MB descomprimido) en `models/`:

```bash
cd ~/RAI26_RaspberryPI
mkdir -p models && cd models
wget https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip
unzip vosk-model-small-es-0.42.zip && rm vosk-model-small-es-0.42.zip
```

Si falta, `main.py` avisa y arranca en `WAKE_MODE=text` (funciona igual, más
lento). Probalo solo con `python wake_spotter.py`.

## 4c. Silero VAD (detector de voz)

`VAD_ENGINE=silero` (el default) decide "¿esto es voz humana?" con una red
neuronal que corre local en la Pi ([`silero_vad.py`](silero_vad.py),
onnxruntime en CPU, <1 ms por bloque; sin servicios ni internet). Necesita el
modelo (~2 MB) en `models/`:

```bash
cd ~/RAI26_RaspberryPI
curl -L -o models/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx
```

Por qué: webrtcvad (el anterior) es estadístico y el ruido le parece voz. En
una prueba con audio del ReSpeaker + ruidos tipo robot, webrtcvad marcó como
voz el 100 % de un ventilador y el 63 % de ruido de motor; Silero, 0 % de
ambos, y sigue detectando la voz con el robot en marcha. Si falta el modelo u
onnxruntime, `main.py` avisa y vuelve a webrtcvad solo; `VAD_ENGINE=webrtc`
lo fuerza. El log de arranque dice cuál usa: `VAD filtro: voz=silero>=0.5 ...`.
`SILERO_THRESHOLD` (0.5): bajalo si se come el principio de frases dichas
bajo, subilo si todavía abre con ruido.

## 4d. Verificación de hablante (huella de voz)

Despierto, el robot sólo transcribe la **misma voz que dijo «oye rai»**
([`speaker_id.py`](speaker_id.py)). Resuelve lo que el umbral de nivel no
puede: alguien que habla bajo cerca y alguien que habla fuerte de lejos llegan
con el mismo RMS, pero no con la misma voz. Corre local (sherpa-onnx +
TitaNet-small, ~40 MB) en paralelo con Groq, así que no suma latencia.

```bash
cd ~/RAI26_RaspberryPI
pip install sherpa-onnx        # ya está en requirements.txt
curl -L -o models/nemo_en_titanet_small.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx
```

(Sí, el tag del release dice `recongition`.) Si falta el modelo o
sherpa-onnx, `main.py` avisa y sigue sin verificación.

Cómo decide: la frase del «oye rai» es la referencia; cada frase siguiente se
compara (similitud coseno) y por debajo del umbral se descarta
(`SPK ✗ DESCARTADO otra voz sim=... minimo=...`). El umbral es **dinámico**:
depende de cuánto conoce la voz de quien lo llamó (segundos de voz del perfil
en la memoria de voces, ver abajo). Voz nueva o que apenas conoce:
`SPEAKER_MIN_SIMILARITY_NEW` (0.12); con `SPEAKER_KNOWN_S` (120 s) o más de
perfil: `SPEAKER_MIN_SIMILARITY_KNOWN` (0.30); en el medio, lineal (60 s →
0.21). Con `SPEAKER_MEMORY=observe|off` siempre es el de voz nueva. Las frases aceptadas se suman
a la referencia (hasta 8 s), así que mejora con la charla. Frases de menos de
0.7 s ("sí", "no") no se comparan. Al dormirse se olvida.

Calibrar en el lugar real:

```bash
python speaker_id.py
```

La primera frase es la referencia (decí «oye rai»). Después hablá vos varias
veces, también bajito y de más lejos, y que hable otra persona. Imprime la
similitud de cada frase contra una referencia nueva (umbral
`SPEAKER_MIN_SIMILARITY_NEW`), que debería quedar entre tu mínimo y el máximo
de la otra persona. En LibriSpeech (audio limpio, 10 personas) con
0.35 se aceptaron 44 de 45 frases propias y 2 de 45 ajenas. Con el mic real y
ruido del robot, a medir.

Con esto activo se puede **bajar el umbral de nivel** (`NEAR_RMS_THRESHOLD`)
para que no te corte cuando hablás bajo: las voces de fondo que pasen el nivel
las frena la huella.

### Memoria de voces (aprende sola, sin enrolamiento)

Cada conversación (de «oye rai» a dormirse) es de una sola persona: la
verificación descarta las demás voces. Al dormirse, el robot aprende la huella
de esa sesión y la guarda en la Pi ([`speaker_memory.py`](speaker_memory.py)):

- Se parece a una voz guardada (sim ≥ `SPEAKER_MERGE_SIM`, 0.6): refuerza ese
  perfil. `SPK ✓ aprendí: sesión de 12s = voz_3 sim=0.91`
- No se parece a ninguna (< `SPEAKER_NEW_SIM`, 0.3): voz nueva `voz_N`.
- En el medio: duda, queda pendiente. Si se juntan 3 sesiones en duda
  parecidas entre sí, es alguien de voz parecida a otra persona conocida y se
  crea su voz.
- Sólo aprende de sesiones con ≥ 6 s de voz bien verificada (la frase del wake
  y las aceptadas con sim ≥ 0.5).

Al despertar, si el «oye rai» coincide con una voz guardada
(`SPK ✓ te reconozco: voz_3`), la conversación arranca con su perfil y no
sólo con ~1 s de audio: la primera orden ya se compara contra una huella
buena. El perfil sólo suma aceptaciones: una frase pasa si se parece a la
sesión o a la sesión + perfil.

Se guarda en `data/speakers/<MIC_MODE>_<modelo>/` (fuera de git): huellas de
192 números por voz y por sesión, nunca audio (unos KB por persona). Mic o
modelo distinto = memoria aparte (no son comparables). Voces vistas una sola
vez y no vueltas a ver en 30 días se borran solas.

```bash
python speaker_id.py --voices             # voces, pares parecidos, últimas decisiones
python speaker_id.py --rename voz_3 ivan  # ponerle nombre
python speaker_id.py --forget voz_3       # borrar una
python speaker_id.py --forget             # borrar todo
```

¿Está aprendiendo bien? En `--voices`: una persona tendría que ser una sola
voz (si dos voces tuyas aparecen como par parecido, sim > 0.3, se partió), y
los «al despertar: voz_X» tendrían que coincidir con la voz final de cada
sesión (si no, avisa con `SPK ! al despertar la reconocí como...`).
`SPEAKER_MEMORY=observe` aprende y loguea pero no usa los perfiles para
decidir; `off` la apaga.

Simulación en LibriSpeech (9 personas, 60 conversaciones con voces ajenas
intercaladas): 9 voces aprendidas, ninguna mezcla dos personas, y desde la
segunda sesión de cada uno el «oye rai» se reconoce en 49 de 51 wakes. Con el
mic real, en español y con ruido, a medir.

### Frases mezcladas: dos personas a la vez (experimental)

El VAD no separa voces. Si alguien se mete mientras le hablan al robot, todo
cae en la misma frase, y la dirección y la huella de voz la juzgan **entera**.
Las lecturas de DoA se reparten y la huella sale intermedia, así que se tira
todo aunque una parte la haya dicho quien llamó.

Con `MIX_TRIM_ENABLED=1` ([`mix_trim.py`](mix_trim.py)), una frase rechazada
por dirección (`fuera de foco`) o por voz (`otra voz`) se juzga en tramos de
0.5 s. Por cada tramo se mira la dirección y la huella en ventanas de 1 s
contra quien llamó. Se conservan los tramos que no son claramente de otro, se
verifica de nuevo lo que quedó, y sólo eso va a Whisper. Si toda la frase era
de otro, sale el descarte de siempre en una línea. El bloque `MIX` aparece
sólo cuando hubo mezcla:

```
MIX   ✂ frase mezclada (otra voz sim=0.22): conservo 2.0 de 3.5 s  [cómputo 0.31 s]
        voz  ███▒▒·██   █ quien llamó  ▒ otra  ? sin dato  · pausa  (0.5 s/casilla)
        dir  ███▒▒·██   █ en foco 32°  ▒ fuera
        uso  ███───██
        saqué 1.5–2.5 s: otra voz (sim 0.05–0.20) y otra dirección (205°)
        lo que quedó vs quien llamó: sim 0.48 (mínimo 0.35)
        la frase entera decía: «prendé la luz che viste el partido»
STT   · «prendé la luz» (0.61s, confianza=0.92)  [recortada 2.0/3.5 s]
```

Si hubo mezcla pero no alcanza (quedó menos de `MIX_TRIM_MIN_KEEP_S`, o lo
conservado tampoco se parece), sale el mismo bloque como `MIX ✗ DESCARTADO`.
Lo recortado no se suma a la referencia de voz. Lo que las dos personas dicen
exactamente a la vez no se separa: se rescatan los pedazos donde habla una
sola.

Ajustes: `MIX_TRIM_MIN_SIM` (0.30, similitud por ventana de 1 s; mirá en el
bloque las `sim` de tus tramos y las de la otra persona),
`MIX_TRIM_MIN_KEEP_S` (0.8), `MIX_TRIM_SEG_S`, `MIX_TRIM_WIN_S`,
`MIX_TRIM_PAD_S`. `python log_report.py` resume cuántas se recortaron y
cuánto tarda el cómputo en la Pi (sólo corre en frases ya rechazadas).

## 5. Configure the `.env`

Create `.env` (it's already gitignored; see `.env.example`):

```bash
cat > .env <<'EOF'
ORCHESTRATOR_IP=<IP de la máquina del orquestador>
GROQ_API_KEY=gsk_your_key_here
AUDIO_INPUT_DEVICE=
EOF
```

`GROQ_API_KEY` is required for `BACKEND = "groq"` and as the fallback of `BACKEND = "server"`.

`ORCHESTRATOR_IP` acepta varias IPs separadas por coma (ej. LAN y Tailscale:
`ORCHESTRATOR_IP=192.168.1.90,100.115.140.11`). Se usa la última que anduvo;
si no contesta se prueban las otras (timeout 1.5 s por IP). Si no contesta
ninguna, por `ORCHESTRATOR_RETRY_S` (5 s) los envíos fallan al instante en
vez de frenar la cola, y una frase que no llegó no estira la ventana de
despierto.

## 6. Find the microphone

```bash
python -m sounddevice
```

Note the input device ID of your USB mic. If it's not the system default, set
it in `.env`:

```bash
AUDIO_INPUT_DEVICE=N
```

You can also double-check with `arecord -l`.

## 7. Run

```bash
source .venv/bin/activate
python main.py
```

Speak into the mic. The system prints transcribed utterances prefixed with `>>>`. Press **Ctrl+C** to stop.

## Respuesta hablada

La respuesta del LLM ya **no** vuelve a esta Pi: la sintetiza y la dice el
orquestador (`R-AI-026/orchestrator`) por los parlantes de la máquina donde
corre (la Jetson en el robot). Esta Pi solo captura audio, transcribe y manda
el texto:

```
mic → STT → (TCP 9000) orquestador → LLM → TTS → parlante del orquestador
 ▲                                          │
 └──────── SPEAK_START/END (TCP 9001) ──────┘   mute del mic mientras habla
```

Mientras el robot habla, el orquestador manda `SPEAK_START`/`SPEAK_END` al
puerto `CTRL_PORT` (default 9001, en `config.py`) y `main.py` descarta el
audio del mic para no transcribir la propia voz del robot. Si el `SPEAK_END`
se pierde, el mute expira solo a los `MUTE_TIMEOUT_S` segundos. Después del
`SPEAK_END` el mic sigue muteado `SPEAK_END_TAIL_S` (0.3 s): el aviso llega
antes de que termine de sonar el parlante y sin ese margen se transcribía la
cola del «Sí, dime».

Por el mismo puerto llegan también (desde 2026-11-20): `BUSY_START`/`BUSY_END`
(el robot hace una acción callada —pasos, postura, truco—: la ventana de
despierto no corre; tope `BUSY_TIMEOUT_S`, 90 s) y `SLEEP` («rai, silencio»,
LLM `silence`: la Pi se duerme ya y sale el `asleep` de siempre).

Mapa completo de IPs/puertos del sistema: ver `docs/NETWORKING.md` en el repo
principal (R-AI-026).

## Mic array: ReSpeaker USB Mic Array v2.0

Se usa sólo con `MIC_MODE=array` en `.env`. El default es `MIC_MODE=normal`
(mic USB común, mono): funcionó mejor en las pruebas. Los umbrales de nivel
tienen un valor por modo porque la escala del array es ~10 dB más baja:
`RMS_THRESHOLD`, `NEAR_RMS_THRESHOLD`, `NEAR_SNR_RATIO` y `NOISE_FLOOR_MAX`
son los del mic común, y `<NOMBRE>_ARRAY` los del array (`calibrate.py`
escribe los del modo activo). Cambiar de mic = cambiar sólo `MIC_MODE`.
Firmware de 6 canales, 16 kHz (verificado: viene así de fábrica):

| Canal | Qué es | Para qué se usa |
|---|---|---|
| ch0 | audio procesado por el chip: beamforming + supresión de ruido + AGC | spotter de «oye rai» y Whisper (se transcribe mejor que los crudos) |
| ch1-4 | los 4 mics crudos | **nivel** del filtro de cercanía (sin AGC: el AGC de ch0 subía 2-5x a la gente lejana) |
| ch5 | lo que el array reproduce por su jack | nada (siempre 0: el parlante está en la Jetson) |

Por la interfaz de control USB ([`respeaker.py`](respeaker.py)):

- **Parámetros DSP**, fijados en cada arranque porque el chip los olvida al
  cortarle la corriente (`RESPEAKER_PARAMS`): eco apagado (no hay referencia
  del parlante), pasa-altos a 125 Hz (retumbe de motores), supresión de ruido
  estacionaria y no estacionaria, AGC. `python respeaker.py` lista todos;
  `python respeaker.py NOMBRE VALOR` prueba uno al vuelo.
- **Dirección de la voz (DoA)** a ~20 lecturas/s, con el VAD del chip.
- **LEDs**: apagados dormido; despierto, el firmware ilumina hacia la voz.

### Foco por dirección

Al oír «oye rai» el robot fija la **dirección** de quien lo dijo, y mientras
dure la ventana sólo atiende frases que vengan de ahí ([`doa.py`](doa.py)):

```
SPOT  ✓ oí «oye ray»
WAKE  ✓ DESPIERTO por audio, ventana 25s
DOA   ✓ foco en 32° (14 lecturas con voz)
>>> (otra persona, del otro lado)  ¿y eso qué es?
DOA   ✗ DESCARTADO fuera de foco  dir=205° foco=32°±35 en_foco=8% lecturas=17
>>> (la persona del foco, más bajo)  vení para acá
STT   · «Vení para acá.» (0.58s)
>>> (la otra persona)  oye rai
DOA   ✓ NUEVO FOCO dir 32°→205° (12 lecturas)
```

Medido con el array real: cuando hay voz, ~2/3 de las lecturas caen a pocos
grados de la persona y ~1/3 son reflexiones de la sala; en silencio el ángulo
queda pegado al último valor. Por eso sólo se usan lecturas con voz y se exige
una **fracción** dentro del foco (`DOA_MIN_IN_FOCUS`, 40 %), no que toda la
frase lo esté. Una frase con menos de `DOA_MIN_SAMPLES` lecturas no se juzga
(se acepta).

- **Traspaso**: otro «oye rai» estando despierto pasa el foco a quien lo dijo
  (el robot contesta «Sí, dime» de nuevo), siempre que suene cerca (filtro de
  cercanía general) o venga del foco actual. Un «rai» lejano no se lo roba.
- **No hace falta hablar tan fuerte como el «oye rai»**: con el array no hay
  exigencia de nivel relativa al wake (`ATTENTION_LEVEL_RATIO_ARRAY=0`); sin
  array, la referencia es la primera instrucción, no el wake.
- **Ruido propio del robot**: los ventiladores y motores están fijos respecto
  del array. Frases que vienen mayormente de `DOA_BLOCKED_SECTORS` se
  descartan siempre (y no despiertan).

### Calibración en el robot (montado, en el lugar donde trabaja)

**Automática (recomendada):**

```bash
./calibrate_stt.sh                   # --dry-run para sólo mirar, --yes para no confirmar
```

`calibrate_stt.sh` (raíz del repo) frena el servicio `rai26-stt` —que tiene
el mic abierto: dos procesos no pueden usar el ReSpeaker a la vez—, corre
`calibrate.py` con la venv (`.venv/bin/python`; el `python` del sistema
no tiene las dependencias) y vuelve a levantar el servicio al terminar, aunque
se cancele. Pide la clave de `sudo` para frenar/levantar el servicio.

Te va diciendo qué hacer en 6 pasos de ~10 s (cualquiera se saltea con «s»):
ambiente con el robot prendido y nadie hablando, robot caminando, robot
hablando, vos de frente a ~1 m, alguien hablando desde el fondo, y «oye rai»
3 veces. Con eso calcula y escribe en `.env` (backup del anterior en
`.env.bak-<fecha>`, gitignoreado): `DOA_FORWARD_OFFSET_DEG`,
`DOA_BLOCKED_SECTORS`, `DOA_SPEAKER_SECTOR`, `DOA_MIN_IN_FOCUS`,
`NEAR_RMS_THRESHOLD`, `RMS_THRESHOLD`, `NEAR_SNR_RATIO` y `NOISE_FLOOR_MAX`.
Avisa si algo salió raro (alguien habló en un paso de silencio, cerca y lejos
suenan parecido, el spotter no reconoce el «oye rai»). Sin ReSpeaker calibra
sólo los niveles.

Ningún umbral de nivel puede quedar por encima del **60 % de tu voz
cercana** (paso «de frente»): ni el ruido del ambiente ni el de marcha los
empujan más arriba, porque el robot dejaría de escucharte. Si el ruido llega
a ese techo, la calibración avisa en vez de subir el umbral.

**A mano**, si querés ver los números en vivo:

```bash
python mic_level.py --doa
```

1. Hablale **de frente**: si la dirección no da ~0°, poné el valor `chip=` en
   `DOA_FORWARD_OFFSET_DEG`.
2. Robot prendido (ventiladores; y caminando) **sin nadie hablando**, Ctrl+C:
   los picos del histograma son ruido propio -> `DOA_BLOCKED_SECTORS`
   (ej. `170-200,350-10`).
3. Recalibrá `NEAR_RMS_THRESHOLD` como dice *Foco del mic* (abajo): el nivel
   ahora es el de los mics crudos, ~10 dB más bajo que el del mic viejo.
4. Prueba: A dice «oye rai» y una instrucción más bajo -> se acepta; B, desde
   otro lado, sin wake -> `DOA ✗ fuera de foco`; B dice «oye rai» -> `NUEVO
   FOCO`.

```bash
DOA_FORWARD_OFFSET_DEG=0
DOA_BLOCKED_SECTORS=
DOA_TOLERANCE_DEG=35      # cuánto puede apartarse una lectura del foco
DOA_MIN_IN_FOCUS=0.4      # bajalo si te ignora; subilo si entran otras voces
RESPEAKER_PARAMS=AGCMAXGAIN=10,HPFONOFF=3   # pisa parámetros DSP
```

### Ruido del robot caminando

El ruido de marcha (pasos, motores, vibración del cuerpo) es casi tan fuerte
como una voz cercana, así que **subir umbrales no lo resuelve**: si el umbral
supera al ruido, también supera a la persona. Lo que sí ayuda, de mayor a
menor impacto:

1. **Montaje del mic**: gran parte del ruido de marcha entra como vibración
   por la estructura, no por el aire. El array va sobre goma/espuma (no
   atornillado rígido al cuerpo), lo más arriba posible y lejos de motores y
   ventiladores.
2. **Filtros del chip** (sin tocar código, `RESPEAKER_PARAMS` en `.env`):
   pasa-altos más alto `HPFONOFF=3` (180 Hz, corta golpes graves de los
   pasos) y más supresión de ruido no estacionario `GAMMA_NN=1.5`, `MIN_NN=0.2`.
   Probalo con `python respeaker.py NOMBRE VALOR` antes de dejarlo fijo.
3. **Detector de voz neuronal** (Silero, default): pasos, motores y
   ventiladores no le parecen voz, así que no abren ni estiran frases.
4. **Dirección**: el ruido de marcha no viene de un punto fijo, así que sus
   lecturas de DoA se dispersan y no llegan al `DOA_MIN_IN_FOCUS` del foco.
5. **Hablarle cerca**: con el robot en marcha la diferencia la hace la
   distancia; la calibración avisa si el ruido llega a tu voz.

### Orden de corte mientras el robot habla

Por default, mientras el robot habla el mic se descarta entero
(`SPEAK_LISTEN_MODE=mute`). Con `SPEAK_LISTEN_MODE=keyword` el spotter sigue
escuchando **sólo** «basta rai» (`SPEAK_STOP_PHRASES`) o «oye
rai»: si viene de fuera del sector del parlante (`DOA_SPEAKER_SECTOR`, se mide
con `mic_level.py --doa` mientras el robot habla) y suena `SPEAK_BARGE_RATIO`
veces más fuerte que el parlante, le manda `stop` al orquestador, que se calla
(y con «oye rai», además contesta «Sí, dime»). Si se corta solo con su propia
voz, subir `SPEAK_BARGE_RATIO` o fijar `DOA_SPEAKER_SECTOR`.

## Foco del mic (rechazo de campo lejano)

Este filtro corre siempre, con o sin array (con el ReSpeaker, sobre el nivel
de los mics crudos). El mic es omnidireccional y webrtcvad sólo sabe decir "esto es voz humana", no
"esto me lo están diciendo a mí": sin filtro, una charla del otro lado de la
sala abre utterances y Whisper las transcribe (o alucina sobre ellas). Encima
del VAD hay entonces un filtro de **energía** en dos etapas ([`vad.py`](vad.py)),
apoyado en que quien le habla al robot de cerca llega mucho más fuerte que el
fondo:

1. **Al abrir**: hacen falta `ONSET_SPEECH_FRAMES` frames seguidos de voz por
   encima de `max(RMS_THRESHOLD, ruido × NEAR_SNR_RATIO)`.
2. **Al cerrar**: el percentil 90 de los frames de voz de la utterance tiene que
   llegar a `NEAR_RMS_THRESHOLD` y seguir `NEAR_SNR_RATIO` por encima del ruido.
   Una frase que arrancó fuerte (un portazo, una sílaba) pero venía de lejos se
   cae acá y nunca llega a Whisper.

El **piso de ruido se mide en vivo** con los frames descartados (incluye el
murmullo lejano), así que en una sala ruidosa el filtro se endurece solo; está
topeado en `NOISE_FLOOR_MAX` para que un ruido fuerte sostenido no deje sordo al
robot. Cada descarte se loguea con el nivel medido:

```
VAD   ✗ DESCARTADO lejana/floja  nivel=0.0263 umbral=0.0550 ruido=0.0036
```

### Calibración

`NEAR_RMS_THRESHOLD` es el knob principal y **depende del mic, su ganancia y la
sala** — hay que calibrarlo una vez en el lugar donde va a laburar el robot:

```bash
python mic_level.py     # o `python mic_level.py N` para elegir mic
```

Hacé dos pasadas y anotá el `p90` que imprime el resumen:

1. Sala como es normalmente (gente hablando lejos) **sin** hablarle al robot →
   `p90_lejos`.
2. Hablándole vos desde donde le hablarías de verdad → `p90_cerca`.

Poné `NEAR_RMS_THRESHOLD` entre los dos, más cerca del primero: arrancá en
`p90_lejos × 2`, siempre por debajo de `p90_cerca × 0.6`. Si el robot te ignora,
bajalo; si sigue enganchando charlas ajenas, subilo. Se puede tocar sin editar
código, desde `.env`:

```bash
NEAR_RMS_THRESHOLD=0.07
NEAR_SNR_RATIO=3
```

## Frases del robot: una forma de decir cada cosa

Para que no se confundan entre sí (Vosk y Whisper confunden «parate»/«pará»,
«sentate»/«levántate»), cada intención tiene **una** frase (2026-11-13):

| Querés que… | Decí | Quién la resuelve |
|---|---|---|
| te escuche | «oye rai» | Pi (spotter) → «Sí, dime» |
| frene | **«rai, frena»** | Pi (spotter) → `brake`, sin LLM |
| se calle mientras habla | «basta rai» u «oye rai» | Pi (spotter) → `stop` |
| se siente | «rai, sentate» | LLM → `Sit` (si ya está sentado, nada) |
| se pare | «rai, levantate» / «rai, arriba» | LLM → `Stand` (si ya está parado, nada) |
| arranque el stack caído | «rai, arriba» | Pi → launcher (sólo si el orquestador no contesta) |
| parada de emergencia | «emergencia» / «peligro» | LLM server → `estop` (deja al robot sin control) |

- «pará», «stop», «basta» dichos al LLM **no** frenan ni hacen `estop`: el
  robot contesta «Para frenarme decí "rai, frena"». El server descarta
  cualquier `estop` sin «emergencia»/«peligro» en el texto
  (`llm-server-rai-026/app/safety.py`, `ground_estop`).
- `Sit`/`Stand` no son códigos del firmware: el orquestador
  (`R-AI-026/orchestrator/posture.py`) manda `StandSitToggle` sólo si hace falta.
- Ya no existen «para rai» (corte: chocaba con «Parate, RAI»), «rai,
  levántate» ni «rai, reinicia» (reiniciaban el stack).

## Wake word: "oye rai"

El robot descarta todo hasta que alguien lo llama. Hay dos modos (`WAKE_MODE`):

### Modo `audio` (default): spotter local + «Sí, dime»

Como un celular con Siri: un detector chico corre **siempre** sobre el audio
([`wake_spotter.py`](wake_spotter.py), Vosk con gramática cerrada), y mientras
el robot duerme **no se transcribe nada**. Al reconocer "oye rai" (o «che,
rai», «escuchame, rai», 2026-12-04) la Pi le
avisa al orquestador (`@@event:awake`) y el robot contesta **«Sí, dime»** por
el parlante de la Jetson (frase pre-generada, ~0.6 s; la Pi está muteada
mientras suena). Recién ahí las frases se transcriben (server o Groq).

```
>>> ¿viste el partido de ayer?
VAD   ✓ voz 1200 ms nivel=0.0812 ruido=0.0041
WAKE  ✗ DESCARTADO dormido: no transcribo hasta oír «oye rai»  nivel=0.0812
>>> oye rai
SPOT  ✓ oí «oye ray»
WAKE  ✓ DESPIERTO por audio, ventana 25s
VAD   ✗ DESCARTADO era el «oye rai», no hace falta transcribirlo  voz_ms=780
   (robot: «Sí, dime»)
>>> vení para acá
VAD   ✓ voz 900 ms nivel=0.1490 ruido=0.0041
STT   · «Vení para acá.» (0.61s)
NET   ✓ enviado «Vení para acá.» (0.01s)
```

- La frase de wake tiene que sonar *parecido*, no exacto: Vosk sólo puede
  devolver una de `WAKE_PHRASES` o `[unk]`, así que "hola rai" también suele
  disparar como "oye ray". "rai" no es palabra del español y sale como
  "ray"/"rey"; por eso las tres variantes están en el default. También
  «o sea rai», «oe/oi/ose ray»: así sale el «oye» dicho rápido.
- La frase se busca en **cualquier lugar** del resultado de Vosk, no sólo al
  final: con gramática, «oye rai, sentate» puede salir «oye ray frena».
- Decir "oye rai" mientras ya está despierto re-engancha el foco a quien lo
  dijo (y el robot contesta «Sí, dime» otra vez): otra persona puede tomar la
  palabra sin esperar a que se duerma.
- Eventos al orquestador (mismo socket del texto, prefijo `@@event:`):
  `awake` en **cada** wake, `asleep` cuando vence la ventana (`WAKE_WINDOW_S`;
  el orquestador hace sonar un chime grave), `doa:<grados>` con la dirección
  fijada y `stop` (orden de corte). Todo lo que suena manda
  `SPEAK_START`/`SPEAK_END`, así el mic no se escucha a sí mismo.
- El texto que llega a Groq después del wake pasa igual por el filtro de
  texto de abajo: si Whisper escribe "rai vení" se recorta a "vení". Con el
  nombre al final («Saludá, RAI») se manda lo de antes («Saludá»).

**Clips para medir el spotter** ([`wake_clips.py`](wake_clips.py)): se guardan
en `data/wake_clips/` los últimos `WAKE_CLIPS_KEEP` (300; 0 = apagado) audios
de frases cercanas dormido (`_dormido.wav`, ¿un «oye rai» que Vosk no
reconoció?), de cada wake (`_wake.wav`) y de las frases donde Whisper oyó el
nombre despierto (`_nombre.wav`), más `clips.jsonl` con lo que oyó Vosk
(`spot`). El evento `stt` del log trae `spot` y `clip`; `log_report.py` los
resume en la sección «Wake». Para escuchar uno desde la PC:
`scp rai26@10.2.69.200:RAI26_RaspberryPI/data/wake_clips/<archivo>.wav .`

### Arranque por voz: «rai, arriba»

Con el robot prendido pero el stack de la Jetson sin levantar, **«rai,
arriba»** (`LAUNCH_PHRASES`, en la gramática del spotter; en modo `text`, en
la transcripción) le pide al launcher de la
Jetson (`R-AI-026/orchestrator/launcher.py`, `LAUNCHER_IP`:`LAUNCHER_PORT`,
default las IPs de `ORCHESTRATOR_IP` y 9005) que corra
`start_orchestrator.sh` ([`launch_request.py`](launch_request.py)). Mientras
arranca la Pi vuelve a dormirse; si el preflight falla el robot lo dice por
su parlante. **Antes de llamar al launcher la Pi prueba el orquestador**
(`@@event:ping`): si contesta, no se llama al launcher y la frase vale como un
«oye rai» (evento `launch` con reply `UP`). Así nunca reinicia un stack que
anda: «RAI, sentate» mal oído como «rai levántate» lo reiniciaba (por eso ya
no hay «levántate» ni «reinicia» entre las frases).
`dev_orchestrator.sh` apunta también `LAUNCHER_IP` a tu PC: en dev nunca
arranca la Jetson. En el log persistente: eventos `launch` y `launch_done`.

### Modo `text`: sobre la transcripción

Sin modelo extra: cada frase que pasa el VAD se transcribe y se busca "rai" en
el texto ([`wake_word.py`](wake_word.py)). Más lento (~2 s hasta que se entera)
y gasta Groq aunque duerma; es el fallback si Vosk no arranca.

```
>>> ¿viste el partido de ayer?
WAKE  ✗ DESCARTADO dormido y no dijo mi nombre  texto=«¿viste el partido de ayer?»
>>> Rai, vení para acá
WAKE  ✓ DESPIERTO por «Rai, vení para acá» foco=0.0790 minimo=0.0474
NET   ✓ enviado «vení para acá» (0.01s)
```

- El match ignora mayúsculas, acentos y puntuación, acepta las variantes con las
  que Whisper suele escribirlo (`WAKE_WORDS`: rai, ray, rae, raid…, incluido
  "R.A.I.") y sólo lo busca en las primeras `WAKE_SEARCH_WORDS` palabras.
  Además, `STT_PROMPT` le pasa a Whisper el vocabulario del dominio para que
  escriba "RAI" y no invente.
- El nombre (y lo que venga antes) se recorta: al LLM le llega la instrucción
  sola. Si la frase es sólo "rai", se manda `WAKE_ACK_TEXT` para que conteste y
  se note que está escuchando (poné `""` para que despierte en silencio).
- **Atención a quien lo llamó**: despertarse no es "escuchar todo lo que pase
  el VAD durante N segundos". Al despertar se guarda el nivel de voz del "rai"
  y, mientras dure la ventana, sólo se aceptan frases que lleguen al menos a
  `nivel × ATTENTION_LEVEL_RATIO` (default 0.6) — se chequea **antes** de
  transcribir, así que el fondo de la sala ni gasta Whisper. La referencia
  sigue a la persona (EMA por frase) y decir "rai" de nuevo la re-engancha a
  quien lo dijo. Log: `WAKE ✗ DESCARTADO más flojo que quien me llamó`.
- Uso pensado: «oye rai» → «Sí, dime» → la orden **enseguida**; el robot
  contesta → la réplica **enseguida**. La ventana (`WAKE_WINDOW_S`, 6 s) es
  corta a propósito y **sólo corre mientras el mic escucha**: se congela
  mientras el robot habla (`SPEAK_START` → `SPEAK_END`) o hace una acción
  callada (`BUSY_START` → `BUSY_END`) y al terminar vuelve entera. «Rai,
  silencio» la cierra ya (`SLEEP`). Si empezás a hablar
  dentro de la ventana, no se cierra a mitad de frase. Después de mandar una
  orden espera hasta `REPLY_WAIT_S` (12 s) a que el robot conteste, así la
  latencia del LLM no lo duerme.
- «Oye rai, sentate» de corrido también anda: si tras el disparo del spotter
  seguís hablando (`WAKE_FOLLOW_SPEECH_MS` de voz en `WAKE_ACK_DECIDE_MS`), la
  frase entera va a Whisper, se le saca el nombre y no se dice «Sí, dime».

Desde `.env`:

```bash
WAKE_WORD_ENABLED=true    # false = como antes, atiende todo lo que pasa el VAD
WAKE_MODE=audio           # audio | text
WAKE_PHRASES=oye rai,oye ray,oye rey   # agregá "hola rai", "che rai"...
WAKE_WINDOW_S=6     # ventana corta tras «Sí, dime» / tras cada respuesta
REPLY_WAIT_S=12     # espera a que el robot conteste una orden
ATTENTION_LEVEL_RATIO=0.25      # sin array: nivel mínimo relativo a la conversación; 0 = off
ATTENTION_LEVEL_RATIO_ARRAY=0   # con array manda la dirección
```

## Tuning

All knobs live in [`config.py`](config.py): `BACKEND`, `MODEL_SIZE`,
`LANGUAGE`, `STT_PROMPT`, `VAD_AGGRESSIVENESS`, `SILENCE_MS`,
`PRE_SPEECH_PADDING_MS`, `MIN_UTTERANCE_MS`, los del foco del mic
(`RMS_THRESHOLD`, `NEAR_RMS_THRESHOLD`, `NEAR_SNR_RATIO`, `ONSET_SPEECH_FRAMES`,
`NOISE_FLOOR_*`), los del wake word (`WAKE_*`, `ATTENTION_*`), los del array
(`RESPEAKER_*`, `DOA_*`) y los de mientras habla (`SPEAK_*`). Los más
usados se pueden pisar desde `.env` — ver `.env.example`. Para el resto,
ver el root README.

## Log persistente (para analizar y ajustar el `.env`)

Además de la consola, `main.py` escribe TODO en `logs/stt-AAAA-MM-DD.jsonl`
(en la raíz del repo, fuera de git; [`log.py`](log.py)). Sobrevive reinicios
del servicio y de la Pi, un objeto JSON por línea, nunca audio:

- Cada línea de consola (`k`: ok/drop/info/warn/err/dim), con los números de
  los descartes como campos.
- Eventos estructurados (`k: "ev"`):
  - `config`: al arrancar, todos los parámetros de config.py, commit de git, voces conocidas.
  - `utt`: cada frase que cierra el VAD (aceptada o no, motivo, nivel p50/p90/máx, umbrales, ruido).
  - `weak`: voz que no llegó a abrir (rms máx vs umbral de apertura).
  - `stt`: destino final de cada frase (`enviada`, `otra_voz`, `dormido`, `vacia`, `eco_prompt`,
    `vieja`, `fuera_de_foco`, `nivel_atencion`, ...) con texto, latencia y confianza de
    Groq, similitud de voz y voz reconocida.
  - `hb`: el heartbeat (ruido, umbrales vivos, contadores).
  - `wake`: cada «oye rai» del spotter, aceptado o no, con su nivel.
  - `spk_recognize` / `spk_learn`: memoria de voces.

Resumen con números y pistas de qué tocar:

```bash
python log_report.py              # últimos 7 días
python log_report.py --days 1
python log_report.py --run last   # sólo desde el último arranque
```

Rotación: un archivo por día, se borran los de más de `LOG_KEEP_DAYS` (60) y,
si el total pasa `LOG_MAX_MB` (500), los más viejos. Con el robot quieto son
~7 MB/día. `LOG_DIR` cambia la carpeta; `LOG_PERSIST=0` lo apaga.

### Métricas de rendimiento (`logs/perf-AAAA-MM-DD.jsonl`)

En la misma carpeta, aparte del log de arriba, van las métricas del pipeline
con el formato común de los tres repos (contrato en
`R-AI-026/observability/PERF.md`): pocos registros por turno, sin texto, 90
días (`PERF_KEEP_DAYS`, `PERF_MAX_MB`, `PERF_DIR`; `PERF_ENABLED=0` las apaga).

- `pi.utterance`: cada frase que procesa el worker de STT, desde que el VAD la
  cerró hasta que se mandó (o se descartó), con cola, STT, huella de voz y envío.
- `pi.reply`: del envío al `SPEAK_START` del robot = la espera que siente la
  persona (lo mismo que `reply_s` del evento `speak`).
- `pi.wake`: cada «oye rai» del spotter, aceptado o con su motivo de rechazo.
- `config`: al arrancar, backend/modelo de STT, wake, VAD, umbrales de voz y
  los `id` de `changelog.py`.

Cada frase lleva un `turn` (10 hex, también en el evento `stt`) que viaja en
el JSON al orquestador (`turn_id`) y de ahí al LLM server: con eso
`R-AI-026/observability/perf_report.py` une los archivos de los tres equipos.
Para analizarlo, traer `logs/perf-*.jsonl` de la Pi junto con los de la Jetson
y el LLM server a una carpeta y correr el reporte ahí.

Tests (sin mic, sin Groq; simulan `webrtcvad`/`groq` si no están):

```bash
python3 -m unittest discover -s tests
```

### Grabación continua del mic (`data/recordings/`, para benchmarks)

`recorder.py` graba **todo** lo que entra por el mic — también mientras el
robot habla y el STT está muteado — para después probar pipelines nuevos con
audio real del robot (p. ej. el oído del server, `llm-server-rai-026/ear/`).
Viene prendido; `RECORD_AUDIO=0` en `.env` lo apaga.

- **Tope duro acumulado**: `RECORD_MAX_GB` (2) entre TODAS las corridas. Si una
  sesión graba 0.5 GB y otra 1.5 GB, no graba nunca más. El contador está en
  `data/recordings/budget.json`: borrar los WAV no lo resetea; borrar ese
  archivo sí (otra tanda de 2 GB). También corta si al disco le quedan menos
  de `RECORD_MIN_FREE_GB` (2).
- **Qué graba**: `RECORD_CHANNELS=processed` (default) = el ch0 del ReSpeaker,
  lo mismo que oye el STT, mono 16 kHz (2 GB ≈ 17 h); `all` = los 6 canales
  (procesado + 4 mics crudos + referencia; 2 GB ≈ 3 h), para probar
  beamforming o limpieza de ruido después.
- **Archivos**: `rec-AAAAMMDD-HHMMSS-<run>.wav` cortados cada
  `RECORD_SEGMENT_S` (300 s; el WAV queda válido aunque se corte la luz) e
  `index.jsonl` con `{"file", "sample", "t"}` al abrir cada archivo y cada
  minuto: `t` es la misma hora de pared que los eventos del log, así que
  cualquier `utt`, `wake` o `speak` de `stt-*.jsonl` se ubica en el audio
  (la Pi no tiene RTC: la hora puede estar corrida, pero es la misma en
  ambos). El `run` del nombre es el del log.
- Nunca frena el STT: escribe un hilo aparte; si la SD se traba, se pierden
  frames de la grabación (`dropped` en el evento `rec` y en el índice).
- Ojo: graba a toda la gente que hable cerca del robot.

Traer la tanda a la PC:

```bash
rsync -av rai26@<ip-pi>:~/RAI26_RaspberryPI/data/recordings/ ./recordings/
```

## Logs y diagnóstico

Cada línea es un evento: hora, **etapa** (siempre del mismo color) y un símbolo
que dice qué pasó. Sin buffer, así que sirve igual por SSH, `tmux` o redirigido
a un archivo.

```
HH:MM:SS.mmm ETAPA  símbolo mensaje
```

| Símbolo | Significa |
|---|---|
| `✓` verde | la frase pasó esta etapa (o algo se hizo bien) |
| `✗ DESCARTADO <razón>` amarillo | la frase **no sigue**; al lado, sólo los valores que explican la razón |
| `!` amarillo | aviso |
| `✖` rojo | error |
| `·` | info |
| gris | contexto (heartbeat, estado) |

Etapas, en el orden en que una frase las recorre: `AUDIO` (mic) → `SPOT`
(spotter "oye rai") → `VAD` (voz + cercanía) → `WAKE` (despierto/dormido y
foco) → `STT` (Groq) → `NET` (orquestador). `CTRL` son los SPEAK_START/END del
orquestador y `HB` el heartbeat.

Una frase que llega hasta el robot se ve así:

```
AUDIO ✓ primer frame del mic: escuchando
SPOT  ✓ oí «oye rai»
WAKE  ✓ DESPIERTO por audio, 25s foco=0.0812 minimo=0.0487
VAD   ▶ voz rms=0.0812 abre=0.0200
VAD   ✓ voz 1230 ms nivel=0.0790 ruido=0.0041
STT   · «vení para acá» (0.84s)
WAKE  sigue la charla, ventana +25s foco=0.0790
NET   ✓ enviado «vení para acá» (0.01s)
```

### Por qué NO escuchó

Todo descarte sale como `✗ DESCARTADO <razón>` en la etapa que lo decidió, con
los números que lo explican. Razones posibles:

| Línea | Qué pasó | Qué tocar |
|---|---|---|
| `VAD ✗ DESCARTADO muy corta  voz_ms=150 minimo_ms=400` | un golpe, una sílaba | `MIN_UTTERANCE_MS` |
| `VAD ✗ DESCARTADO lejana/floja  nivel=… umbral=… ruido=…` | voz de fondo, no de cerca | `NEAR_RMS_THRESHOLD` por debajo del `nivel` medido (o hablar más cerca) |
| `VAD ✗ DESCARTADO el robot empezó a hablar` | llegó `SPEAK_START` a mitad de frase | nada: es lo esperado |
| `VAD ✗ DESCARTADO era el «oye rai»…` | la frase de wake no se transcribe | nada |
| `WAKE ✗ DESCARTADO dormido: no transcribo hasta oír «oye rai»` | modo audio, nadie lo llamó | decir la frase de wake; ver `spotter oyó` en `HB` |
| `WAKE ✗ DESCARTADO más flojo que quien me llamó  nivel=… minimo=… foco=…` | otra persona más lejos que quien dijo "rai" | `ATTENTION_LEVEL_RATIO` |
| `WAKE ✗ DESCARTADO dormido y no dijo mi nombre  texto=«…»` | modo texto: transcribió pero no empezó con "rai" | `WAKE_WORDS` si Whisper escribió el nombre raro |
| `STT ✗ DESCARTADO Groq no devolvió texto` | error de Groq (línea `✖` arriba) o audio inaudible | API key / red / ganancia |
| `STT ✗ DESCARTADO eco del prompt de Whisper` | Whisper repitió `STT_PROMPT`: ruido | nada |
| `NET ✖ …` | transcribió bien pero no llegó al orquestador | IP / puerto / firewall |

`LOG_DEBUG=1` agrega lo que por defecto no sale: cada frame de voz que no llega
al umbral de apertura, los parciales de Vosk, el detalle de cada envío TCP.

### Heartbeat

Cada `LOG_HEARTBEAT_S` segundos (default 10) sale una línea `HB` en gris con lo
que vio el mic en esa ventana; sale en amarillo (`!`) si detecta un problema:

```
HB    voz 1.2s, fuerte 0.9s · ruido=0.0044 abre=0.0200 cerca=0.0550 · utt ok=1 desc=0 · total stt=1 env=1 · despierto foco=0.0790 minimo=0.0474 · spotter oyó «oye rai»
```

| Síntoma en `HB` | Significa | Qué tocar |
|---|---|---|
| `SIN AUDIO DEL MIC` | PortAudio no entrega audio | mic equivocado (`AUDIO_INPUT_DEVICE`), cable, `arecord -l` |
| `pocos frames` | el loop de captura se traba | mirar `AUDIO ! input overflow`, CPU |
| `sin voz (rms max 0.000x)` aunque hables | el mic está pero casi mudo | subir ganancia (`alsamixer`), otro device |
| `voz 1.2s, fuerte 0.0s` | webrtcvad ve voz pero no llega a `abre` | bajar `RMS_THRESHOLD` / subir ganancia; `LOG_DEBUG=1` muestra cada frame |
| `utt ok=0 desc=N` | se abren y se descartan | mirar los `✗ DESCARTADO` de arriba |
| `stt` no crece con `ok>0` | el hilo de STT está trabado | mirar `STT ✖` (Groq / API key / red) |
| `FALLIDAS=N` | no llega al orquestador | `NET ✖`: IP/puerto/firewall |
| `MUTE` todo el tiempo | se perdió un `SPEAK_END` | expira solo a los `MUTE_TIMEOUT_S`; revisar el orquestador |
| `spotter oyó «oye»` y nunca la frase completa | Vosk no reconoce la variante | `LOG_DEBUG=1`, `python wake_spotter.py`, agregar variante a `WAKE_PHRASES` |
| `spotter atrasado` | la Pi no da abasto | CPU |

Colores: se activan solos si stdout es una terminal. `LOG_COLOR=1` los fuerza
(útil con `| tee`), `LOG_COLOR=0` los apaga.

## Alimentación

Al arrancar (y cada `POWER_LOG_S` segundos, default 300) `main.py` loguea lo
que la Pi ve de su alimentación ([`battery.py`](battery.py)); también se puede
correr suelto con `python battery.py`:

```
POWER entrada 5V real: 5.08 V
POWER throttled=0x0  (ok)
```

- `entrada 5V real` (`EXT5V_V`, Pi 5): si baja de 4.8 V la Pi avisa y es
  probable que se reinicie o suelte el USB del mic.
- `throttled`: flags de undervoltage/throttling, ahora y desde el boot.

La Pi se alimenta por USB-C desde la salida USB-A del UPS (SunFounder
PiPower). Por ese cable no hay USB-PD (la Pi siempre asume 900 mA de fuente,
no importa) ni I2C, así que no se puede leer el % de batería del UPS desde la
Pi. Si aparece `hubo undervoltage desde el boot` seguido, el cable USB-A→C
cae bajo carga: probar cable más corto/grueso.

## Troubleshooting

- **`paInvalidSampleRate` when opening the stream** — the code already sets `PA_ALSA_PLUGHW=1` in `audio_capture.py` so PortAudio routes through ALSA's `plug` plugin and gets transparent sample-rate conversion. If you still see this, confirm the mic appears in `arecord -l` and that `libasound2-dev` is installed.
- **Mic not detected** — run `arecord -l`. If empty, check the USB cable and that your user is in the `audio` group (`groups | grep audio`).
- **Escucha pero nunca transcribe nada** — mirá la línea `HB` y la tabla de
  la sección *Logs y diagnóstico*: dice en qué etapa se queda (mic, VAD,
  umbral, STT, wake word o red).
- **`GROQ_API_KEY` not found** — make sure `.env` exists and you ran the script from a shell where the venv is activated; `python-dotenv` loads it at import time in `main.py`.
- **Model fails to load (local backend)** — verify `models/faster-whisper-<MODEL_SIZE>/` contains all four files (`config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt`) and that `MODEL_SIZE` in `config.py` matches the folder name.
- **El robot no me escucha a mí** — buscá la línea `✗ DESCARTADO`: dice la
  razón. `lejana/floja` → `NEAR_RMS_THRESHOLD` está muy alto para tu mic (poné
  el umbral debajo del `nivel` que imprime). `dormido y no dijo mi nombre` →
  transcribió bien pero no le dijiste "rai", o Whisper escribió el nombre de
  una forma que no está en `WAKE_WORDS`.
- **Sigue enganchando conversaciones ajenas** — subí `NEAR_RMS_THRESHOLD` (y/o
  `NEAR_SNR_RATIO`) con `mic_level.py` en la mano; el wake word tapa el resto.
- **High CPU / slow transcription** — on a Pi 5, stick to `tiny`, `base` or `small` for the local backend, or use the Groq backend.
- **No despierta con "oye rai"** — mirá `spotter oyó «…»` en la línea `HB`: es lo último que Vosk entendió. Si dice `«oye»` y nunca `«oye ray»`, probá `LOG_DEBUG=1` y `python wake_spotter.py`, hablá más cerca, o agregá la variante que veas a `WAKE_PHRASES`. Si aparece `spotter atrasado`, la Pi no da abasto.
- **Despierta solo** — sacá variantes de `WAKE_PHRASES` (dejá sólo `oye rai,oye ray`) o subí `WAKE_COOLDOWN_S`.
- **`DOA ✗ fuera de foco` contra quien lo llamó** — bajá `DOA_MIN_IN_FOCUS` (0.3) o subí `DOA_TOLERANCE_DEG`; mirá con `mic_level.py --doa` cuánto se dispersa el ángulo en esa sala.
- **`DoA CAÍDO` en el heartbeat / `ReSpeaker ... no responde por USB`** — permisos: falta la regla udev (sección 2) o el grupo `plugdev`. `python respeaker.py` lo confirma.
- **El ReSpeaker no aparece como 6 canales** — `arecord -D plughw:<card>,0 --dump-hw-params -d 1 /dev/null` tiene que decir `CHANNELS: 6`; si dice 1, tiene el firmware de 1 canal (flashear el de 6 con `dfu.py` de `respeaker/usb_4_mic_array`).

## Probar con tu PC como orquestador (Tailscale)

Para desarrollar el orquestador en tu compu sin tocar el robot: la Pi entra a
tu tailnet y `dev_orchestrator.sh` le apunta el STT a tu PC por esa red.

### Una vez: registrar la Pi en Tailscale

En la admin console de Tailscale generá una auth key (Settings → Keys →
Generate auth key; conviene *reusable* y con tag si usás ACLs). Después, en la
terminal de la Pi:

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up --auth-key tskey-auth-XXXXXXXXXXXX --hostname rai-pi
tailscale ip -4      # IP 100.x.y.z de la Pi: va en el orquestador para el mute (puerto 9001)
tailscale status     # tiene que aparecer tu PC
```

En la PC: Tailscale instalado y logueado en la misma tailnet, y el orquestador
escuchando en `0.0.0.0:9000` (no en `127.0.0.1`). Si el orquestador corre en
WSL2, la PC recibe en Windows pero WSL2 no lo ve: o instalás Tailscale dentro
de WSL, o activás `networkingMode=mirrored` en `%UserProfile%\.wslconfig`.
Windows Firewall va a preguntar la primera vez que Python escuche: permitir.

### Cada vez: apuntar la Pi a tu PC

```bash
./dev_orchestrator.sh mi-pc          # hostname de Tailscale, o la IP 100.x.y.z
```

Frena el servicio systemd (`STT_SERVICE`, default `rai26-stt`) o cualquier
`main.py` suelto, y corre `main.py` en primer plano con `ORCHESTRATOR_IP`
pisado por variable de entorno (el `.env` queda intacto). **Ctrl+C** vuelve
a levantar el servicio si estaba corriendo. Para forzar la vuelta a la Jetson:

```bash
./dev_orchestrator.sh --restore
```

Al arrancar imprime la IP Tailscale de la Pi y avisa si nada escucha en
`IP:9000` (orquestador apagado o firewall).

## Servicio en la Pi

En la Pi corre como servicio systemd `rai26-stt` (enabled): ejecuta
`start_stt.sh`, que hace `git pull --ff-only` y arranca `main.py` con la venv.
Deploy = push a `main` + `sudo systemctl restart rai26-stt`. Salida en
`journalctl -u rai26-stt`; el log persistente queda en `logs/`
(ver [Log persistente](#log-persistente-para-analizar-y-ajustar-el-env)).

Para correrlo a mano (frenando antes el servicio, que tiene el mic abierto):

```bash
sudo systemctl stop rai26-stt
source .venv/bin/activate && python main.py
```

## License

MIT
