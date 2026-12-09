"""Reproduce el pipeline de escucha de la Pi sobre grabaciones (recorder.py).

Pasa cada WAV, frame a frame y en tiempo de audio (determinista), por el MISMO
VAD + filtro de nivel de vad.py y, si se pide, por el spotter de Vosk
(wake_spotter.py) sin hilo. Escribe un JSONL con cada frase que el VAD habría
mandado a transcribir y cada wake que habría oído Vosk, en muestras del WAV
para cruzarlo con las etiquetas (regions_gold.jsonl).

Los umbrales salen de config.py, o sea del entorno: cada variante es una
corrida con otras variables. Ejemplo (los valores en vivo del 20/11–01/12):

    LOG_PERSIST=0 RMS_THRESHOLD=0.02 NEAR_RMS_THRESHOLD=0.05 NEAR_SNR_RATIO=1.2 \\
    MIN_UTTERANCE_MS=100 python replay.py datasets/.../recordings -o vivo.jsonl --spot

Sin la Pi: no hay mute mientras habla el robot ni ventana de despierto; mide
sólo qué deja pasar el VAD y qué oye el spotter.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

from config import FRAME_MS, SAMPLE_RATE

FRAME = SAMPLE_RATE * FRAME_MS // 1000


def _frames(path: str):
    with sf.SoundFile(path) as f:
        if f.samplerate != SAMPLE_RATE:
            raise ValueError(f"{path}: {f.samplerate} Hz, se esperaba {SAMPLE_RATE}")
        for block in f.blocks(blocksize=FRAME * 200, dtype="int16", always_2d=True):
            mono = block[:, 0]
            for i in range(0, len(mono) - FRAME + 1, FRAME):
                yield mono[i:i + FRAME]


def replay_file(path: str, spot: bool, out) -> dict:
    # Estado nuevo por archivo: cada WAV es (un tramo de) una corrida aparte.
    from vad import VoiceActivityDetector
    vad = VoiceActivityDetector()
    spotter = None
    if spot:
        from config import BRAKE_PHRASES, LAUNCH_PHRASES, SPEAK_STOP_PHRASES
        from wake_spotter import WakeSpotter
        spotter = WakeSpotter(SPEAK_STOP_PHRASES, LAUNCH_PHRASES, BRAKE_PHRASES, threaded=False)
    name = os.path.basename(path)
    n_utt = n_wake = 0
    sample = 0
    for frame in _frames(path):
        sample += FRAME
        t = sample / SAMPLE_RATE
        raw = frame.tobytes()
        accepted, audio = vad.process_frame(raw, t=t)
        if accepted and vad.last_span:
            s0, s1 = vad.last_span
            out.write(json.dumps({"k": "utt", "file": name, "s0": int(s0 * SAMPLE_RATE),
                                  "s1": int(s1 * SAMPLE_RATE), "dur_s": round(s1 - s0, 3),
                                  "level": round(vad.last_level, 5),
                                  "noise": round(vad.noise_floor, 5)}) + "\n")
            n_utt += 1
        if spotter is not None:
            spotter.process(raw)
            heard = spotter.take_detection()
            if heard:
                out.write(json.dumps({"k": "wake", "file": name, "s": sample,
                                      "heard": heard}) + "\n")
                n_wake += 1
    return {"file": name, "s": sample / SAMPLE_RATE, "utt": n_utt, "wake": n_wake}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="carpeta con rec-*.wav o un WAV")
    ap.add_argument("-o", "--out", required=True, help="JSONL de salida")
    ap.add_argument("--spot", action="store_true", help="correr también Vosk (más lento)")
    args = ap.parse_args()
    files = ([args.src] if os.path.isfile(args.src)
             else sorted(glob.glob(os.path.join(args.src, "rec-*.wav"))))
    # Un corte de luz deja WAVs vacíos (0 bytes, sin cabecera).
    files = [p for p in files if os.path.getsize(p) > 0]
    if not files:
        sys.exit(f"no hay WAV en {args.src}")
    t0 = time.monotonic()
    total = {"s": 0.0, "utt": 0, "wake": 0}
    with open(args.out, "w") as out:
        for path in files:
            r = replay_file(path, args.spot, out)
            for k in total:
                total[k] += r[k]
            print(json.dumps(r), file=sys.stderr, flush=True)
    print(json.dumps({"total": total, "wall_s": round(time.monotonic() - t0, 1)}),
          file=sys.stderr)


if __name__ == "__main__":
    main()
