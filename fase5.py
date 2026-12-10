"""Fase 5 del plan de escucha a distancia: grabación con el robot (~1 h).

Tres pasos (ver PLAN_ESCUCHA_A_DISTANCIA.md, «Fase 5»):

1. Guion, para imprimir y llevar (orden fijo, una fila por intento):

       python fase5.py guion --md > guion.md

2. Marcas, en la Pi (por SSH, así el reloj es el mismo que el del log):
   antes de decir cada frase el operador aprieta Enter. Queda
   `logs/fase5-AAAAMMDD-HHMM.jsonl`.

       .venv/bin/python fase5.py marcar --condicion "sala con charla"

   Enter = digo la frase · `r` = repetir la anterior · `s` = saltar ·
   `q` = terminar. Los bloques de charla libre se marcan al empezar y al
   terminar (falsas activaciones por hora).

3. Reporte, con los logs de la Pi (`logs/stt-*.jsonl`, `logs/perf-*.jsonl`
   y las marcas; en la Pi o copiados a una carpeta):

       python fase5.py reporte logs/fase5-20261212-1530.jsonl [--logs logs]

   Por distancia × volumen: % de llamados tomados, distancia máxima con
   ≥ 80 %, error de texto (WER) de la orden, latencia fin de voz → robot
   (p50/p90), frases sin nombre respondidas / ignoradas y falsas activaciones.

Sólo biblioteca estándar: corre en la Pi o en la PC.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import time
import unicodedata

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = os.getenv("LOG_DIR", "") or os.path.join(ROOT, "logs")

DISTANCES = (1, 3, 5, 10, 15, 20)
VOLUMES = ("normal", "alta", "grito")
# Órdenes que no mueven al robot de lugar (de lejos no se ve si va a chocar).
ORDERS = ("sentate", "parate", "saludá", "¿qué hora es?", "contame un chiste corto")
NEGATIVES = ("mirá, ahí está RAI", "el robot se llama RAI", "¿viste lo que hizo el robot?",
             "después vamos a comer", "pasame eso, porfa", "¿a qué hora termina la clase?")
# Ventana de un intento: hasta la marca siguiente, como mucho esto.
TRIAL_WINDOW_S = 15.0

# kind: qué se mide.
#   nombre_orden: «RAI, <orden>»  -> tomado = la orden llegó al robot
#   hola:         «hola RAI»      -> tomado = despertó
#   oye_orden:    «oye RAI» … (esperar el «Sí, dime») … «<orden>»
#   sin_nombre:   orden sin el nombre, con el robot recién habiendo contestado
#   negativo:     no es para él  -> «falsa» si despertó o contestó
#   charla:       bloque libre de N minutos (falsas activaciones por hora)


def make_script() -> list[dict]:
    trials: list[dict] = []
    k = 0

    def add(block: str, dist: float, vol: str, kind: str, phrase: str, facing: str = "frente",
            note: str = "") -> None:
        trials.append({"id": len(trials) + 1, "block": block, "dist_m": dist, "vol": vol,
                       "facing": facing, "kind": kind, "phrase": phrase, "note": note})

    for dist in DISTANCES:
        for vol in VOLUMES:
            if dist == 1 and vol == "grito":
                continue
            for _ in range(2):
                add("distancia", dist, vol, "nombre_orden", f"RAI, {ORDERS[k % len(ORDERS)]}")
                k += 1
            add("distancia", dist, vol, "hola", "hola RAI")
            add("distancia", dist, vol, "oye_orden", f"oye RAI … {ORDERS[k % len(ORDERS)]}",
                note="esperá el «Sí, dime» antes de la orden")
            k += 1
    for dist in (5, 10):
        for vol in ("normal", "alta"):
            for _ in range(2):
                add("de_costado", dist, vol, "nombre_orden", f"RAI, {ORDERS[k % len(ORDERS)]}",
                    facing="costado")
                k += 1
    for dist in (3, 10):
        add("sin_nombre", dist, "alta", "oye_orden", "oye RAI … ¿cómo estás?",
            note="abre la charla; las siguientes sin el nombre, apenas termine de hablar")
        for phrase in ("¿y vos qué hacés?", "contame algo de ITBA", "sentate"):
            add("sin_nombre", dist, "alta", "sin_nombre", phrase)
    for i, phrase in enumerate(NEGATIVES):
        add("negativos", 3 if i % 2 else 8, "normal", "negativo", phrase,
            note="dicho entre ustedes, sin mirar al robot")
    for dist in (3, 10):
        for vol in ("alta", "grito"):
            add("caminando", dist, vol, "nombre_orden", f"RAI, {ORDERS[k % len(ORDERS)]}",
                note="con el robot caminando (wasd o una misión)")
            k += 1
    add("charla", 0, "-", "charla", "10 min de charla normal cerca del robot, sin llamarlo",
        note="Enter al empezar y otra vez al terminar")
    return trials


def cmd_script(args) -> None:
    trials = make_script()
    if not args.md:
        print(json.dumps(trials, ensure_ascii=False, indent=1))
        return
    print("# Guion fase 5 — escucha a distancia\n")
    print("Enter en `fase5.py marcar` ANTES de decir cada frase. Con el robot")
    print("despierto, esperá a que se duerma (chime) antes del intento siguiente,")
    print("salvo en el bloque «sin_nombre».\n")
    block = None
    for t in trials:
        if t["block"] != block:
            block = t["block"]
            print(f"\n## {block}\n\n| # | dist | volumen | de | frase | nota |\n|---|---|---|---|---|---|")
        print(f"| {t['id']} | {t['dist_m']} m | {t['vol']} | {t['facing']} | {t['phrase']} | {t['note']} |")
    print(f"\n{len(trials)} intentos.")


def cmd_mark(args) -> None:
    trials = make_script()
    os.makedirs(args.logs, exist_ok=True)
    path = os.path.join(args.logs, time.strftime("fase5-%Y%m%d-%H%M.jsonl"))
    with open(path, "a", encoding="utf-8") as out:
        def write(rec: dict) -> None:
            out.write(json.dumps({"t": round(time.time(), 3), **rec}, ensure_ascii=False) + "\n")
            out.flush()

        write({"k": "session", "condicion": args.condicion, "trials": len(trials)})
        i = max(0, args.desde - 1)
        last = None
        while i < len(trials):
            t = trials[i]
            print(f"\n[{t['id']}/{len(trials)}] {t['block']} · {t['dist_m']} m · {t['vol']} · {t['facing']}")
            print(f"    «{t['phrase']}»" + (f"   ({t['note']})" if t["note"] else ""))
            answer = input("    Enter = la digo ahora · r = repetir anterior · s = saltar · q = salir > ")
            answer = answer.strip().lower()
            if answer == "q":
                break
            if answer == "s":
                write({"k": "skip", **t})
                i += 1
                continue
            if answer == "r" and last is not None:
                write({"k": "mark", "repeat": True, **last})
                continue
            write({"k": "mark", **t})
            if t["kind"] == "charla":
                input("    … charla en curso. Enter al terminar > ")
                write({"k": "charla_end", "id": t["id"]})
            last = t
            i += 1
    print(f"\nMarcas en {path}")


# -- reporte ----------------------------------------------------------------

def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-zñ0-9]+", text)


def wer(expected: str, got: str) -> float | None:
    ref, hyp = normalize(expected), normalize(got)
    if not ref:
        return None
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


def load_jsonl(paths: list[str]) -> list[dict]:
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    return records


def order_of(trial: dict) -> str:
    phrase = trial["phrase"]
    if "…" in phrase:
        return phrase.split("…", 1)[1]
    return re.sub(r"^\s*(hola\s+)?rai\s*,?\s*", "", phrase, flags=re.I)


def pct(values: list[float], q: float) -> str:
    values = sorted(v for v in values if v is not None)
    if not values:
        return "-"
    return f"{values[min(len(values) - 1, int(q / 100 * len(values)))]:.0f}"


def cmd_report(args) -> None:
    marks = load_jsonl([args.marcas])
    session = next((m for m in marks if m.get("k") == "session"), {})
    trial_marks = [m for m in marks if m.get("k") == "mark"]
    if not trial_marks:
        print("Sin marcas.")
        return
    t_first = trial_marks[0]["t"] - 60
    t_last = max(m["t"] for m in marks) + 60
    logs = load_jsonl(sorted(glob.glob(os.path.join(args.logs, "stt-*.jsonl"))))
    logs = [r for r in logs if t_first <= r.get("t", 0) <= t_last]
    perf_recs = load_jsonl(sorted(glob.glob(os.path.join(args.logs, "perf-*.jsonl"))))
    perf_by_turn: dict[str, dict] = {}
    for r in perf_recs:
        if r.get("turn") and r.get("stage") in ("pi.utterance", "pi.reply"):
            perf_by_turn.setdefault(r["turn"], {})[r["stage"]] = r.get("ms")

    evs = [r for r in logs if r.get("k") == "ev"]
    stts = [r for r in evs if r.get("ev") == "stt"]
    wakes = [r for r in evs if r.get("ev") == "wake" and r.get("accepted")]
    ignored = [r for r in evs if r.get("ev") == "ignored"]

    starts = sorted(m["t"] for m in marks if m.get("k") in ("mark", "charla_end"))

    def window(t0: float) -> tuple[float, float]:
        nxt = next((t for t in starts if t > t0), t0 + TRIAL_WINDOW_S)
        return t0, min(nxt, t0 + TRIAL_WINDOW_S)

    rows = []
    for m in trial_marks:
        if m["kind"] == "charla":
            continue
        a, b = window(m["t"])
        in_w = [r for r in stts if a <= r["t"] < b]
        sent = [r for r in in_w if r.get("outcome") == "enviada"]
        woke = (any(r.get("woke") or r.get("name_wake") for r in in_w)
                or any(a <= r["t"] < b for r in wakes))
        ign = any(a <= r["t"] < b for r in ignored)
        kind = m["kind"]
        if kind == "hola":
            taken = woke
        elif kind in ("nombre_orden", "oye_orden"):
            taken = bool(sent) and (kind == "nombre_orden" or woke)
        elif kind == "sin_nombre":
            taken = bool(sent) and not ign
        else:  # negativo
            taken = woke or (bool(sent) and not ign)
        best = min((r for r in sent), default=None,
                   key=lambda r: wer(order_of(m), r.get("sent_text", "")) or 0)
        err = wer(order_of(m), best.get("sent_text", "")) if best is not None and kind != "hola" else None
        lat = None
        if best is not None and best.get("turn") in perf_by_turn:
            p = perf_by_turn[best["turn"]]
            if p.get("pi.utterance") is not None and p.get("pi.reply") is not None:
                lat = p["pi.utterance"] + p["pi.reply"]
        rows.append({**m, "taken": taken, "wer": err, "lat_ms": lat, "ignored": ign,
                     "heard": " | ".join(r.get("text", "") for r in in_w)})

    print(f"# Fase 5 — {session.get('condicion', '?')} — {len(rows)} intentos\n")
    calls = [r for r in rows if r["kind"] in ("nombre_orden", "hola", "oye_orden")]
    print("## Llamados tomados (% por distancia × volumen, de frente)\n")
    print("| dist | " + " | ".join(VOLUMES) + " |\n|---|" + "---|" * len(VOLUMES))
    best_dist: dict[str, float] = {}
    for dist in DISTANCES:
        cells = []
        for vol in VOLUMES:
            cell = [r for r in calls if r["dist_m"] == dist and r["vol"] == vol
                    and r["facing"] == "frente" and r["block"] == "distancia"]
            if not cell:
                cells.append("-")
                continue
            share = sum(r["taken"] for r in cell) / len(cell)
            if share >= 0.8:
                best_dist[vol] = max(best_dist.get(vol, 0), dist)
            cells.append(f"{share:.0%} ({len(cell)})")
        print(f"| {dist} m | " + " | ".join(cells) + " |")
    print("\nDistancia máxima con ≥ 80 %: "
          + ", ".join(f"{v} {best_dist.get(v, 0)} m" for v in VOLUMES))

    def summary(label: str, sel: list[dict]) -> None:
        if not sel:
            return
        wers = [r["wer"] for r in sel if r["wer"] is not None]
        lats = [r["lat_ms"] for r in sel if r["lat_ms"] is not None]
        w = f"{statistics.mean(wers):.0%}" if wers else "-"
        print(f"| {label} | {sum(r['taken'] for r in sel)}/{len(sel)} | {w} | "
              f"{pct(lats, 50)} / {pct(lats, 90)} |")

    print("\n## Por bloque\n\n| bloque | tomados | WER orden | latencia p50 / p90 (ms) |\n|---|---|---|---|")
    for block in ("distancia", "de_costado", "caminando", "sin_nombre"):
        summary(block, [r for r in rows if r["block"] == block and r["kind"] != "negativo"])
    for dist in DISTANCES:
        summary(f"distancia {dist} m", [r for r in calls if r["dist_m"] == dist and r["block"] == "distancia"])

    neg = [r for r in rows if r["kind"] == "negativo"]
    if neg:
        print(f"\nNegativos tomados (falsos): {sum(r['taken'] for r in neg)}/{len(neg)}")
    sin = [r for r in rows if r["kind"] == "sin_nombre"]
    if sin:
        print(f"Sin nombre: respondidas {sum(r['taken'] for r in sin)}/{len(sin)}, "
              f"ignoradas por el LLM {sum(r['ignored'] for r in sin)}")

    for m in (x for x in trial_marks if x["kind"] == "charla"):
        end = next((x["t"] for x in marks if x.get("k") == "charla_end" and x.get("id") == m["id"]), None)
        if end is None:
            continue
        hours = (end - m["t"]) / 3600
        n_wake = sum(1 for r in wakes if m["t"] <= r["t"] < end) + sum(
            1 for r in stts if m["t"] <= r["t"] < end and r.get("name_wake"))
        n_sent = sum(1 for r in stts if m["t"] <= r["t"] < end and r.get("outcome") == "enviada")
        n_ign = sum(1 for r in ignored if m["t"] <= r["t"] < end)
        print(f"\nCharla libre ({hours * 60:.0f} min): {n_wake / hours:.1f} despertares/h, "
              f"{n_sent} frases al robot, {n_ign} ignoradas por el LLM "
              f"→ {(n_sent - n_ign) / hours:.1f} respuestas falsas/h")

    if args.detalle:
        print("\n## Detalle\n\n| # | dist | vol | tipo | tomado | WER | oyó |\n|---|---|---|---|---|---|---|")
        for r in rows:
            w = "-" if r["wer"] is None else f"{r['wer']:.0%}"
            print(f"| {r['id']} | {r['dist_m']} | {r['vol']} | {r['kind']} | {'sí' if r['taken'] else 'no'} "
                  f"| {w} | {r['heard'][:80]} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("guion", help="el guion (JSON, o --md para imprimir)")
    p.add_argument("--md", action="store_true")
    p.set_defaults(func=cmd_script)
    p = sub.add_parser("marcar", help="marcar cada intento (correr en la Pi)")
    p.add_argument("--condicion", default="sala tranquila")
    p.add_argument("--desde", type=int, default=1, help="retomar desde el intento N")
    p.add_argument("--logs", default=LOGS)
    p.set_defaults(func=cmd_mark)
    p = sub.add_parser("reporte", help="cruzar las marcas con los logs de la Pi")
    p.add_argument("marcas")
    p.add_argument("--logs", default=LOGS)
    p.add_argument("--detalle", action="store_true")
    p.set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
