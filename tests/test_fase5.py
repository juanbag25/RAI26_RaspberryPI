"""fase5.py: el reporte cruza las marcas con el log de la Pi."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fase5  # noqa: E402


class Fase5ReportTest(unittest.TestCase):
    def test_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trials = fase5.make_script()
            first = trials[0]                      # «RAI, sentate» a 1 m
            hola = next(t for t in trials if t["kind"] == "hola")
            neg = next(t for t in trials if t["kind"] == "negativo")
            t0 = 1_800_000_000.0
            marks = [{"t": t0 - 1, "k": "session", "condicion": "prueba"},
                     {"t": t0, "k": "mark", **first},
                     {"t": t0 + 20, "k": "mark", **hola},
                     {"t": t0 + 40, "k": "mark", **neg}]
            path = os.path.join(tmp, "fase5-x.jsonl")
            with open(path, "w") as f:
                f.writelines(json.dumps(m) + "\n" for m in marks)
            stt = [{"t": t0 + 3, "k": "ev", "ev": "stt", "outcome": "enviada", "turn": "a1",
                    "text": "RAI, sentate.", "sent_text": "sentate.", "called": True, "woke": True},
                   # el «hola RAI» no se oyó; el negativo no despertó
                   {"t": t0 + 43, "k": "ev", "ev": "stt", "outcome": "dormido", "text": "el robot se llama Ray"}]
            with open(os.path.join(tmp, "stt-2027-01-15.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in stt)
            with open(os.path.join(tmp, "perf-2027-01-15.jsonl"), "w") as f:
                f.write(json.dumps({"turn": "a1", "stage": "pi.utterance", "ms": 150.0}) + "\n")
                f.write(json.dumps({"turn": "a1", "stage": "pi.reply", "ms": 900.0}) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                args = type("A", (), {"marcas": path, "logs": tmp, "detalle": True})
                fase5.cmd_report(args)
        text = out.getvalue()
        self.assertIn("| 1 m | 50% (2) |", text)          # sentate sí, hola no
        self.assertIn("Negativos tomados (falsos): 0/1", text)
        self.assertIn("1050 / 1050", text)                # latencia fin de voz -> robot

    def test_wer(self) -> None:
        self.assertEqual(fase5.wer("sentate", "Sentate."), 0.0)
        self.assertEqual(fase5.wer("contame un chiste", "contame chiste"), 1 / 3)


if __name__ == "__main__":
    unittest.main()
