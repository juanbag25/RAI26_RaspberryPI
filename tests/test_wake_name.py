"""Wake por nombre en el texto: vocativo («RAI, sentate») sí, mención no."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wake_word import WakeWord  # noqa: E402


class SaysNameTest(unittest.TestCase):
    def setUp(self) -> None:
        self.wake = WakeWord()

    def test_calls(self) -> None:
        for text in ("RAI, sentate.", "Oye RAI", "¡Hola, Ray!", "Saludá, RAI.",
                     "¿Estás bien, Ray?", "Saltá, rai, saltá.", "Y el baño, Ray, me estoy cagando.",
                     "Rey, plena emergencia.", "Osher Rai.", "¡Hosha Ray!",
                     "y ando oye Ray sentate", "Bla bla bla. Oye, Ray.", "rai vení"):
            with self.subTest(text=text):
                self.assertTrue(self.wake.says_name(text))

    def test_mentions(self) -> None:
        for text in ("¿Dónde está el rey?", "Mirá, aparece Ray durmiendo, amigo.",
                     "el otro día en la clase de rai hablamos", "Se le reí el sonido.",
                     "en teoría Ray paro de emergencia", "Andá al aula 009."):
            with self.subTest(text=text):
                self.assertFalse(self.wake.says_name(text))


class OrderTest(unittest.TestCase):
    """Qué le llega al LLM cuando la frase lo despierta."""

    def order(self, text: str) -> str | None:
        return WakeWord().filter(text)

    def test_order_after_name(self) -> None:
        self.assertEqual(self.order("RAI, sentate."), "sentate.")
        self.assertEqual(self.order("Oye Ray, andá al aula 009."), "andá al aula 009.")

    def test_order_before_name(self) -> None:
        self.assertEqual(self.order("Saludá, RAI."), "Saludá")
        self.assertEqual(self.order("Oye, saludá, RAI."), "saludá")

    def test_only_name_is_just_a_wake(self) -> None:
        # Sin instrucción: despierta y no manda texto (el «Sí, dime» va aparte).
        self.assertIsNone(self.order("¡Oye, Ray!"))
        self.assertIsNone(self.order("Osher Rai."))

    def test_previous_sentence_is_not_the_order(self) -> None:
        # Charla y después el llamado: la charla no se manda como orden.
        self.assertIsNone(self.order("No sé si anda el parlante. ¡Oye Ray!"))

    def test_last_call_wins(self) -> None:
        self.assertEqual(self.order("Oye, Ray. Sí, dime. Oye, Ray, levantate."), "levantate.")

    def test_mention_while_asleep_is_ignored(self) -> None:
        self.assertIsNone(self.order("Mirá, aparece Ray durmiendo."))


if __name__ == "__main__":
    unittest.main()
