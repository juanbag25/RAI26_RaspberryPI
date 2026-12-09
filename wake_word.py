"""Wake word: el robot sólo atiende cuando lo llaman por su nombre.

Sin esto, cualquier frase que sobreviva al VAD termina en el LLM — incluida
media conversación ajena que pasó el filtro de cercanía. Con esto el filtro es
explícito: hasta que alguien dice "rai", todo lo transcripto se descarta.

El match es sobre el TEXTO ya transcripto (no un keyword spotter sobre audio):
el pipeline igual transcribe la utterance, así que sale gratis y no agrega
modelos ni dependencias. Se normaliza a minúsculas sin acentos ni puntuación y
se busca el nombre (WAKE_WORDS) usado como VOCATIVO en cualquier parte de la
frase: «RAI, sentate», «oye RAI», «Saludá, RAI» sí; «el perro Ray durmiendo»
no (ver `_find`). Más el "R.A.I." -> "r a i" -> "rai" deletreado al principio.
Desde 2026-12-05 también dormido en modo audio (ASLEEP_STT): Whisper en el
server oye el nombre mejor que Vosk de lejos.

Una vez despierto queda una ventana CORTA de WAKE_WINDOW_S segundos para
seguir la charla sin repetir el nombre. La ventana sólo corre mientras el mic
ESCUCHA: no corre mientras el robot habla (SPEAK_START -> `pause("speak")`,
mic muteado) ni mientras hace una acción callada (BUSY_START del orquestador
-> `pause("busy")`: pasos, posturas, trucos), y vuelve a empezar entera cuando
termina (SPEAK_END / BUSY_END -> `resume`): «Sí, dime» -> la orden enseguida;
respuesta -> la réplica enseguida. Antes (`hold`) el mute sólo estiraba la
ventana y una acción callada la dejaba vencer a mitad del movimiento.
`sleep` (también «rai, silencio» -> SLEEP del orquestador) la cierra ya. Tras mandar una orden se espera hasta REPLY_WAIT_S a que el robot
empiece a contestar (`await_reply`), así la latencia del LLM no lo duerme.

Atención: despertarse no es "escuchar todo lo que pase el VAD durante N
segundos" sino "prestarle atención a QUIEN me llamó". Con el ReSpeaker eso lo
decide la DIRECCIÓN (doa.py, en main.py). Sin array queda un criterio de
NIVEL: mientras dure la ventana sólo se aceptan frases que lleguen a
referencia × ratio (`accepts_level`, consultado por main.py ANTES de
transcribir). La referencia NO es el volumen del «oye rai» — la gente lo dice
fuerte y después baja la voz para la instrucción — sino la primera frase
aceptada después del wake, y la sigue con una EMA.

Cada wake (también uno nuevo estando ya despierto: otra persona toma el foco)
incrementa `wake_seq`; main.py lo usa para avisarle al orquestador, que
contesta «Sí, dime».
"""

from __future__ import annotations

import threading
import time
import unicodedata

from log import dim, drop, fmt, ok
from config import (
    ATTENTION_FOLLOW_ALPHA,
    ATTENTION_LEVEL_RATIO,
    BUSY_TIMEOUT_S,
    MUTE_TIMEOUT_S,
    REPLY_WAIT_S,
    WAKE_ACK_TEXT,
    WAKE_SEARCH_WORDS,
    WAKE_WINDOW_S,
    WAKE_WORD_ENABLED,
    WAKE_WORDS,
)

_PUNCT_KEEP = "0123456789abcdefghijklmnopqrstuvwxyz "
# Cómo transcribe Whisper el "rai" de un «oye rai» que el spotter ya
# confirmó. NO están en WAKE_WORDS porque, para despertar por texto, "rey"
# suelto daría falsos positivos.
_WAKE_LOOKALIKES = {"rey", "rei", "rail"}
# Muletillas que van con el nombre y no son una orden: «oye», y como Whisper
# transcribe a veces el «oye» («O sea, RAI», «Ose, RAI», «¡Ocho, RAI!»). Con el
# nombre al FINAL («Saludá, RAI») lo que viene antes es la orden, salvo que
# sea sólo esto.
_WAKE_FILLERS = {"oye", "oi", "oe", "ey", "hey", "ei", "eh", "ah", "o", "sea", "ose",
                 "osha", "ocho", "che", "hola", "se", "y", "a", "bueno", "vamos", "ok",
                 "okey", "dale",
                 # Más «oye» según Whisper (grabaciones 20/11–01/12): «Osher
                 # Rai», «¡Hosha Ray!», «José Ray», «¿Tosha Ray?», «Rosha Rai».
                 "osher", "hosha", "jose", "tosha", "rosha", "oshe", "oya",
                 # Llamadas: «escuchame, RAI», «buen día, RAI», «gracias, RAI».
                 "escuchame", "escucha", "mira", "buen", "buenas", "dia", "gracias", "chau",
                 "adios", "perdon", "disculpa"}
# Llamadas que, justo antes del nombre, lo hacen vocativo aunque Whisper no
# ponga puntuación («y ando oye Ray sentate»).
_CALL_WORDS = {"oye", "oi", "oe", "ey", "hey", "che", "hola", "escuchame", "osher", "hosha",
               "tosha", "rosha", "oshe", "oya", "ose"}
# Fin de oración: lo que se dijo antes es otra frase (no es la orden).
_SENTENCE_END = ".!?…"
# Puntuación que separa un vocativo («Saludá, RAI», «RAI, sentate»).
_PAUSE = ",;:" + _SENTENCE_END


def normalize(text: str) -> str:
    """minúsculas, sin acentos, sin puntuación, espacios colapsados."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    cleaned = "".join(c if c in _PUNCT_KEEP else " " for c in stripped)
    return " ".join(cleaned.split())


class WakeWord:
    """Estado despierto/dormido + extracción del texto útil de cada frase."""

    def __init__(self, level_ratio: float = ATTENTION_LEVEL_RATIO) -> None:
        self._words = {normalize(w) for w in WAKE_WORDS if normalize(w)}
        self._lock = threading.Lock()
        self._awake_until = 0.0
        # Pausas de la ventana: motivo ("speak", "busy") -> tope (monotonic).
        # Con alguna activa está despierto aunque _awake_until haya pasado.
        self._pauses: dict[str, float] = {}
        # Nivel (p90 RMS) de la voz a la que le estamos prestando atención.
        # 0 = todavía sin referencia (recién despierto): la toma de la primera
        # frase aceptada.
        self._focus_level = 0.0
        self._level_ratio = level_ratio
        # Wakes que hay que anunciar (cada uno -> evento `awake`).
        self._wake_seq = 0
        # Todos los wakes, anunciados o no (main.py: ¿esta frase despertó?).
        self._wakes = 0
        # Se llama (fuera del lock) cada vez que sube `wake_seq`: main.py
        # despierta al emisor de eventos para que el «Sí, dime» salga ya.
        self.on_announce = None

    # -- estado ---------------------------------------------------------------

    def _prune(self, now: float) -> None:
        """Pausas vencidas (se perdió el END): cuentan como terminadas en su
        tope, y desde ahí corre la ventana entera. Con el lock tomado."""
        for reason, until in list(self._pauses.items()):
            if now >= until:
                del self._pauses[reason]
                self._awake_until = max(self._awake_until, until + WAKE_WINDOW_S)

    def _awake(self, now: float) -> bool:
        self._prune(now)
        return bool(self._pauses) or now < self._awake_until

    def is_awake(self) -> bool:
        with self._lock:
            return self._awake(time.monotonic())

    def paused(self) -> bool:
        with self._lock:
            self._prune(time.monotonic())
            return bool(self._pauses)

    def refresh(self) -> None:
        """Renueva la ventana si ya estaba despierto (no lo despierta)."""
        with self._lock:
            now = time.monotonic()
            if self._awake(now) and not self._pauses:
                self._awake_until = now + WAKE_WINDOW_S

    def pause(self, reason: str, max_s: float | None = None) -> None:
        """La ventana deja de correr mientras dure `reason`: "speak" (el robot
        habla, mic muteado) o "busy" (hace una acción). Sólo si está despierto:
        un robot que habla dormido no despierta al mic. `max_s`: tope por si
        el fin no llega (SPEAK_END/BUSY_END perdido)."""
        if max_s is None:
            max_s = MUTE_TIMEOUT_S + 1.0 if reason == "speak" else BUSY_TIMEOUT_S
        with self._lock:
            now = time.monotonic()
            if self._awake(now):
                self._pauses[reason] = now + max_s

    def resume(self, reason: str) -> None:
        """Terminó `reason`: si no queda otra pausa, vuelve a correr la
        ventana ENTERA desde ahora. Sin pausa de ese motivo (un SPEAK_END
        suelto) es un refresh."""
        with self._lock:
            now = time.monotonic()
            if self._pauses.pop(reason, None) is None:
                if self._awake(now) and not self._pauses:
                    self._awake_until = now + WAKE_WINDOW_S
                return
            self._prune(now)
            if not self._pauses:
                self._awake_until = max(self._awake_until, now + WAKE_WINDOW_S)

    def hold(self) -> None:
        """Compat: SPEAK_START (= pause("speak"))."""
        self.pause("speak")

    def await_reply(self) -> None:
        """Se le mandó una orden al orquestador: no dormirse mientras el LLM
        piensa y el TTS sintetiza (si contesta, hold/refresh toman la posta)."""
        with self._lock:
            now = time.monotonic()
            if now < self._awake_until:
                self._awake_until = max(self._awake_until, now + REPLY_WAIT_S)

    def window_deadline(self) -> float:
        """Hasta cuándo dura la ventana ahora, sin contar pausas (para restore_window)."""
        with self._lock:
            return self._awake_until

    def restore_window(self, deadline: float) -> None:
        """Deshace una renovación: la frase no llegó al orquestador, así que
        no cuenta como charla. Sólo acorta; main.py no lo llama si en el
        medio hubo un wake nuevo."""
        with self._lock:
            self._awake_until = min(self._awake_until, deadline)

    def announce(self) -> None:
        """Pedir el «Sí, dime» de un wake ya abierto (ver wake_from_audio)."""
        with self._lock:
            self._wake_seq += 1
        self._notify_announce()

    def _notify_announce(self) -> None:
        if self.on_announce is not None:
            self.on_announce()

    def _renew(self) -> None:
        with self._lock:
            self._awake_until = time.monotonic() + WAKE_WINDOW_S

    def _wake_new(self, level: float = 0.0, *, announce: bool = True) -> None:
        """Wake nuevo: ventana nueva y referencia de nivel reiniciada (0 = la
        toma la próxima frase aceptada). `announce`: contarlo en `wake_seq`
        para que el orquestador conteste «Sí, dime»."""
        with self._lock:
            self._awake_until = time.monotonic() + WAKE_WINDOW_S
            self._focus_level = max(0.0, level)
            self._wakes += 1
            if announce:
                self._wake_seq += 1
        if announce:
            self._notify_announce()

    def wake_seq(self) -> int:
        with self._lock:
            return self._wake_seq

    def wake_count(self) -> int:
        with self._lock:
            return self._wakes

    def _follow(self, level: float) -> None:
        """La persona se movió un poco: la referencia la sigue (EMA)."""
        if level <= 0:
            return
        with self._lock:
            if self._focus_level <= 0:
                self._focus_level = level
            else:
                self._focus_level = ((1.0 - ATTENTION_FOLLOW_ALPHA) * self._focus_level
                                     + ATTENTION_FOLLOW_ALPHA * level)

    def wake_from_audio(self, *, announce: bool = True) -> None:
        """El spotter de audio (wake_spotter.py) reconoció la frase de wake.

        Abre (o reinicia) la ventana. La referencia de nivel queda vacía: el
        «oye rai» suele decirse más fuerte que la instrucción que sigue.
        `announce=False`: el «Sí, dime» lo decide main.py un instante después
        (si la persona siguió hablando, no hace falta) con `announce()`.
        """
        self._wake_new(announce=announce)
        ok("WAKE", f"DESPIERTO por audio, ventana {WAKE_WINDOW_S:.0f}s")

    def open_window(self) -> None:
        """Abre la ventana SIN anunciar (no hay «Sí, dime»): el stack recién
        levantó y el robot ya preguntó «¿qué hacemos hoy?» (ORCH_READY)."""
        self._wake_new(announce=False)
        ok("WAKE", f"DESPIERTO: el stack terminó de arrancar, ventana {WAKE_WINDOW_S:.0f}s")

    def sleep(self) -> None:
        with self._lock:
            self._awake_until = 0.0
            self._focus_level = 0.0
            self._pauses.clear()

    def focus_level(self) -> float:
        with self._lock:
            return self._focus_level

    def min_level(self) -> float:
        """Nivel mínimo que hoy le exigimos a una frase para atenderla
        (0 = sin exigencia: dormido, o atención desactivada)."""
        if self._level_ratio <= 0 or not WAKE_WORD_ENABLED or not self.is_awake():
            return 0.0
        return self.focus_level() * self._level_ratio

    def accepts_level(self, level: float) -> bool:
        """¿Vale la pena transcribir una utterance de este nivel?

        Dormido o sin referencia todavía: sí. Despierto: sólo si llega a la
        referencia (frases anteriores de esta conversación) × ratio.
        """
        minimum = self.min_level()
        if level >= minimum:
            return True
        drop("WAKE", "más flojo que quien me llamó", nivel=level, minimo=minimum,
             foco=self.focus_level())
        return False

    # -- filtro ---------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> tuple[list[str], list[int]]:
        """Palabras normalizadas + a qué token del texto original pertenece cada
        una. La normalización parte "R.A.I." en tres palabras, así que sin este
        mapeo no se puede recortar el texto original con el índice del match."""
        words: list[str] = []
        owners: list[int] = []
        for i, raw in enumerate(text.split()):
            for word in normalize(raw).split():
                words.append(word)
                owners.append(i)
        return words, owners

    def _find(self, text: str, words: list[str], owners: list[int]) -> int | None:
        """Índice (en `words`) del nombre usado como VOCATIVO, o None.

        Llamarlo, no nombrarlo: «RAI, sentate», «oye RAI», «hola RAI»,
        «Saludá, RAI», «¿estás bien, RAI?», «Saltá, RAI, saltá» sí; «aparece
        Ray durmiendo», «el otro día en la clase de RAI» no. El nombre vale si
        su IZQUIERDA es borde (principio del texto, fin de oración o pausa) o
        sólo muletillas/llamadas desde el principio de la oración. Los
        parecidos (rey/rei, cómo oye Whisper «rai») piden además pausa o fin a
        la DERECHA: «Rey, plena emergencia» sí, «el rey» no.
        Si hay varios, gana el último: lo que sigue es la orden más nueva
        («Oye, RAI. Sí, dime. Oye, RAI, sentate»).

        Medido sobre las 1377 frases etiquetadas del 20/11–01/12 (2026-12-05):
        dispara en 115 de 293 frases para RAI y, de las 902 ajenas, en 42
        que eran casi todas «¡Oye RAI!» solo (sin orden, por eso «ajenas»).
        """
        tokens = text.split()
        found = None
        for i, word in enumerate(words):
            strong = word in self._words
            if not strong and word not in _WAKE_LOOKALIKES:
                continue
            tok = tokens[owners[i]]
            prev = tokens[owners[i] - 1] if owners[i] > 0 else ""
            # Oración actual: desde el último fin de oración antes del nombre.
            start = i
            while start > 0 and not tokens[owners[start - 1]].rstrip("\"'»”)").endswith(tuple(_SENTENCE_END)):
                start -= 1
            left = (owners[i] == 0 or prev.rstrip("\"'»”)").endswith(tuple(_PAUSE))
                    or tok[:1] in "¡¿"
                    or (i > 0 and words[i - 1] in _CALL_WORDS)
                    or all(w in _WAKE_FILLERS for w in words[start:i]))
            right = (i == len(words) - 1 or owners[i] == len(tokens) - 1
                     or tok.rstrip("\"'»”)").endswith(tuple(_PAUSE)))
            if left and (strong or right):
                found = i
        if found is not None:
            return found
        # Iniciales deletreadas al principio: "r a i" / "r. a. i." -> "rai".
        head = words[:WAKE_SEARCH_WORDS]
        for end in range(2, len(head) + 1):
            if "".join(head[:end]) in self._words:
                return end - 1
        return None

    @staticmethod
    def _before_name(text: str, words: list[str], owners: list[int], index: int) -> str:
        """Lo que se dijo ANTES del nombre en la MISMA oración, sin las
        muletillas de las puntas («Oye, saludá, RAI» -> «saludá»; «Bla bla.
        ¡Oye RAI!» -> ""). "" si no había más que muletillas."""
        tokens = text.split()[:owners[index]]
        for cut in range(len(tokens) - 1, -1, -1):
            if tokens[cut].rstrip("\"'»”)").endswith(tuple(_SENTENCE_END)):
                tokens = tokens[cut + 1:]
                break

        def filler(token: str) -> bool:
            return all(w in _WAKE_FILLERS for w in normalize(token).split())

        while tokens and filler(tokens[-1]):
            tokens.pop()
        while tokens and filler(tokens[0]):
            tokens.pop(0)
        return " ".join(tokens).strip(" ,.;:-—¡!¿?")

    def says_name(self, text: str) -> bool:
        """¿La frase lo LLAMA por su nombre (vocativo)? Sin tocar el estado."""
        if not WAKE_WORD_ENABLED:
            return False
        words, owners = self._tokenize(text)
        return self._find(text, words, owners) is not None

    def strip_wake(self, text: str) -> str:
        """Saca el «oye rai» del principio de una frase que se sabe que
        empezó con él (el spotter lo oyó y la persona siguió hablando).

        Más permisivo que `_find`: acá ya se sabe que el nombre está, así que
        también vale "rey"/"rei" (Whisper oye así "rai"). Si no encuentra el
        nombre, deja el texto como está.
        """
        words, owners = self._tokenize(text)
        names = self._words | _WAKE_LOOKALIKES
        cut = None
        for i, word in enumerate(words[:4]):
            if word in names:
                cut = i
        if cut is None:
            return text.strip()
        return " ".join(text.split()[owners[cut] + 1:]).lstrip(" ,.;:-—").strip()

    def filter(self, text: str, level: float = 0.0) -> str | None:
        """Qué mandarle al orquestador para esta transcripción.

        `level` es el nivel (p90 RMS) de la utterance de donde salió `text`:
        fija el foco de atención al despertar y lo actualiza mientras dura.
        Devuelve el texto a enviar, o None si hay que ignorar la frase.
        Cuando la frase es sólo el nombre, devuelve WAKE_ACK_TEXT (o None si
        está vacío: despierta en silencio).
        """
        text = text.strip()
        if not text:
            return None
        if not WAKE_WORD_ENABLED:
            return text

        words, owners = self._tokenize(text)
        if not words:
            return None

        index = self._find(text, words, owners)
        if index is None:
            if self.is_awake():
                self._renew()  # sigue la conversación: renueva la ventana
                self._follow(level)
                dim("WAKE", f"sigue la charla, ventana +{WAKE_WINDOW_S:.0f}s "
                    + fmt(foco=self.focus_level()))
                return text
            drop("WAKE", "dormido y no dijo mi nombre", texto=f"«{text}»")
            return None

        # Sacar el nombre y lo que venga antes ("che rai, vení" -> "vení"):
        # al LLM le llega la instrucción sola.
        rest = " ".join(text.split()[owners[index] + 1:]).lstrip(" ,.;:-—").strip()
        if not rest:
            # Nombre al final: «Saludá, RAI» / «Parate, RAI». La orden es lo
            # de antes (antes se tiraba y sólo despertaba, 2026-11-06).
            rest = self._before_name(text, words, owners, index)
        # Despierta y se engancha al nivel de esta frase (trae la instrucción).
        # El «Sí, dime» sólo si vino el nombre solo: con instrucción, la
        # respuesta del robot ya es la confirmación (y un `awake` llegando
        # después del texto lo descartaría en el orquestador).
        self._wake_new(level, announce=not rest)
        if not rest:
            ok("WAKE", f"DESPIERTO por «{text}», sin instrucción"
               + (f", mando ack «{WAKE_ACK_TEXT}»" if WAKE_ACK_TEXT else ""))
            return WAKE_ACK_TEXT or None
        ok("WAKE", f"DESPIERTO por «{text}» "
           + fmt(foco=self.focus_level(), minimo=self.min_level()))
        return rest
