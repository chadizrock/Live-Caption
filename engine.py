"""
engine.py - shared core of the live caption translator.

    raw audio (16 kHz mono float32)  ->  speech recognition  ->  translation  ->  Caption objects

Used by windows_app.py (local) and server.py (for the Android app).
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 16000
FRAME = 320  # 20 ms at 16 kHz

# Languages Whisper can listen to (name -> code)
SOURCE_LANGUAGES = {
    "Auto-detect": "auto", "Korean": "ko", "Japanese": "ja", "Chinese": "zh",
    "English": "en", "Spanish": "es", "French": "fr", "German": "de",
    "Russian": "ru", "Portuguese": "pt", "Italian": "it", "Indonesian": "id",
    "Thai": "th", "Vietnamese": "vi", "Hindi": "hi", "Arabic": "ar",
    "Turkish": "tr", "Tagalog": "tl",
}
# Languages captions can be translated into (name -> code)
TARGET_LANGUAGES = {k: v for k, v in SOURCE_LANGUAGES.items() if v != "auto"}
TARGET_LANGUAGES["Cebuano"] = "ceb"  # Google backend only

_GOOGLE_CODES = {"zh": "zh-CN"}


def _g(code: str) -> str:
    return _GOOGLE_CODES.get(code, code)


@dataclass
class Caption:
    original: str      # text in the spoken language ("" when not available)
    translated: str    # text to display (translated, or the transcript if no translation)
    final: bool        # False = still being refined, True = sentence finished
    language: str      # detected language code


# --------------------------------------------------------------------------- model

_MODELS: dict = {}
_MODELS_LOCK = threading.Lock()


def _pick_device(device: str):
    if device == "cuda":
        return "cuda", "float16"
    if device == "cpu":
        return "cpu", "int8"
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def get_model(size: str, device: str = "auto"):
    """Load (and cache) a faster-whisper model."""
    dev, ctype = _pick_device(device)
    key = (size, dev)
    with _MODELS_LOCK:
        if key not in _MODELS:
            from faster_whisper import WhisperModel
            _MODELS[key] = WhisperModel(size, device=dev, compute_type=ctype)
        return _MODELS[key]


# --------------------------------------------------------------------------- translation

def _ensure_argos_pair(src: str, tgt: str, status: Callable[[str], None]):
    """Download offline Argos language packs if they are missing (needs internet once)."""
    import argostranslate.package as pkg
    import argostranslate.translate as tr

    def have(a, b):
        langs = {l.code: l for l in tr.get_installed_languages()}
        la, lb = langs.get(a), langs.get(b)
        return bool(la and lb and la.get_translation(lb))

    if have(src, tgt):
        return
    status(f"Downloading offline language pack {src}->{tgt} ...")
    pkg.update_package_index()
    available = pkg.get_available_packages()

    def install(a, b):
        for p in available:
            if p.from_code == a and p.to_code == b:
                pkg.install_from_path(p.download())
                return True
        return False

    if install(src, tgt):
        return
    # no direct pack: pivot through English
    if src != "en" and not have(src, "en"):
        install(src, "en")
    if tgt != "en" and not have("en", tgt):
        install("en", tgt)


class Translator:
    """backend: google | argos | whisper | none"""

    def __init__(self, backend: str, source: str = "auto", target: str = "en",
                 status: Callable[[str], None] = lambda s: None):
        self.backend, self.source, self.target = backend, source, target
        self._impl = None
        self._cache: dict = {}
        if backend == "google":
            from deep_translator import GoogleTranslator
            self._impl = GoogleTranslator(source="auto" if source == "auto" else _g(source),
                                          target=_g(target))
        elif backend == "argos":
            if source != "auto":
                _ensure_argos_pair(source, target, status)

    def translate(self, text: str, detected: Optional[str] = None) -> str:
        text = text.strip()
        if not text or self.backend in ("none", "whisper"):
            return text
        key = (text, detected)
        if key in self._cache:
            return self._cache[key]
        try:
            if self.backend == "google":
                out = self._impl.translate(text) or text
            else:  # argos
                import argostranslate.translate as tr
                src = self.source if self.source != "auto" else (detected or "en")
                out = tr.translate(text, src, self.target)
        except Exception as e:  # network problems etc. - never crash the caption loop
            print("translation error:", e)
            out = text
        if len(self._cache) > 500:
            self._cache.clear()
        self._cache[key] = out
        return out


# --------------------------------------------------------------------------- engine

def _frame_rms(x: np.ndarray):
    n = len(x) // FRAME
    if n == 0:
        return np.array([float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0]), max(len(x), 1)
    fr = x[: n * FRAME].reshape(n, FRAME)
    return np.sqrt((fr ** 2).mean(axis=1)), FRAME


class CaptionEngine:
    """
    Feed audio with feed(); receive Caption objects via on_caption(caption).
    on_caption is called from a background thread.
    """

    def __init__(self, on_caption: Callable[[Caption], None],
                 on_status: Optional[Callable[[str], None]] = None,
                 model_size: str = "small", source: str = "auto", target: str = "en",
                 translator: str = "google", device: str = "auto",
                 silence_rms: float = 0.006, step_seconds: float = 1.2,
                 end_silence: float = 0.7, max_utterance: float = 15.0, model=None):
        if translator == "whisper" and target != "en":
            raise ValueError("The 'whisper' translator can only translate into English.")
        self.on_caption = on_caption
        self.on_status = on_status or (lambda s: None)
        self.model_size, self.source, self.target = model_size, source, target
        self.translator, self.device = translator, device
        self.silence_rms, self.step = silence_rms, step_seconds
        self.end_silence, self.max_utt = end_silence, max_utterance
        self.model = model
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._tq: "queue.Queue" = queue.Queue()
        self._running = False
        self._ready = False
        self._last_partial = ""

    # -- public API
    def start(self):
        self._running = True
        threading.Thread(target=self._run, daemon=True, name="asr").start()
        threading.Thread(target=self._translate_loop, daemon=True, name="translate").start()

    def stop(self):
        self._running = False
        self._tq.put(None)

    def feed(self, audio: np.ndarray):
        if self._ready:
            self._q.put(np.asarray(audio, dtype=np.float32))

    # -- internals
    def _status(self, msg: str):
        try:
            self.on_status(msg)
        except Exception:
            pass

    def _run(self):
        try:
            if self.model is None:
                self._status(f"Loading model '{self.model_size}' (first run downloads it) ...")
                self.model = get_model(self.model_size, self.device)
                try:  # warm-up; falls back to CPU if the GPU libraries are missing
                    list(self.model.transcribe(np.zeros(SAMPLE_RATE, np.float32))[0])
                except Exception as e:
                    if self.device == "cpu":
                        raise
                    self._status(f"GPU not usable ({e}); using CPU")
                    self.model = get_model(self.model_size, "cpu")
            self._ready = True
            self._status("Listening ...")
            self._loop()
        except Exception as e:
            self._status(f"Engine error: {e}")

    def _drain(self):
        try:
            parts = [self._q.get(timeout=0.1)]
        except queue.Empty:
            return None
        while True:
            try:
                parts.append(self._q.get_nowait())
            except queue.Empty:
                break
        return np.concatenate(parts)

    def _loop(self):
        sr = SAMPLE_RATE
        buf = np.zeros(0, np.float32)
        speech, silence, since = False, 0, 0
        while self._running:
            chunk = self._drain()
            if chunk is None or len(chunk) == 0:
                continue
            rms, fsz = _frame_rms(chunk)
            loud = rms >= self.silence_rms
            if loud.any():
                speech = True
                last = int(np.nonzero(loud)[0][-1])
                silence = (len(rms) - 1 - last) * fsz
            else:
                silence += len(chunk)
            buf = np.concatenate([buf, chunk])

            if not speech:                        # idle: keep only a short pre-roll
                buf = buf[-int(0.4 * sr):]
                since = 0
                continue

            since += len(chunk)
            ended = silence >= self.end_silence * sr or len(buf) >= self.max_utt * sr
            if ended or since >= self.step * sr:
                audio = buf
                if ended:                         # trim trailing silence before final decode
                    cut = max(0, min(silence - int(0.2 * sr), len(buf) - sr // 2))
                    audio = buf[: len(buf) - cut]
                text, lang = self._transcribe(audio)
                since = 0
                if text and (ended or text != self._last_partial):
                    self._emit(text, lang, final=ended)
                    self._last_partial = "" if ended else text
                if ended:
                    buf, speech, silence = np.zeros(0, np.float32), False, 0

    def _transcribe(self, audio: np.ndarray):
        task = "translate" if self.translator == "whisper" else "transcribe"
        segments, info = self.model.transcribe(
            audio,
            language=None if self.source == "auto" else self.source,
            task=task, beam_size=1, vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False, temperature=0.0,
            without_timestamps=True,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        if len(text) < 2:
            return "", info.language
        return text, info.language

    def _emit(self, text: str, lang: str, final: bool):
        if not final and self._tq.qsize() > 0:    # translator busy: skip stale partials
            return
        self._tq.put((text, lang, final))

    def _translate_loop(self):
        try:
            tr = Translator(self.translator, self.source, self.target, self._status)
        except Exception as e:
            self._status(f"Translator error ({e}); showing transcript only")
            tr = Translator("none")
        direct = self.translator in ("whisper", "none") or tr.backend == "none"
        while True:
            job = self._tq.get()
            if job is None:
                break
            text, lang, final = job
            if direct:
                cap = Caption("", text, final, lang)
            else:
                cap = Caption(text, tr.translate(text, lang), final, lang)
            try:
                self.on_caption(cap)
            except Exception as e:
                print("on_caption error:", e)
