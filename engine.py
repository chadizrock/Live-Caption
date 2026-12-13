"""
engine.py - shared core of the live caption translator.

    raw audio (16 kHz mono float32)  ->  speech recognition  ->  translation  ->  Caption objects

Used by windows_app.py (local) and server.py (for the Android app).
"""
from __future__ import annotations

import fnmatch
import json
import os
import queue
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")             # plain downloads: easy to measure
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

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

# How quickly captions appear / settle. step = seconds between live updates, end_silence = pause
# that ends a sentence, max_utterance = longest caption chunk, reuse_partial = skip the final
# re-decode when the last live update already covers the whole sentence (faster, a bit less exact).
PRESETS = {
    "fast":     dict(step_seconds=0.5, end_silence=0.45, max_utterance=6.0,  reuse_partial=True),
    "balanced": dict(step_seconds=0.8, end_silence=0.6,  max_utterance=8.0,  reuse_partial=True),
    "accurate": dict(step_seconds=1.2, end_silence=0.8,  max_utterance=12.0, reuse_partial=False),
}


def _g(code: str) -> str:
    return _GOOGLE_CODES.get(code, code)


@dataclass
class Caption:
    original: str      # text in the spoken language ("" when not available)
    translated: str    # text to display (translated, or the transcript if no translation)
    final: bool        # False = still being refined, True = sentence finished
    language: str      # detected language code
    note: str = ""    # warning shown to the user (e.g. translator problem)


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


_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def _hub_cache() -> str:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return HF_HUB_CACHE
    except Exception:
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def _dir_bytes(path: str) -> int:
    """Bytes stored under path (symlinks skipped so nothing is counted twice)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            try:
                if not os.path.islink(fp):
                    total += os.lstat(fp).st_size
            except OSError:
                pass
    return total


def _expected_bytes(repo: str):
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, files_metadata=True)
        total = sum((x.size or 0) for x in info.siblings
                    if any(fnmatch.fnmatch(x.rfilename, p) for p in _PATTERNS))
        return total or None
    except Exception:
        return None


def _progress_text(size: str, done: int, total) -> str:
    head = f"Downloading speech model '{size}' (first time only)"
    if total:
        frac = min(done / total, 0.99)
        n = int(frac * 20)
        return (f"{head}\n[{chr(9608) * n}{chr(9617) * (20 - n)}] {int(frac * 100)}%"
                f"  -  {done / 1e6:.0f} / {total / 1e6:.0f} MB")
    return f"{head}\n{done / 1e6:.0f} MB downloaded so far"


def ensure_model(size: str, status: Callable[[str], None]) -> str:
    """Make sure the model is on disk, reporting download progress; returns a local folder."""
    repo = _REPOS.get(size)
    if repo is None:
        return size                                   # custom name/path: let faster-whisper handle it
    from huggingface_hub import snapshot_download
    try:                                              # already downloaded?
        path = snapshot_download(repo, allow_patterns=_PATTERNS, local_files_only=True)
        if os.path.exists(os.path.join(path, "model.bin")):
            return path
    except Exception:
        pass

    folder = os.path.join(_hub_cache(), "models--" + repo.replace("/", "--"))
    total = _expected_bytes(repo)
    status(_progress_text(size, _dir_bytes(folder), total))
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            status(_progress_text(size, _dir_bytes(folder), total))

    threading.Thread(target=watch, daemon=True, name="download-progress").start()
    try:
        return snapshot_download(repo, allow_patterns=_PATTERNS)
    finally:
        stop.set()


def get_model(size: str, device: str = "auto", status: Optional[Callable[[str], None]] = None):
    """Load (and cache) a faster-whisper model; reports download progress through status()."""
    dev, ctype = _pick_device(device)
    key = (size, dev)
    with _MODELS_LOCK:
        if key not in _MODELS:
            from faster_whisper import WhisperModel
            path = size
            if status:
                path = ensure_model(size, status)
                status("Loading speech model into memory ...")
            _MODELS[key] = WhisperModel(path, device=dev, compute_type=ctype)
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


_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}


def _http_json(url: str, timeout: float = 6.0):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _tier_google(text: str, src: str, tgt: str, detected=None) -> str:
    """Google's free web endpoint (no key, no extra packages)."""
    q = urllib.parse.urlencode({"client": "gtx", "sl": "auto" if src == "auto" else _g(src),
                                "tl": _g(tgt), "dt": "t", "q": text})
    data = _http_json("https://translate.googleapis.com/translate_a/single?" + q)
    out = "".join(part[0] for part in data[0] if part and part[0])
    if not out:
        raise RuntimeError("empty answer")
    return out


def _tier_mymemory(text: str, src: str, tgt: str, detected=None) -> str:
    """MyMemory free service (no key; limited to a few thousand characters per day)."""
    code = src if src != "auto" else (detected or "")
    pair = f"{_g(code) if code else 'Autodetect'}|{_g(tgt)}"
    data = _http_json("https://api.mymemory.translated.net/get?"
                      + urllib.parse.urlencode({"q": text, "langpair": pair}))
    out = (data.get("responseData") or {}).get("translatedText") or ""
    if not out or "MYMEMORY WARNING" in out.upper():
        raise RuntimeError("no answer or daily limit reached")
    return out


def _tier_deep(text: str, src: str, tgt: str, detected=None) -> str:
    from deep_translator import GoogleTranslator
    return GoogleTranslator(source="auto" if src == "auto" else _g(src), target=_g(tgt)).translate(text)


class Translator:
    """backend: google (3 free online services tried in turn) | argos (offline) | whisper | none"""

    last_error: Optional[str] = None   # set when the last translate() call failed

    def __init__(self, backend: str, source: str = "auto", target: str = "en",
                 status: Callable[[str], None] = lambda s: None):
        self.backend, self.source, self.target = backend, source, target
        self._cache: dict = {}
        self._tiers = [("google", _tier_google), ("mymemory", _tier_mymemory), ("deep", _tier_deep)]
        self._down_until = 0.0
        if backend == "argos" and source != "auto":
            _ensure_argos_pair(source, target, status)

    def _online(self, text: str, detected) -> str:
        errors = []
        for i, (name, fn) in enumerate(list(self._tiers)):
            try:
                out = fn(text, self.source, self.target, detected)
                if not out:
                    raise RuntimeError("empty answer")
                if self.target == "en" and out.strip() == text and not text.isascii():
                    raise RuntimeError("returned the text unchanged")
                if i:                                   # remember the service that works
                    self._tiers.insert(0, self._tiers.pop(i))
                return out
            except Exception as e:
                errors.append(f"{name}: {type(e).__name__}: {e}")
        raise RuntimeError("; ".join(errors))

    def translate(self, text: str, detected: Optional[str] = None) -> str:
        """Returns the translation. On failure returns the original text and sets last_error."""
        self.last_error = None
        text = text.strip()
        if not text or self.backend in ("none", "whisper"):
            return text
        key = (text, detected)
        if key in self._cache:
            return self._cache[key]
        if time.time() < self._down_until:              # offline: don't stall every caption
            self.last_error = self._last_fail
            return text
        try:
            if self.backend == "google":
                out = self._online(text, detected)
            else:  # argos
                import argostranslate.translate as tr
                src = self.source if self.source != "auto" else (detected or "en")
                out = tr.translate(text, src, self.target)
        except Exception as e:  # never crash the caption loop
            self._last_fail = f"{type(e).__name__}: {e}"
            self.last_error = self._last_fail
            self._down_until = time.time() + 8
            print("translation error:", self.last_error)
            return text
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
                 silence_rms: float = 0.006, speed: str = "balanced",
                 step_seconds: Optional[float] = None, end_silence: Optional[float] = None,
                 max_utterance: Optional[float] = None, reuse_partial: Optional[bool] = None,
                 model=None):
        if translator == "whisper" and target != "en":
            raise ValueError("The 'whisper' translator can only translate into English.")
        self.on_caption = on_caption
        self.on_status = on_status or (lambda s: None)
        self.model_size, self.source, self.target = model_size, source, target
        self.translator, self.device = translator, device
        preset = dict(PRESETS.get(speed, PRESETS["balanced"]))
        for k, v in (("step_seconds", step_seconds), ("end_silence", end_silence),
                     ("max_utterance", max_utterance), ("reuse_partial", reuse_partial)):
            if v is not None:
                preset[k] = v
        self.silence_rms = silence_rms
        self.step, self.end_silence = preset["step_seconds"], preset["end_silence"]
        self.max_utt, self.reuse_partial = preset["max_utterance"], preset["reuse_partial"]
        self.model = model
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._tq: "queue.Queue" = queue.Queue()
        self._running = False
        self._ready = False
        self._last_partial = ""
        self._flags: set = set()
        self._announced = False
        self._flag_lock = threading.Lock()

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
    def _mark(self, which: str):
        """Announce 'Ready' once both the speech model and the translator are prepared."""
        with self._flag_lock:
            self._flags.add(which)
            if self._flags >= {"asr", "translator"} and not self._announced:
                self._announced = True
                self._status("Ready - play a video or audio with speech")

    def _status(self, msg: str):
        try:
            self.on_status(msg)
        except Exception:
            pass

    def _run(self):
        try:
            if self.model is None:
                self._status(f"Preparing speech model '{self.model_size}' ...")
                self.model = get_model(self.model_size, self.device, self._status)
                self._status("Starting speech engine ...")
                try:  # warm-up; falls back to CPU if the GPU libraries are missing
                    list(self.model.transcribe(np.zeros(SAMPLE_RATE, np.float32))[0])
                except Exception as e:
                    if self.device == "cpu":
                        raise
                    self._status(f"GPU not usable ({e}); using CPU")
                    self.model = get_model(self.model_size, "cpu", self._status)
            self._ready = True
            self._mark("asr")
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
        dec_len, dec_text, dec_lang = 0, "", ""      # the last live decode of this sentence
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
                speech_end = len(buf) - (silence if silence < len(buf) else 0)
                if ended and self.reuse_partial and dec_text and dec_len >= speech_end - int(0.25 * sr):
                    text, lang = dec_text, dec_lang   # last live update already covers everything
                else:
                    text, lang = self._transcribe(audio)
                    dec_len, dec_text, dec_lang = len(buf), text, lang
                since = 0
                if text and (ended or text != self._last_partial):
                    self._emit(text, lang, final=ended, audio=audio)
                    self._last_partial = "" if ended else text
                if ended:
                    buf, speech, silence = np.zeros(0, np.float32), False, 0
                    dec_len, dec_text, dec_lang = 0, "", ""

    def _decode(self, audio: np.ndarray, task: str):
        segments, info = self.model.transcribe(
            audio,
            language=None if self.source == "auto" else self.source,
            task=task, beam_size=1, vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False, temperature=0.0,
            without_timestamps=True,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return (text if len(text) >= 2 else ""), info.language

    def _transcribe(self, audio: np.ndarray):
        return self._decode(audio, "translate" if self.translator == "whisper" else "transcribe")

    def _whisper_english(self, audio) -> str:
        """Backup translation: let Whisper itself translate the audio into English."""
        try:
            return self._decode(audio, "translate")[0]
        except Exception as e:
            print("whisper fallback error:", e)
            return ""

    def _emit(self, text: str, lang: str, final: bool, audio=None):
        if not final and self._tq.qsize() > 0:    # translator busy: skip stale partials
            return
        self._tq.put((text, lang, final, audio))

    def _translate_loop(self):
        init_error = None
        try:
            tr = Translator(self.translator, self.source, self.target, self._status)
        except Exception as e:
            init_error = f"{type(e).__name__}: {e}"
            print("translator init error:", init_error)
            tr = Translator("none")
        self._mark("translator")
        direct = self.translator in ("whisper", "none")
        while True:
            job = self._tq.get()
            if job is None:
                break
            text, lang, final, audio = job
            if direct:
                cap = Caption("", text, final, lang)
            else:
                out = text if init_error else tr.translate(text, lang)
                err = init_error or tr.last_error
                note = ""
                if err:
                    backup = self._whisper_english(audio) if (self.target == "en" and audio is not None) else ""
                    if backup:
                        out, note = backup, f"Translator not working ({err[:90]}) - using Whisper's built-in English"
                    else:
                        note = f"Translation failed ({err[:70]}) - showing original text"
                cap = Caption(text, out, final, lang, note)
            try:
                self.on_caption(cap)
            except Exception as e:
                print("on_caption error:", e)
