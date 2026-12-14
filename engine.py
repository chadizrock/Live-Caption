"""
engine.py - shared core of the live caption translator.

    raw audio (16 kHz mono float32) -> speech recognition (Whisper) -> translation -> Caption objects

Translation is 100% offline and free: either Whisper itself (any language -> English) or
Argos offline language packs (many language pairs). Used by windows_app.py and server.py.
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
import zipfile
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")             # plain downloads: easy to measure
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SAMPLE_RATE = 16000
FRAME = 320  # 20 ms at 16 kHz

SOURCE_LANGUAGES = {
    "Auto-detect": "auto", "Korean": "ko", "Japanese": "ja", "Chinese": "zh",
    "English": "en", "Spanish": "es", "French": "fr", "German": "de",
    "Russian": "ru", "Portuguese": "pt", "Italian": "it", "Indonesian": "id",
    "Thai": "th", "Vietnamese": "vi", "Hindi": "hi", "Arabic": "ar",
    "Turkish": "tr", "Tagalog": "tl",
}
TARGET_LANGUAGES = {k: v for k, v in SOURCE_LANGUAGES.items() if v != "auto"}

# How quickly captions appear / settle. step = seconds between live updates, end_silence = pause
# that ends a sentence, max_utterance = longest caption chunk, reuse_partial = skip the final
# re-decode when the last live update already covers the whole sentence (faster, a bit less exact).
PRESETS = {
    "fast":     dict(step_seconds=0.5, end_silence=0.45, max_utterance=6.0,  reuse_partial=True),
    "balanced": dict(step_seconds=0.8, end_silence=0.6,  max_utterance=8.0,  reuse_partial=True),
    "accurate": dict(step_seconds=1.2, end_silence=0.8,  max_utterance=12.0, reuse_partial=False),
}


@dataclass
class Caption:
    original: str      # text in the spoken language ("" when not available)
    translated: str    # text to display
    final: bool        # False = still being refined, True = sentence finished
    language: str      # detected language code
    note: str = ""     # warning for the user (e.g. translator problem)
    uid: int = 0       # sentence number - the caption bar alternates white/blue per sentence


def to_16k(x: np.ndarray, rate: int) -> np.ndarray:
    """Convert mono float32 audio at `rate` Hz to 16 kHz (numpy only, no scipy needed)."""
    if rate == SAMPLE_RATE or len(x) == 0:
        return x.astype(np.float32, copy=False)
    if rate % SAMPLE_RATE == 0:
        k = rate // SAMPLE_RATE
        n = (len(x) // k) * k
        return x[:n].reshape(-1, k).mean(axis=1).astype(np.float32) if n else x[:0].astype(np.float32)
    k = max(1, int(round(rate / SAMPLE_RATE)))
    if k > 1:
        x = np.convolve(x, np.ones(k, np.float32) / k, mode="same")
    out_len = max(1, int(round(len(x) * SAMPLE_RATE / rate)))
    pos = np.linspace(0, len(x) - 1, out_len)
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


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


def _progress_text(what: str, done: int, total) -> str:
    head = f"Downloading {what} (first time only)"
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
    status(_progress_text(f"speech model '{size}'", _dir_bytes(folder), total))
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            status(_progress_text(f"speech model '{size}'", _dir_bytes(folder), total))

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

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LiveCaptionTranslator"}
ARGOS_INDEX = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"


def _http_json(url: str, timeout: float = 20.0):
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _ver(v) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in str(v or "0").split("."))


def argos_dir() -> str:
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(base, "LiveCaptionTranslator", "argos")


class ArgosTranslator:
    """
    Offline translation with the free Argos language packs, run directly on ctranslate2 +
    sentencepiece (no heavy extras). Packs are downloaded once (about 100 MB per language pair);
    pairs that don't involve English go through English.
    """

    def __init__(self, source: str, target: str, status: Callable[[str], None],
                 data_dir: Optional[str] = None):
        self.source, self.target, self.status = source, target, status
        self.dir = data_dir or argos_dir()
        self._ready: dict = {}
        self._errors: dict = {}
        self._busy: dict = {}
        self._lock = threading.Lock()

    @staticmethod
    def steps(src: str, tgt: str):
        if src == tgt:
            return []
        if src == "en" or tgt == "en":
            return [(src, tgt)]
        return [(src, "en"), ("en", tgt)]

    # -- packs on disk
    def _local(self, a: str, b: str):
        try:
            names = os.listdir(self.dir)
        except OSError:
            return None
        for n in names:
            meta_path = os.path.join(self.dir, n, "metadata.json")
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue
            if meta.get("from_code") == a and meta.get("to_code") == b \
                    and os.path.exists(os.path.join(self.dir, n, "sentencepiece.model")):
                return os.path.join(self.dir, n), meta
        return None

    def _fetch(self, url: str, dest: str, what: str):
        req = urllib.request.Request(url, headers=_UA)
        with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0) or None
            done, last = 0, 0.0
            while True:
                chunk = r.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if time.time() - last > 0.4:
                    last = time.time()
                    self.status(_progress_text(what, done, total))

    def _download(self, a: str, b: str):
        self.status(f"Looking for the offline translator {a}->{b} ...")
        index = _http_json(ARGOS_INDEX)
        cands = [p for p in index if p.get("from_code") == a and p.get("to_code") == b]
        if not cands:
            raise RuntimeError(f"there is no offline Argos language pack for {a}->{b}")
        pkg = max(cands, key=lambda p: _ver(p.get("package_version")))
        os.makedirs(self.dir, exist_ok=True)
        tmp = os.path.join(self.dir, f"{a}_{b}.part")
        last_err = None
        for url in pkg.get("links") or []:
            try:
                self._fetch(url, tmp, f"offline translator {a}->{b}")
                with zipfile.ZipFile(tmp) as zf:
                    for n in zf.namelist():
                        if n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/"):
                            raise RuntimeError("unsafe language pack")
                    zf.extractall(self.dir)
                os.remove(tmp)
                return
            except Exception as e:
                last_err = e
        raise RuntimeError(f"download failed: {last_err}")

    def _load(self, a: str, b: str):
        found = self._local(a, b)
        if not found:
            self._download(a, b)
            found = self._local(a, b)
            if not found:
                raise RuntimeError("language pack has an unexpected layout")
        path, meta = found
        import ctranslate2
        import sentencepiece
        tr = ctranslate2.Translator(os.path.join(path, "model"), device="cpu")
        sp = sentencepiece.SentencePieceProcessor(model_file=os.path.join(path, "sentencepiece.model"))
        self.status(f"Ready - offline translator {a}->{b} installed")
        return tr, sp, (meta.get("target_prefix") or "")

    def get(self, a: str, b: str, wait: bool = False):
        """Return the loaded pack. If it must be downloaded first: wait, or start in background and raise."""
        key = (a, b)
        with self._lock:
            if key in self._ready:
                return self._ready[key]
            fail = self._errors.get(key)
            if fail and not wait and time.time() - fail[1] < 30:
                raise RuntimeError(fail[0])
            local = self._local(a, b) is not None
        if wait or local:
            try:
                m = self._load(a, b)
            except Exception as e:
                with self._lock:
                    self._errors[key] = (f"{type(e).__name__}: {e}", time.time())
                raise
            with self._lock:
                self._ready[key] = m
                self._errors.pop(key, None)
            return m
        with self._lock:
            t = self._busy.get(key)
            if t is None or not t.is_alive():
                t = threading.Thread(target=self._background, args=(a, b), daemon=True,
                                     name=f"argos-{a}-{b}")
                self._busy[key] = t
                t.start()
        raise RuntimeError(f"offline translator {a}->{b} is still downloading")

    def _background(self, a: str, b: str):
        try:
            self.get(a, b, wait=True)
        except Exception as e:
            self.status(f"Offline translator problem: {e}")

    @staticmethod
    def _run(model, text: str) -> str:
        tr, sp, prefix = model
        tokens = sp.encode(text, out_type=str)
        res = tr.translate_batch([tokens], target_prefix=[[prefix]] if prefix else None,
                                 beam_size=2, max_decoding_length=256)
        out = list(res[0].hypotheses[0])
        if prefix and out and out[0] == prefix:
            out = out[1:]
        return sp.decode(out)

    def translate(self, text: str, detected: Optional[str] = None) -> str:
        src = self.source if self.source != "auto" else (detected or "")
        if not src:
            raise RuntimeError("spoken language not detected yet")
        for a, b in self.steps(src, self.target):
            text = self._run(self.get(a, b), text)
        return text


class Translator:
    """backend: argos (offline language packs) | whisper (Whisper translates to English itself)"""

    last_error: Optional[str] = None   # set when the last translate() call failed

    def __init__(self, backend: str, source: str = "auto", target: str = "en",
                 status: Callable[[str], None] = lambda s: None):
        self.backend, self.source, self.target = backend, source, target
        self._cache: dict = {}
        self._argos = ArgosTranslator(source, target, status) if backend == "argos" else None

    def prepare(self) -> Optional[str]:
        """Download/load the offline translator now (possible when the spoken language is known)."""
        if self._argos is None or self.source == "auto":
            return None
        try:
            for a, b in self._argos.steps(self.source, self.target):
                self._argos.get(a, b, wait=True)
            return None
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            print("argos prepare error:", msg)
            return msg

    def translate(self, text: str, detected: Optional[str] = None) -> str:
        """Returns the translation. On failure returns the original text and sets last_error."""
        self.last_error = None
        text = text.strip()
        if not text or self._argos is None:
            return text
        key = (text, detected)
        if key in self._cache:
            return self._cache[key]
        try:
            out = self._argos.translate(text, detected)
            if not out.strip():
                raise RuntimeError("empty translation")
            if self.target == "en" and out.strip() == text and not text.isascii():
                raise RuntimeError("translation came back unchanged")
        except Exception as e:  # never crash the caption loop
            self.last_error = f"{type(e).__name__}: {e}"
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

    silence_rms=None (default) means the speech threshold adapts to the background level, so
    quiet videos and loud videos both work.
    """

    def __init__(self, on_caption: Callable[[Caption], None],
                 on_status: Optional[Callable[[str], None]] = None,
                 model_size: str = "small", source: str = "auto", target: str = "en",
                 translator: str = "whisper", device: str = "auto",
                 silence_rms: Optional[float] = None, speed: str = "balanced",
                 step_seconds: Optional[float] = None, end_silence: Optional[float] = None,
                 max_utterance: Optional[float] = None, reuse_partial: Optional[bool] = None,
                 model=None):
        if translator not in ("whisper", "argos"):
            raise ValueError("translator must be 'whisper' or 'argos'")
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
        self.stats = {"level": 0.0, "thr": 0.0, "speaking": False, "decode_s": 0.0}
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._tq: "queue.Queue" = queue.Queue()
        self._running = False
        self._ready = False
        self._last_partial = ""
        self._uid = 0
        self._slow = 0
        self._slow_hinted = False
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
            print("engine error:", repr(e))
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
        floor = 0.0007                                # background level (adapts while idle)
        shown = False                                 # did this sentence produce a caption?
        while self._running:
            chunk = self._drain()
            if chunk is None or len(chunk) == 0:
                continue
            rms, fsz = _frame_rms(chunk)
            if not speech:                            # learn the background level while idle
                low = float(np.percentile(rms, 20))
                floor = low if low < floor else floor * 0.98 + low * 0.02
            thr = self.silence_rms or float(np.clip(floor * 3.0, 0.0015, 0.02))
            loud = rms >= thr
            self.stats.update(level=float(rms.max()), thr=thr, speaking=bool(speech or loud.any()))
            if loud.any():
                speech = True
                last = int(np.nonzero(loud)[0][-1])
                silence = (len(rms) - 1 - last) * fsz
            else:
                silence += len(chunk)
            buf = np.concatenate([buf, chunk])

            if not speech:                            # idle: keep only a short pre-roll
                buf = buf[-int(0.4 * sr):]
                since = 0
                continue

            since += len(chunk)
            ended = silence >= self.end_silence * sr or len(buf) >= self.max_utt * sr
            if ended or since >= self.step * sr:
                audio = buf
                if ended:                             # trim trailing silence before final decode
                    cut = max(0, min(silence - int(0.2 * sr), len(buf) - sr // 2))
                    audio = buf[: len(buf) - cut]
                speech_end = len(buf) - (silence if silence < len(buf) else 0)
                if ended and self.reuse_partial and dec_text and dec_len >= speech_end - int(0.25 * sr):
                    text, lang = dec_text, dec_lang   # last live update already covers everything
                else:
                    t0 = time.time()
                    text, lang = self._transcribe(audio)
                    self._speed_check(time.time() - t0, len(audio) / sr)
                    dec_len, dec_text, dec_lang = len(buf), text, lang
                since = 0
                if text and (ended or text != self._last_partial):
                    self._emit(text, lang, final=ended, audio=audio)
                    self._last_partial = "" if ended else text
                    shown = True
                if ended:
                    buf, speech, silence = np.zeros(0, np.float32), False, 0
                    dec_len, dec_text, dec_lang = 0, "", ""
                    if shown:
                        self._uid += 1                # next sentence gets the other colour
                    shown = False

    def _speed_check(self, took: float, audio_s: float):
        self.stats["decode_s"] = took
        self._slow = self._slow + 1 if took > max(1.5, audio_s) else max(0, self._slow - 1)
        if self._slow >= 4 and not self._slow_hinted:
            self._slow_hinted = True
            self._status(f"Captions are lagging: this PC is too slow for the '{self.model_size}' model.\n"
                         "Choose a smaller model (base or tiny) in the start window.")

    def _decode(self, audio: np.ndarray, task: str):
        segments, info = self.model.transcribe(
            audio,
            language=None if self.source == "auto" else self.source,
            task=task, beam_size=1, vad_filter=True,
            vad_parameters=dict(threshold=0.35, min_silence_duration_ms=300, speech_pad_ms=250),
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
        self._tq.put((text, lang, final, audio, self._uid))

    def _translate_loop(self):
        tr = Translator(self.translator, self.source, self.target, self._status)
        err = tr.prepare()                         # downloads the offline pack if the language is known
        if err:
            self._status(f"Offline translator not ready ({err[:80]}) - using Whisper English meanwhile")
        self._mark("translator")
        direct = self.translator == "whisper"
        while True:
            job = self._tq.get()
            if job is None:
                break
            text, lang, final, audio, uid = job
            if direct:
                cap = Caption("", text, final, lang, "", uid)
            else:
                out = tr.translate(text, lang)
                note = ""
                if tr.last_error:
                    backup = self._whisper_english(audio) if (self.target == "en" and audio is not None) else ""
                    if backup:
                        out, note = backup, f"Offline translator not ready ({tr.last_error[:70]}) - using Whisper English"
                    else:
                        note = f"Translation unavailable ({tr.last_error[:70]})"
                cap = Caption(text, out, final, lang, note, uid)
            try:
                self.on_caption(cap)
            except Exception as e:
                print("on_caption error:", e)
