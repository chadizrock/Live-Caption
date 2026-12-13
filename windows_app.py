"""
windows_app.py - live captions + translation for ANY audio playing on Windows
(VLC, Media Player, YouTube in any browser, games, Zoom, ...).

Run:  python windows_app.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np

from engine import (SAMPLE_RATE, SOURCE_LANGUAGES, TARGET_LANGUAGES, Caption, CaptionEngine)

APP_DIR = Path(os.environ.get("APPDATA", str(Path.home()))) / "LiveCaptionTranslator"
SETTINGS_FILE = APP_DIR / "settings.json"
DEFAULTS = {"source": "auto", "target": "en", "model": "small",
            "translator": "google", "device": "auto", "speed": "fast", "hide_after": 1.0}

MODELS = {
    "tiny   - fastest, least accurate": "tiny",
    "base   - fast": "base",
    "small  - good balance (recommended)": "small",
    "medium - accurate, needs a strong PC": "medium",
    "large-v3-turbo - best, needs GPU or fast CPU": "large-v3-turbo",
}
TRANSLATORS = {
    "Google Translate (online, best quality)": "google",
    "Argos (offline, downloads language packs once)": "argos",
    "Whisper -> English only (offline, simplest)": "whisper",
    "Transcribe only (no translation)": "none",
}
DEVICES = {"Automatic": "auto", "CPU": "cpu", "NVIDIA GPU (CUDA)": "cuda"}
SPEEDS = {
    "Fastest - captions appear almost instantly": "fast",
    "Balanced": "balanced",
    "Most accurate - slower": "accurate",
}
# how long the text stays after the speaker stops (seconds)
HIDE_CHOICES = {"Right away (0.5 s)": 0.5, "1 second": 1.0, "2 seconds": 2.0,
                "3 seconds": 3.0, "5 seconds": 5.0}


# ----------------------------------------------------------------------------- audio capture
class LoopbackCapture:
    """Records whatever the PC is playing (WASAPI loopback) as 16 kHz mono float32."""

    def __init__(self, on_audio):
        self.on_audio = on_audio
        self._pa = self._p = self.stream = None
        self.rate, self.channels = 48000, 2

    def start(self):
        import pyaudiowpatch as pa
        self._pa = pa
        self._p = pa.PyAudio()
        wasapi = self._p.get_host_api_info_by_type(pa.paWASAPI)
        dev = self._p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if not dev.get("isLoopbackDevice"):
            for lb in self._p.get_loopback_device_info_generator():
                if dev["name"] in lb["name"]:
                    dev = lb
                    break
            else:
                raise RuntimeError("No loopback device found for the default speakers.")
        self.rate = int(dev["defaultSampleRate"])
        self.channels = int(dev["maxInputChannels"])
        self.stream = self._p.open(
            format=pa.paInt16, channels=self.channels, rate=self.rate, input=True,
            input_device_index=dev["index"], frames_per_buffer=int(self.rate * 0.1),
            stream_callback=self._callback)

    def _callback(self, in_data, frame_count, time_info, status):
        x = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
        if self.channels > 1:
            x = x.reshape(-1, self.channels).mean(axis=1)
        if self.rate != SAMPLE_RATE:
            from scipy.signal import resample_poly
            g = math.gcd(self.rate, SAMPLE_RATE)
            x = resample_poly(x, SAMPLE_RATE // g, self.rate // g).astype(np.float32)
        self.on_audio(x)
        return (None, self._pa.paContinue)

    def stop(self):
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            if self._p:
                self._p.terminate()
        except Exception:
            pass


# ----------------------------------------------------------------------------- overlay window
class Overlay:
    BG = "#111111"

    def __init__(self, root: tk.Tk, hide_delay: float = 1.0):
        self.root = root
        self.hide_delay = float(hide_delay)
        self.last_final = True
        self.linger = None        # fixed display time for status messages
        self.paused = False
        self.show_original = tk.BooleanVar(value=True)
        self.paused_var = tk.BooleanVar(value=False)
        self.size = 24
        self.last_update = 0.0
        self.sticky = False      # status messages stay on screen until something replaces them
        self.visible = True
        self.on_quit = root.destroy

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.88)
        root.configure(bg=self.BG)
        width = int(root.winfo_screenwidth() * 0.7)
        x = (root.winfo_screenwidth() - width) // 2
        y = root.winfo_screenheight() - 260
        root.geometry(f"+{x}+{y}")
        self.width = width

        tk.Frame(root, width=width, height=1, bg=self.BG).pack()   # fixes window width
        self.orig = tk.Label(root, text="", fg="#9a9a9a", bg=self.BG, justify="center",
                             wraplength=width - 40)
        self.trans = tk.Label(root, text="", fg="white", bg=self.BG, justify="center",
                              wraplength=width - 40)
        self.note = tk.Label(root, text="", fg="#ffb74d", bg=self.BG, justify="center",
                             wraplength=width - 40, font=("Segoe UI", 11))
        self.note.pack(padx=20, pady=(8, 0))
        self.orig.pack(padx=20, pady=(2, 0))
        self.trans.pack(padx=20, pady=(2, 12))
        self._apply_fonts()

        for w in (root, self.note, self.orig, self.trans):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
            w.bind("<Button-3>", self._menu)
        self.menu = tk.Menu(root, tearoff=0)
        self.menu.add_checkbutton(label="Show original text", variable=self.show_original)
        self.menu.add_checkbutton(label="Pause captions", variable=self.paused_var,
                                  command=self._toggle_pause)
        self.hide_var = tk.DoubleVar(value=self.hide_delay)
        sub = tk.Menu(self.menu, tearoff=0)
        for label, secs in HIDE_CHOICES.items():
            sub.add_radiobutton(label=label, value=secs, variable=self.hide_var,
                                command=lambda: setattr(self, "hide_delay", self.hide_var.get()))
        self.menu.add_cascade(label="Hide text after speech ends", menu=sub)
        self.menu.add_command(label="Larger text", command=lambda: self._resize(+2))
        self.menu.add_command(label="Smaller text", command=lambda: self._resize(-2))
        self.menu.add_separator()
        self.menu.add_command(label="Quit", command=lambda: self.on_quit())

    def _apply_fonts(self):
        self.trans.config(font=("Segoe UI", self.size, "bold"))
        self.orig.config(font=("Segoe UI", max(10, int(self.size * 0.6))))

    def _resize(self, d):
        self.size = max(12, min(60, self.size + d))
        self._apply_fonts()

    def _toggle_pause(self):
        self.paused = self.paused_var.get()
        if self.paused:
            self.set_text("", "Captions paused", True)

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _menu(self, e):
        self.menu.tk_popup(e.x_root, e.y_root)

    @staticmethod
    def _tail(s: str, n: int = 160) -> str:
        return s if len(s) <= n else "..." + s[-n:]

    def set_text(self, original: str, translated: str, final: bool, status: bool = False,
                 sticky: bool = False, note: str = ""):
        self.note.config(text=note)
        self.orig.config(text=self._tail(original) if self.show_original.get() else "")
        self.trans.config(text=self._tail(translated),
                          fg="#9a9a9a" if status else ("white" if final else "#e4e4e4"))
        self.last_update = time.time()
        self.sticky = sticky
        self.last_final = final
        self.linger = 4.0 if (status and not sticky) else None
        if not self.visible:
            self.root.deiconify()
            self.visible = True

    def hide_if_idle(self):
        """Text disappears shortly after the speech ends and is wiped, so old words never linger."""
        if not self.visible or self.sticky:
            return
        if self.linger is not None:
            limit = self.linger
        elif self.last_final:
            limit = self.hide_delay                  # sentence finished: hide after the chosen delay
        else:
            limit = max(self.hide_delay, 4.0)        # safety net if the final update never comes
        if time.time() - self.last_update > limit:
            self.note.config(text="")
            self.orig.config(text="")
            self.trans.config(text="")
            self.root.withdraw()
            self.visible = False


# ----------------------------------------------------------------------------- settings dialog
def load_settings() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(SETTINGS_FILE.read_text()))
    except Exception:
        pass
    return cfg


def save_settings(cfg: dict):
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(cfg, indent=2))
    except Exception:
        pass


def _name_for(mapping: dict, code: str) -> str:
    return next((k for k, v in mapping.items() if v == code), next(iter(mapping)))


def settings_dialog(cfg: dict):
    win = tk.Tk()
    win.title("Live Caption Translator")
    win.resizable(False, False)
    frm = ttk.Frame(win, padding=16)
    frm.grid()
    result = {}
    vars_ = {}

    def row(r, label, key, mapping):
        ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", pady=5)
        var = tk.StringVar(value=_name_for(mapping, cfg.get(key, DEFAULTS[key])))
        ttk.Combobox(frm, textvariable=var, values=list(mapping), state="readonly",
                     width=44).grid(row=r, column=1, padx=(12, 0), pady=5)
        vars_[key] = (var, mapping)

    row(0, "Language being spoken", "source", SOURCE_LANGUAGES)
    row(1, "Show captions in", "target", TARGET_LANGUAGES)
    row(2, "Translator", "translator", TRANSLATORS)
    row(3, "Speech model", "model", MODELS)
    row(4, "Run on", "device", DEVICES)
    row(5, "Caption speed", "speed", SPEEDS)
    row(6, "Hide text after speech ends", "hide_after", HIDE_CHOICES)
    ttk.Label(frm, foreground="#666",
              text="Tip: right-click the caption bar for options. Drag it to move it.",
              ).grid(row=7, column=0, columnspan=2, pady=(10, 4), sticky="w")

    def start():
        chosen = {k: m[v.get()] for k, (v, m) in vars_.items()}
        if chosen["translator"] == "whisper" and chosen["target"] != "en":
            messagebox.showerror("Translator", "'Whisper -> English only' can only show English.\n"
                                 "Choose English, or pick Google / Argos.")
            return
        result.update(chosen)
        win.destroy()

    ttk.Button(frm, text="Start captions", command=start).grid(row=8, column=0, columnspan=2,
                                                               pady=(8, 0), ipadx=20)
    win.mainloop()
    return result or None



# ----------------------------------------------------------------------------- logging / self test
def setup_logging():
    """The installed app has no console, so write messages to %APPDATA%\\LiveCaptionTranslator\\app.log."""
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        stream = open(APP_DIR / "app.log", "w", encoding="utf-8", buffering=1)
    except Exception:
        stream = open(os.devnull, "w")
    frozen = getattr(sys, "frozen", False)
    if frozen or sys.stdout is None:
        sys.stdout = stream
    if frozen or sys.stderr is None:
        sys.stderr = stream


def self_test() -> int:
    """Used by the build pipeline: checks that everything is bundled and the speech model runs."""
    import importlib
    bad = []
    for m in ("tkinter", "numpy", "scipy.signal", "faster_whisper", "ctranslate2", "onnxruntime",
              "av", "tokenizers", "pyaudiowpatch"):
        try:
            importlib.import_module(m)
            print("ok  ", m)
        except Exception as e:
            bad.append(m)
            print("FAIL", m, e)
    try:
        import faster_whisper
        if not list((Path(faster_whisper.__file__).parent / "assets").glob("*.onnx")):
            bad.append("faster_whisper VAD asset")
            print("FAIL faster_whisper VAD asset missing")
        from engine import get_model
        model = get_model("tiny", "cpu")
        segs, _ = model.transcribe(np.zeros(SAMPLE_RATE * 2, np.float32), vad_filter=True)
        list(segs)
        print("ok   tiny model transcribe + VAD")
    except Exception as e:
        bad.append("model run")
        print("FAIL model run:", repr(e))
    try:
        from engine import _tier_google
        out = _tier_google("안녕하세요", "ko", "en")
        print("web translator test:", repr(out))
    except Exception as e:
        print("WARN web translator test failed (network may block it):", repr(e))
    print("SELF TEST", "FAILED: " + ", ".join(bad) if bad else "PASSED")
    return 1 if bad else 0


# ----------------------------------------------------------------------------- main
def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Live caption translator for Windows")
    ap.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-gui", action="store_true", help="skip the settings dialog")
    ap.add_argument("--source"), ap.add_argument("--target"), ap.add_argument("--model")
    ap.add_argument("--translator", choices=list(TRANSLATORS.values()))
    ap.add_argument("--device", choices=list(DEVICES.values()))
    ap.add_argument("--speed", choices=list(SPEEDS.values()))
    ap.add_argument("--hide-after", type=float, dest="hide_after",
                    help="seconds before the text disappears after speech ends")
    ap.add_argument("--threshold", type=float, default=0.006,
                    help="volume level treated as speech (raise it if music triggers captions)")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())

    try:  # sharper text on high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    cfg = load_settings()
    for k in ("source", "target", "model", "translator", "device", "speed", "hide_after"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if not args.no_gui:
        cfg = settings_dialog(cfg)
        if cfg is None:
            return
    save_settings(cfg)

    root = tk.Tk()
    overlay = Overlay(root, cfg.get("hide_after", 1.0))
    ui_q: "queue.Queue" = queue.Queue()

    engine = CaptionEngine(
        on_caption=lambda c: ui_q.put(("cap", c)),
        on_status=lambda s: ui_q.put(("status", s)),
        model_size=cfg["model"], source=cfg["source"], target=cfg["target"],
        translator=cfg["translator"], device=cfg["device"], silence_rms=args.threshold,
        speed=cfg.get("speed", "fast"))
    engine.start()

    capture = LoopbackCapture(lambda x: None if overlay.paused else engine.feed(x))
    try:
        capture.start()
    except Exception as e:
        messagebox.showerror("Audio capture failed", f"{e}\n\nMake sure audio is playing on your "
                             "default speakers/headphones and PyAudioWPatch is installed.")
        return

    def quit_app():
        capture.stop()
        engine.stop()
        root.destroy()

    overlay.on_quit = quit_app
    root.protocol("WM_DELETE_WINDOW", quit_app)

    def poll():
        try:
            while True:
                kind, payload = ui_q.get_nowait()
                if overlay.paused:
                    continue
                if kind == "cap":
                    c: Caption = payload
                    overlay.set_text(c.original, c.translated, c.final, note=c.note)
                else:
                    ready = payload.startswith("Ready")
                    overlay.set_text("", payload, True, status=True, sticky=not ready)
                    if ready:
                        beep()
        except queue.Empty:
            pass
        overlay.hide_if_idle()
        root.after(50, poll)

    root.after(50, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
