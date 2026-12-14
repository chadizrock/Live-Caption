"""
windows_app.py - live captions + translation for ANY audio playing on Windows
(VLC, Media Player, YouTube in any browser, games, Zoom, ...).

Run:  python windows_app.py
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np

from engine import (SAMPLE_RATE, SOURCE_LANGUAGES, TARGET_LANGUAGES, Caption, CaptionEngine,
                    to_16k)

APP_DIR = Path(os.environ.get("APPDATA", str(Path.home()))) / "LiveCaptionTranslator"
SETTINGS_FILE = APP_DIR / "settings.json"
DEFAULTS = {"source": "auto", "target": "en", "model": "small", "translator": "whisper",
            "device": "auto", "speed": "fast", "hide_after": 1.0, "audio_device": ""}

MODELS = {
    "tiny   - fastest, least accurate": "tiny",
    "base   - fast": "base",
    "small  - good balance (recommended)": "small",
    "medium - accurate, needs a strong PC": "medium",
    "large-v3-turbo - best, needs GPU or fast CPU": "large-v3-turbo",
}
TRANSLATORS = {
    "Whisper -> English (offline, fastest)": "whisper",
    "Argos (offline, many languages, small download)": "argos",
}
DEVICES = {"Automatic": "auto", "CPU": "cpu", "NVIDIA GPU (CUDA)": "cuda"}
SPEEDS = {
    "Fastest - captions appear almost instantly": "fast",
    "Balanced": "balanced",
    "Most accurate - slower": "accurate",
}
HIDE_CHOICES = {"Right away (0.5 s)": 0.5, "1 second": 1.0, "2 seconds": 2.0,
                "3 seconds": 3.0, "5 seconds": 5.0}
AUTO_DEVICE = "Automatic (the speakers Windows is using)"

WHITE = "#FFFFFF"
BLUE = "#4DA3FF"          # bright blue that stays readable on the dark caption bar


def sentence_color(uid: int) -> str:
    """Every new sentence flips between white and blue, so separate speech is easy to tell apart."""
    return WHITE if uid % 2 == 0 else BLUE


# ----------------------------------------------------------------------------- audio capture
class LoopbackCapture:
    """Records whatever the PC is playing (WASAPI loopback) as 16 kHz mono float32."""

    def __init__(self, on_audio):
        self.on_audio = on_audio
        self._pa = self._p = self.stream = None
        self.rate, self.channels = 48000, 2
        self.device_name = "?"
        self.chunks = 0          # how many audio blocks arrived (0 = nothing is being captured)
        self.level = 0.0         # volume of the last block
        self.last_chunk = 0.0
        self.error = None

    @staticmethod
    def list_devices():
        import pyaudiowpatch as pa
        p = pa.PyAudio()
        try:
            return [d["name"] for d in p.get_loopback_device_info_generator()]
        finally:
            p.terminate()

    def _pick(self, wanted: str):
        pa, p = self._pa, self._p
        if wanted:
            for lb in p.get_loopback_device_info_generator():
                if lb["name"] == wanted:
                    return lb
        try:
            return p.get_default_wasapi_loopback()
        except Exception:
            pass
        wasapi = p.get_host_api_info_by_type(pa.paWASAPI)
        dev = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if dev.get("isLoopbackDevice"):
            return dev
        for lb in p.get_loopback_device_info_generator():
            if dev["name"] in lb["name"]:
                return lb
        raise RuntimeError("No loopback device found for the speakers Windows is using.")

    def start(self, device_name: str = ""):
        import pyaudiowpatch as pa
        self._pa = pa
        self._p = pa.PyAudio()
        dev = self._pick(device_name)
        self.device_name = dev["name"].replace(" [Loopback]", "")
        self.rate = int(dev["defaultSampleRate"])
        self.channels = int(dev["maxInputChannels"])
        self.stream = self._p.open(
            format=pa.paInt16, channels=self.channels, rate=self.rate, input=True,
            input_device_index=dev["index"], frames_per_buffer=int(self.rate * 0.1),
            stream_callback=self._callback)
        print(f"capturing '{dev['name']}' at {self.rate} Hz, {self.channels} ch")

    def _callback(self, in_data, frame_count, time_info, status):
        try:
            x = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
            if self.channels > 1:
                x = x[: len(x) // self.channels * self.channels].reshape(-1, self.channels).mean(axis=1)
            x = to_16k(x, self.rate)
            self.chunks += 1
            self.last_chunk = time.time()
            self.level = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
            self.on_audio(x)
        except Exception as e:                       # never let the audio thread die silently
            self.error = repr(e)
            print("audio callback error:", self.error)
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
    BG = "#0b0b10"

    def __init__(self, root: tk.Tk, hide_delay: float = 1.0):
        self.root = root
        self.hide_delay = float(hide_delay)
        self.last_final = True
        self.linger = None        # fixed display time for short status messages
        self.paused = False
        self.show_original = tk.BooleanVar(value=True)
        self.paused_var = tk.BooleanVar(value=False)
        self.debug = tk.BooleanVar(value=False)
        self.size = 24
        self.last_update = 0.0
        self.sticky = False       # progress/loading messages stay until something replaces them
        self.visible = True
        self.on_quit = root.destroy

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.9)
        root.configure(bg=self.BG)
        width = int(root.winfo_screenwidth() * 0.7)
        x = (root.winfo_screenwidth() - width) // 2
        y = root.winfo_screenheight() - 260
        root.geometry(f"+{x}+{y}")
        self.width = width

        tk.Frame(root, width=width, height=1, bg=self.BG).pack()   # fixes window width
        self.note = tk.Label(root, text="", fg=WHITE, bg=self.BG, justify="center",
                             wraplength=width - 40, font=("Segoe UI", 11, "italic"))
        self.orig = tk.Label(root, text="", fg=WHITE, bg=self.BG, justify="center",
                             wraplength=width - 40)
        self.trans = tk.Label(root, text="", fg=WHITE, bg=self.BG, justify="center",
                              wraplength=width - 40)
        self.dbg = tk.Label(root, text="", fg=WHITE, bg=self.BG, justify="center",
                            font=("Consolas", 10))
        self.note.pack(padx=20, pady=(8, 0))
        self.orig.pack(padx=20, pady=(2, 0))
        self.trans.pack(padx=20, pady=(2, 12))
        self._apply_fonts()

        for w in (root, self.note, self.orig, self.trans, self.dbg):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
            w.bind("<Button-3>", self._menu)
        self.menu = tk.Menu(root, tearoff=0)
        self.menu.add_checkbutton(label="Show original text", variable=self.show_original)
        self.menu.add_checkbutton(label="Pause captions", variable=self.paused_var,
                                  command=self._toggle_pause)
        self.menu.add_checkbutton(label="Show audio level (troubleshooting)", variable=self.debug,
                                  command=self._toggle_debug)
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

    # -- look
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

    def _toggle_debug(self):
        if self.debug.get():
            self.dbg.pack(padx=20, pady=(0, 8))
            self._show()
        else:
            self.dbg.pack_forget()
            self.dbg.config(text="")

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _menu(self, e):
        self.menu.tk_popup(e.x_root, e.y_root)

    @staticmethod
    def _tail(s: str, n: int = 160) -> str:
        return s if len(s) <= n else "..." + s[-n:]

    def _show(self):
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.root.lift()
        self.visible = True

    # -- content
    def set_text(self, original: str, translated: str, final: bool, status: bool = False,
                 sticky: bool = False, note: str = "", uid: int = 0):
        color = WHITE if status else sentence_color(uid)
        self.note.config(text=note)
        self.orig.config(text=self._tail(original) if self.show_original.get() else "", fg=color)
        self.trans.config(text=self._tail(translated), fg=color)
        self.last_update = time.time()
        self.sticky = sticky
        self.last_final = final
        self.linger = 4.0 if (status and not sticky) else None
        if not self.visible:
            self._show()

    def update_debug(self, capture, stats: dict):
        """Live audio meter - only drawn when 'Show audio level' is ticked."""
        if not self.debug.get():
            return
        lvl = capture.level
        n = min(20, int(lvl / 0.1 * 20))
        bar = "#" * n + "-" * (20 - n)
        age = time.time() - capture.last_chunk if capture.chunks else -1
        heard = "no audio yet" if capture.chunks == 0 else f"audio {age:.1f}s ago"
        self.dbg.config(text=f"[{bar}] level {lvl:.3f}  threshold {stats.get('thr', 0):.3f}  "
                             f"{'SPEECH' if stats.get('speaking') else 'quiet'}  |  {heard}  |  "
                             f"{capture.device_name}")
        if not self.visible:
            self._show()

    def hide_if_idle(self):
        """Text disappears shortly after the speech ends and is wiped, so old words never linger."""
        if not self.visible or self.sticky or self.debug.get():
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
    if cfg.get("translator") not in ("whisper", "argos"):     # older versions offered online translators
        cfg["translator"] = "whisper"
    return cfg


def save_settings(cfg: dict):
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(cfg, indent=2))
    except Exception:
        pass


def _name_for(mapping: dict, code) -> str:
    return next((k for k, v in mapping.items() if v == code), next(iter(mapping)))


def settings_dialog(cfg: dict):
    win = tk.Tk()
    win.title("Live Caption Translator")
    win.resizable(False, False)
    frm = ttk.Frame(win, padding=16)
    frm.grid()
    result = {}
    vars_ = {}

    try:
        devices = {AUTO_DEVICE: "", **{n: n for n in LoopbackCapture.list_devices()}}
    except Exception:
        devices = {AUTO_DEVICE: ""}

    def row(r, label, key, mapping):
        ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", pady=5)
        var = tk.StringVar(value=_name_for(mapping, cfg.get(key, DEFAULTS[key])))
        ttk.Combobox(frm, textvariable=var, values=list(mapping), state="readonly",
                     width=48).grid(row=r, column=1, padx=(12, 0), pady=5)
        vars_[key] = (var, mapping)

    row(0, "Language being spoken", "source", SOURCE_LANGUAGES)
    row(1, "Show captions in", "target", TARGET_LANGUAGES)
    row(2, "Translator", "translator", TRANSLATORS)
    row(3, "Speech model", "model", MODELS)
    row(4, "Caption speed", "speed", SPEEDS)
    row(5, "Hide text after speech ends", "hide_after", HIDE_CHOICES)
    row(6, "Capture audio from", "audio_device", devices)
    row(7, "Run on", "device", DEVICES)
    ttk.Label(frm, foreground="#666", wraplength=520,
              text="Tip: 'Capture audio from' must be the speakers or headphones that are playing "
                   "the video. Right-click the caption bar for options; tick 'Show audio level' if "
                   "nothing appears.").grid(row=8, column=0, columnspan=2, pady=(10, 4), sticky="w")

    def start():
        chosen = {k: m[v.get()] for k, (v, m) in vars_.items()}
        if chosen["translator"] == "whisper" and chosen["target"] != "en":
            messagebox.showerror("Translator", "'Whisper -> English' can only show English.\n"
                                 "Choose English, or pick Argos to read another language.")
            return
        result.update(chosen)
        win.destroy()

    ttk.Button(frm, text="Start captions", command=start).grid(row=9, column=0, columnspan=2,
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
    for m in ("tkinter", "numpy", "faster_whisper", "ctranslate2", "onnxruntime", "av",
              "tokenizers", "sentencepiece", "pyaudiowpatch"):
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
    try:                                   # offline translator: warning only (needs internet once)
        import tempfile
        from engine import ArgosTranslator
        tr = ArgosTranslator("ko", "en", lambda s: None, tempfile.mkdtemp())
        t0 = time.time()
        tr.get("ko", "en", wait=True)
        print("argos ko->en:", repr(tr.translate("안녕하세요", "ko")), f"({time.time() - t0:.0f}s)")
    except Exception as e:
        print("WARN argos test failed:", repr(e))
    print("SELF TEST", "FAILED: " + ", ".join(bad) if bad else "PASSED")
    return 1 if bad else 0


def beep():
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONASTERISK)
    except Exception:
        pass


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
    ap.add_argument("--audio-device", dest="audio_device", help="name of the speakers to capture")
    ap.add_argument("--hide-after", type=float, dest="hide_after",
                    help="seconds before the text disappears after speech ends")
    ap.add_argument("--threshold", type=float, default=None,
                    help="fixed speech volume level (default: adapts automatically)")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())

    try:  # sharper text on high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    cfg = load_settings()
    for k in ("source", "target", "model", "translator", "device", "speed", "hide_after",
              "audio_device"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if not args.no_gui:
        cfg = settings_dialog(cfg)
        if cfg is None:
            return
    if cfg["translator"] == "whisper" and cfg["target"] != "en":
        cfg["translator"] = "argos"                    # Whisper can only translate into English
    save_settings(cfg)
    print("settings:", cfg)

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
        capture.start(cfg.get("audio_device", ""))
    except Exception as e:
        messagebox.showerror("Audio capture failed", f"{e}\n\nMake sure PyAudioWPatch is installed "
                             "and that Windows has a working speaker/headphone device.")
        return

    def quit_app():
        capture.stop()
        engine.stop()
        root.destroy()

    overlay.on_quit = quit_app
    root.protocol("WM_DELETE_WINDOW", quit_app)

    state = {"ready_at": None, "warned": False}

    def heartbeat():                                   # one line every 5 s in app.log for troubleshooting
        while True:
            time.sleep(5)
            print(f"[health] chunks={capture.chunks} level={capture.level:.4f} "
                  f"thr={engine.stats['thr']:.4f} speaking={engine.stats['speaking']} "
                  f"decode={engine.stats['decode_s']:.2f}s err={capture.error}")

    threading.Thread(target=heartbeat, daemon=True).start()

    def poll():
        try:
            while True:
                kind, payload = ui_q.get_nowait()
                if overlay.paused:
                    continue
                if kind == "cap":
                    c: Caption = payload
                    overlay.set_text(c.original, c.translated, c.final, note=c.note, uid=c.uid)
                else:
                    ready = payload.startswith("Ready")
                    text = payload
                    if payload.startswith("Ready - play"):
                        text += f"\nListening to: {capture.device_name}"
                        state["ready_at"] = time.time()
                    overlay.set_text("", text, True, status=True, sticky=not ready)
                    if ready:
                        beep()
        except queue.Empty:
            pass
        if (state["ready_at"] and not state["warned"] and capture.chunks == 0
                and time.time() - state["ready_at"] > 8):
            state["warned"] = True
            overlay.set_text("", f"No sound has reached the app from '{capture.device_name}'.\n"
                                 "Play a video on that device, or choose another one in 'Capture audio from'.",
                             True, status=True)
        overlay.update_debug(capture, engine.stats)
        overlay.hide_if_idle()
        root.after(50, poll)

    root.after(50, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
