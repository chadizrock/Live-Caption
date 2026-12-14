"""
server.py - runs the caption engine on your PC (or any server) for the Android app.

    python server.py            (listens on port 8765)

The phone streams 16 kHz mono 16-bit PCM audio to ws://<pc-ip>:8765/ws?src=ko&tgt=en
and receives JSON messages:
    {"type": "caption", "original": "...", "translated": "...", "final": true, "language": "ko"}
    {"type": "status",  "text": "..."}

No password: only use it on a network you trust (home Wi-Fi), or put it behind a VPN / reverse proxy.
"""
import asyncio
import json
import os
import socket

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket

from engine import CaptionEngine

app = FastAPI()
MODEL = os.environ.get("LC_MODEL", "small")
DEVICE = os.environ.get("LC_DEVICE", "auto")
TRANSLATOR = os.environ.get("LC_TRANSLATOR", "whisper")   # whisper | argos
SPEED = os.environ.get("LC_SPEED", "fast")          # fast | balanced | accurate


@app.websocket("/ws")
async def caption_socket(ws: WebSocket, src: str = "auto", tgt: str = "en",
                         translator: str = TRANSLATOR):
    await ws.accept()
    if translator not in ("whisper", "argos"):
        translator = TRANSLATOR
    if translator == "whisper" and tgt != "en":
        translator = "argos"                        # Whisper can only translate into English
    loop = asyncio.get_running_loop()
    out: asyncio.Queue = asyncio.Queue()

    def push(obj):
        loop.call_soon_threadsafe(out.put_nowait, obj)

    try:
        engine = CaptionEngine(
            on_caption=lambda c: push({"type": "caption", "original": c.original,
                                       "translated": c.translated, "note": c.note, "uid": c.uid, "final": c.final,
                                       "language": c.language}),
            on_status=lambda s: push({"type": "status", "text": s}),
            model_size=MODEL, source=src, target=tgt, translator=translator, device=DEVICE,
            speed=SPEED)
    except ValueError as e:
        await ws.send_text(json.dumps({"type": "status", "text": str(e)}))
        await ws.close()
        return
    engine.start()

    async def sender():
        while True:
            await ws.send_text(json.dumps(await out.get()))

    task = asyncio.create_task(sender())
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                engine.feed(pcm)
    finally:
        task.cancel()
        engine.stop()


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    print(f"\n  Enter this in the Android app:  {lan_ip()}:8765\n")
    uvicorn.run(app, host="0.0.0.0", port=8765)
