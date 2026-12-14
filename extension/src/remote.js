// remote.js - streams audio to server.py on your PC and receives finished captions back.

export class RemoteEngine {
  constructor({ server, source, target, translator, onCaption, onStatus }) {
    Object.assign(this, { server, source, target, translator, onCaption, onStatus });
    this.ws = null;
    this.stopped = false;
  }

  start() {
    const q = new URLSearchParams({ src: this.source, tgt: this.target, translator: this.translator });
    this.ws = new WebSocket(`ws://${this.server}/ws?${q}`);
    this.ws.binaryType = 'arraybuffer';
    const timer = setTimeout(() => {
      if (this.ws && this.ws.readyState !== 1) this.fail();
    }, 6000);
    this.ws.onopen = () => {
      clearTimeout(timer);
      this.onStatus({ text: 'Connected to your PC engine - it is loading the models ...', sticky: true });
    };
    this.ws.onmessage = (ev) => {
      let m;
      try { m = JSON.parse(ev.data); } catch { return; }
      if (m.type === 'caption') {
        this.onCaption({ original: m.original || '', translated: m.translated || '', note: m.note || '',
                         final: !!m.final, uid: m.uid || 0, language: m.language || '' });
      } else if (m.type === 'status') {
        this.onStatus({ text: m.text, sticky: !String(m.text).startsWith('Ready') });
      }
    };
    this.ws.onerror = () => { clearTimeout(timer); this.fail(); };
    this.ws.onclose = () => {
      clearTimeout(timer);
      if (!this.stopped) this.onStatus({ text: 'The connection to your PC engine closed.', sticky: false });
    };
  }

  fail() {
    if (this.stopped) return;
    this.onStatus({
      text: `Could not reach your PC engine at ${this.server}.\nStart it with: python server.py`,
      sticky: true,
    });
  }

  push(float32) {
    if (!this.ws || this.ws.readyState !== 1) return;
    const i16 = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i++) {
      const v = Math.max(-1, Math.min(1, float32[i]));
      i16[i] = v < 0 ? v * 32768 : v * 32767;
    }
    this.ws.send(i16.buffer);
  }

  stop() {
    this.stopped = true;
    try { this.ws && this.ws.close(); } catch { /* ignore */ }
  }
}
