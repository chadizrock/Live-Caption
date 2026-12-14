// worklet.js - runs in the audio thread; hands the main thread 100 ms blocks of mono audio.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(1600); // 100 ms at 16 kHz
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0];
    if (ch && ch[0]) {
      const a = ch[0];
      const b = ch.length > 1 ? ch[1] : null;
      for (let i = 0; i < a.length; i++) {
        this.buf[this.n++] = b ? (a[i] + b[i]) * 0.5 : a[i];
        if (this.n === this.buf.length) {
          const copy = this.buf.slice(0);
          this.port.postMessage(copy, [copy.buffer]);
          this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('pcm-capture', PcmCapture);
