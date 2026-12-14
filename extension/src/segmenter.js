// segmenter.js - decides when a sentence starts and ends, and when to ask Whisper for a live
// (partial) or finished (final) caption. Same logic as the Windows app's engine.py.

export const SR = 16000;
const FRAME = 320; // 20 ms

export const PRESETS = {
  fast:     { step: 0.5, endSilence: 0.45, maxUtt: 6,  reuse: true  },
  balanced: { step: 0.8, endSilence: 0.6,  maxUtt: 8,  reuse: true  },
  accurate: { step: 1.2, endSilence: 0.8,  maxUtt: 12, reuse: false },
};

const NOISE = /^[\p{P}\p{S}\p{Z}\s]*$/u;           // only punctuation / symbols (e.g. "...", "♪")
const TAGGED = /^[\[(（【].*[\])）】]$/u;             // "[BLANK_AUDIO]", "(music)"

export function clean(text) {
  const t = (text || '').trim();
  return t.length < 2 || NOISE.test(t) || TAGGED.test(t) ? '' : t;
}

function frameRms(x) {
  const n = Math.floor(x.length / FRAME);
  if (n === 0) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * x[i];
    return { rms: [Math.sqrt(s / Math.max(1, x.length))], fsz: Math.max(1, x.length) };
  }
  const rms = new Array(n);
  for (let f = 0; f < n; f++) {
    let s = 0;
    const o = f * FRAME;
    for (let i = 0; i < FRAME; i++) { const v = x[o + i]; s += v * v; }
    rms[f] = Math.sqrt(s / FRAME);
  }
  return { rms, fsz: FRAME };
}

function concat(a, b) {
  const out = new Float32Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

export class Segmenter {
  /**
   * requestDecode(audio, final, utt, len) -> boolean   (false = a live update was skipped, worker busy)
   * emit({translated, final, uid, language})
   */
  constructor({ speed = 'fast', requestDecode, emit, fixedThreshold = null }) {
    const p = PRESETS[speed] || PRESETS.balanced;
    this.step = p.step; this.endSilence = p.endSilence; this.maxUtt = p.maxUtt; this.reuse = p.reuse;
    this.requestDecode = requestDecode;
    this.emit = emit;
    this.fixed = fixedThreshold;
    this.floor = 0.0007;          // background level, learned while idle
    this.utt = 0;                 // sentence number
    this.stats = { level: 0, thr: 0, speaking: false };
    this.reset();
  }

  reset() {
    this.buf = new Float32Array(0);
    this.speech = false;
    this.silence = 0;
    this.since = 0;
    this.last = { text: '', lang: '', len: 0 };   // last live decode of this sentence
    this.lastShown = '';
  }

  finish() { this.utt += 1; this.reset(); }

  push(chunk) {
    const { rms, fsz } = frameRms(chunk);
    if (!this.speech) {                                 // learn the background level while idle
      const sorted = [...rms].sort((a, b) => a - b);
      const low = sorted[Math.floor(0.2 * (sorted.length - 1))];
      this.floor = low < this.floor ? low : this.floor * 0.98 + low * 0.02;
    }
    const thr = this.fixed ?? Math.min(0.02, Math.max(0.0015, this.floor * 3));
    let lastLoud = -1;
    rms.forEach((v, i) => { if (v >= thr) lastLoud = i; });
    this.stats = { level: Math.max(...rms), thr, speaking: this.speech || lastLoud >= 0 };

    if (lastLoud >= 0) { this.speech = true; this.silence = (rms.length - 1 - lastLoud) * fsz; }
    else this.silence += chunk.length;
    this.buf = concat(this.buf, chunk);

    if (!this.speech) {                                 // idle: keep only a short pre-roll
      const keep = Math.floor(0.4 * SR);
      if (this.buf.length > keep) this.buf = this.buf.slice(this.buf.length - keep);
      this.since = 0;
      return;
    }
    this.since += chunk.length;
    const ended = this.silence >= this.endSilence * SR || this.buf.length >= this.maxUtt * SR;
    if (ended || this.since >= this.step * SR) this.decode(ended);
  }

  decode(ended) {
    let audio = this.buf;
    if (ended) {                                        // trim trailing silence before the final decode
      const cut = Math.max(0, Math.min(this.silence - Math.floor(0.2 * SR), this.buf.length - SR / 2));
      audio = this.buf.subarray(0, this.buf.length - cut);
    }
    const speechEnd = this.buf.length - (this.silence < this.buf.length ? this.silence : 0);
    if (ended && this.reuse && this.last.text && this.last.len >= speechEnd - 0.25 * SR) {
      // the last live update already covers the whole sentence: finish instantly
      this.emit({ translated: this.last.text, final: true, uid: this.utt, language: this.last.lang });
      this.finish();
      return;
    }
    if (ended) {
      this.requestDecode(audio.slice(), true, this.utt, this.buf.length);
      this.finish();
    } else if (this.requestDecode(audio.slice(), false, this.utt, this.buf.length)) {
      this.since = 0;
    }
  }

  /** Called with the worker's answer. */
  onResult({ text, language, final, utt, len }) {
    if (!final && utt !== this.utt) return;             // late live update of a finished sentence
    const t = clean(text);
    if (!final && t) this.last = { text: t, lang: language || '', len };
    if (!t) return;
    if (!final) {
      if (t === this.lastShown) return;
      this.lastShown = t;
    }
    this.emit({ translated: t, final, uid: utt, language: language || '' });
  }
}
