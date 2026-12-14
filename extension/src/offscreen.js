// offscreen.js - captures the tab's audio, runs the speech engine, sends captions back.
import { Segmenter } from './segmenter.js';
import { RemoteEngine } from './remote.js';
import { googleTranslate } from './google.js';

const LANG_NAMES = {
  ko: 'korean', ja: 'japanese', zh: 'chinese', en: 'english', es: 'spanish', fr: 'french',
  de: 'german', ru: 'russian', pt: 'portuguese', it: 'italian', id: 'indonesian', th: 'thai',
  vi: 'vietnamese', hi: 'hindi', ar: 'arabic', tr: 'turkish', tl: 'tagalog',
};

let session = null;

const toBg = (type, data = {}) =>
  chrome.runtime.sendMessage({ target: 'background', type, ...data }).catch(() => {});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.target !== 'offscreen') return;
  if (msg.type === 'ping') { sendResponse({ ok: true }); return; }
  if (msg.type === 'start') {
    startSession(msg).then(() => sendResponse({ ok: true }))
      .catch((e) => { stopSession(); sendResponse({ ok: false, error: String((e && e.message) || e) }); });
    return true;
  }
  if (msg.type === 'stop') { stopSession(); sendResponse({ ok: true }); }
});

function fmtMB(n) { return Math.round(n / 1e6); }

export class LocalEngine {
  constructor(settings, onCaption, onStatus) {
    this.s = settings;
    this.onCaption = onCaption;
    this.onStatus = onStatus;
    this.ready = false;
    this.busy = false;
    this.finals = [];
    this.nextId = 1;
    this.worker = null;
    this.seq = 0;                 // numbers the captions so late translations cannot overwrite newer ones
    this.shownSeq = 0;
    this.cache = new Map();
    this.downUntil = 0;           // after a Google failure, don't wait for it again for a few seconds
    this.lastError = '';
    this.segmenter = new Segmenter({
      speed: settings.speed,
      requestDecode: (audio, final, utt, len) => this.request(audio, final, utt, len),
      emit: (c) => this.deliver(c),
    });
  }

  /** Whisper's text arrives in c.translated. Optionally pass it through Google Translate. */
  deliver(c) {
    const s = this.s;
    if (s.translator !== 'google' || s.source === s.target) {
      this.onCaption({ ...c, original: '', note: '' });
      return;
    }
    const seq = ++this.seq;
    const original = c.translated;
    this.translate(original).then(({ text, note }) => {
      if (seq < this.shownSeq) return;                    // a newer caption is already on screen
      this.shownSeq = seq;
      this.onCaption({ original, translated: text, note, final: c.final, uid: c.uid, language: c.language });
    });
  }

  async translate(text) {
    if (this.cache.has(text)) return { text: this.cache.get(text), note: '' };
    const fail = () => ({ text, note: `Google Translate could not be reached (${this.lastError}) - showing the original text` });
    if (Date.now() < this.downUntil) return fail();
    try {
      const out = await googleTranslate(text, this.s.source, this.s.target);
      if (this.cache.size > 300) this.cache.clear();
      this.cache.set(text, out);
      return { text: out, note: '' };
    } catch (e) {
      this.lastError = e.message;
      this.downUntil = Date.now() + 8000;
      return fail();
    }
  }

  start() {
    this.onStatus({ text: `Preparing speech model '${this.s.model}' ...`, sticky: true });
    this.worker = new Worker('asr-worker.js', { type: 'module' });
    this.worker.onerror = (e) => this.onStatus({ text: `Speech engine error: ${e.message || e}`, sticky: true });
    this.worker.onmessage = (e) => this.onWorker(e.data);
    this.worker.postMessage({ type: 'load', size: this.s.model });
  }

  onWorker(m) {
    if (m.type === 'progress') {
      const frac = m.total ? Math.min(0.99, m.done / m.total) : 0;
      const n = Math.floor(frac * 20);
      this.onStatus({
        text: `Downloading speech model '${this.s.model}' (first time only)\n` +
              `[${'█'.repeat(n)}${'░'.repeat(20 - n)}] ${Math.floor(frac * 100)}%  -  ${fmtMB(m.done)} / ${fmtMB(m.total)} MB`,
        sticky: true,
      });
    } else if (m.type === 'ready') {
      this.ready = true;
      this.device = m.device;
      this.onStatus({ text: `Ready - play a video or audio with speech  (${m.device === 'webgpu' ? 'graphics card' : 'CPU'} mode)`, sticky: false });
    } else if (m.type === 'error') {
      this.onStatus({ text: `The speech model could not start: ${m.message}`, sticky: true });
    } else if (m.type === 'result') {
      this.busy = false;
      this.segmenter.onResult(m);
      this.pump();
    }
  }

  request(audio, final, utt, len) {
    if (final) {
      this.finals.push({ audio, final, utt, len });
      this.pump();
      return true;
    }
    if (this.busy || this.finals.length) return false;     // skip live update while Whisper is busy
    this.send({ audio, final, utt, len });
    return true;
  }

  pump() {
    if (this.busy || !this.finals.length) return;
    this.send(this.finals.shift());
  }

  send(job) {
    this.busy = true;
    const s = this.s;
    this.worker.postMessage({
      type: 'decode', id: this.nextId++, audio: job.audio, final: job.final, utt: job.utt, len: job.len,
      language: s.source === 'auto' ? null : LANG_NAMES[s.source],
      task: s.translator === 'whisper' ? 'translate' : 'transcribe',
    }, [job.audio.buffer]);
  }

  push(chunk) {
    if (this.ready) this.segmenter.push(chunk);
  }
  get stats() { return this.segmenter.stats; }
  stop() { try { this.worker && this.worker.terminate(); } catch { /* ignore */ } }
}

async function startSession({ streamId, settings }) {
  stopSession();
  const onCaption = (c) => toBg('caption', { caption: c });
  const onStatus = (s) => toBg('status', s);

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
    video: false,
  });

  // Capturing a tab silences it, so play the sound through to the speakers again.
  const playCtx = new AudioContext();
  playCtx.createMediaStreamSource(stream).connect(playCtx.destination);

  // A second 16 kHz copy of the same sound is what the speech engine listens to.
  const ctx = new AudioContext({ sampleRate: 16000 });
  await ctx.audioWorklet.addModule('worklet.js');
  const node = new AudioWorkletNode(ctx, 'pcm-capture');
  const mute = ctx.createGain();
  mute.gain.value = 0;
  ctx.createMediaStreamSource(stream).connect(node);
  node.connect(mute).connect(ctx.destination);
  await Promise.all([playCtx.resume(), ctx.resume()]);

  const engine = settings.mode === 'remote'
    ? new RemoteEngine({
        server: settings.server, source: settings.source, target: settings.target,
        translator: settings.translator, onCaption, onStatus })
    : new LocalEngine(settings, onCaption, onStatus);
  engine.start();

  let lastLevel = 0;
  let level = 0;
  node.port.onmessage = (e) => {
    const chunk = e.data;
    let s = 0;
    for (let i = 0; i < chunk.length; i++) s += chunk[i] * chunk[i];
    level = Math.sqrt(s / chunk.length);
    engine.push(chunk);
    const now = performance.now();
    if (now - lastLevel > 150) {
      lastLevel = now;
      const speaking = engine.stats ? engine.stats.speaking : level > 0.01;
      chrome.runtime.sendMessage({ target: 'popup', type: 'level', value: level, speaking }).catch(() => {});
    }
  };

  stream.getAudioTracks().forEach((t) => { t.onended = () => { stopSession(); toBg('ended'); }; });
  session = { stream, playCtx, ctx, node, engine };
}

function stopSession() {
  if (!session) return;
  const { stream, playCtx, ctx, node, engine } = session;
  session = null;
  try { node.port.onmessage = null; } catch { /* ignore */ }
  try { engine.stop(); } catch { /* ignore */ }
  try { stream.getTracks().forEach((t) => { t.onended = null; t.stop(); }); } catch { /* ignore */ }
  try { playCtx.close(); } catch { /* ignore */ }
  try { ctx.close(); } catch { /* ignore */ }
}
