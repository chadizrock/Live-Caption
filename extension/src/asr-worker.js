// asr-worker.js - runs Whisper inside the browser (Transformers.js + ONNX Runtime).
// Bundled by build.mjs together with the library. The model files are downloaded once from
// huggingface.co and kept in the browser cache.
import { pipeline, env } from '@huggingface/transformers';

env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = new URL('./ort/', self.location.href).href;  // ship the runtime inside the extension
env.backends.onnx.wasm.numThreads = 1;
env.backends.onnx.wasm.proxy = false;

const MODELS = {
  tiny: 'onnx-community/whisper-tiny',
  base: 'onnx-community/whisper-base',
  small: 'onnx-community/whisper-small',
};

let asr = null;

async function load({ size }) {
  const id = MODELS[size] || MODELS.base;
  const files = {};
  const progress_callback = (p) => {
    if (p && p.status === 'progress' && p.total) {
      files[p.file] = { loaded: p.loaded, total: p.total };
      let loaded = 0, total = 0;
      for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
      self.postMessage({ type: 'progress', done: loaded, total });
    }
  };
  const attempts = [];
  if (self.navigator && self.navigator.gpu) {
    attempts.push(['webgpu', { encoder_model: 'fp32', decoder_model_merged: 'q4' }]);
  }
  attempts.push(['wasm', 'q8']);

  let lastError = null;
  for (const [device, dtype] of attempts) {
    try {
      asr = await pipeline('automatic-speech-recognition', id, { device, dtype, progress_callback });
      await asr(new Float32Array(16000));               // warm-up (compiles the GPU programs)
      self.postMessage({ type: 'ready', device });
      return;
    } catch (err) {
      lastError = err;
      asr = null;
      console.warn('model load failed on', device, err);
    }
  }
  self.postMessage({ type: 'error', message: String((lastError && lastError.message) || lastError) });
}

async function decode({ id, audio, language, task, final, utt, len }) {
  try {
    const t0 = performance.now();
    const out = await asr(audio, { language: language || undefined, task, return_timestamps: false });
    const text = Array.isArray(out) ? out.map((o) => o.text).join(' ') : out.text;
    self.postMessage({ type: 'result', id, text, final, utt, len, ms: Math.round(performance.now() - t0) });
  } catch (err) {
    self.postMessage({ type: 'result', id, text: '', final, utt, len, ms: 0, error: String(err && err.message || err) });
  }
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'load') load(m);
  else if (m.type === 'decode') decode(m);
};
