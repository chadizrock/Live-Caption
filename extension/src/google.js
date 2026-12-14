// google.js - Google Translate's free web endpoint (no key). Only the recognised TEXT is sent to
// Google, never the audio.
const CODES = { zh: 'zh-CN' };
const code = (c) => CODES[c] || c;

export async function googleTranslate(text, src, tgt, timeoutMs = 6000) {
  const q = new URLSearchParams({
    client: 'gtx', sl: !src || src === 'auto' ? 'auto' : code(src), tl: code(tgt), dt: 't', q: text,
  });
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch('https://translate.googleapis.com/translate_a/single?' + q, { signal: ctl.signal });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();
    const out = (data[0] || []).map((p) => p[0]).filter(Boolean).join('');
    if (!out) throw new Error('empty answer');
    // Foreign text that comes back unchanged means no real translation happened.
    if (tgt === 'en' && out.trim() === text.trim() && /[^\x00-\x7F]/.test(text)) throw new Error('returned the text unchanged');
    return out;
  } catch (e) {
    throw new Error(e.name === 'AbortError' ? 'timed out' : e.message);
  } finally {
    clearTimeout(timer);
  }
}
