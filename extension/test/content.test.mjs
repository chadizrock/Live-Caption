// Runs content.js against a tiny fake DOM: colours alternate per sentence, bar hides after speech.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const els = {};
const mk = (name) => ({ name, style: {}, textContent: '', parentNode: null, classList: { toggle() {} },
  addEventListener() {}, setPointerCapture() {}, remove() { this.parentNode = null; removed.push(name); },
  querySelector(sel) { return (els[sel] ??= mk(sel)); } });
const removed = [];
const doc = {
  documentElement: { appendChild(n) { n.parentNode = doc.documentElement; } },
  fullscreenElement: null,
  createElement() { const h = mk('host'); h.attachShadow = () => { const r = mk('root'); r.innerHTML = ''; return r; }; return h; },
  addEventListener() {},
};
let listener;
globalThis.window = globalThis;
globalThis.document = doc;
globalThis.chrome = { runtime: { onMessage: { addListener: (f) => { listener = f; } } } };
(0, eval)(readFileSync(new URL('../src/content.js', import.meta.url), 'utf8'));

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const send = (m) => listener(m);
const trans = () => els['.trans'];
const host = () => doc.documentElement; // eslint-disable-line

send({ type: 'config', hideAfter: 120, showOriginal: true });
send({ type: 'caption', uid: 0, translated: 'first', original: '안녕', final: false });
assert.equal(trans().style.color, '#FFFFFF');
send({ type: 'caption', uid: 0, translated: 'first sentence', original: '안녕', final: true });
assert.equal(trans().style.color, '#FFFFFF', 'same sentence keeps its colour');
assert.equal(trans().textContent, 'first sentence');
send({ type: 'caption', uid: 1, translated: 'second', final: false });
assert.equal(trans().style.color, '#4DA3FF', 'new sentence turns blue');
send({ type: 'caption', uid: 4, translated: 'third', final: true });     // ids can skip - colour still flips
assert.equal(trans().style.color, '#FFFFFF');
await sleep(250);
assert.equal(trans().textContent, '', 'text wiped after speech ends');
send({ type: 'status', text: 'Downloading...', sticky: true });
assert.equal(trans().textContent, 'Downloading...');
assert.equal(trans().style.color, '#FFFFFF');
await sleep(150);
assert.equal(trans().textContent, 'Downloading...', 'sticky status stays');
send({ type: 'clear' });
assert.ok(removed.includes('host'));
console.log('content.js OK: white -> blue -> white per sentence, wipes after speech, sticky progress stays, clears on stop');
