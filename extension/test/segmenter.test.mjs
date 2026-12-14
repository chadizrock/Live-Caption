// Run:  node test/segmenter.test.mjs
import assert from 'node:assert/strict';
import { Segmenter, clean } from '../src/segmenter.js';

// minimal browser stand-ins so offscreen.js can be imported in Node
globalThis.chrome = { runtime: { onMessage: { addListener() {} }, sendMessage: () => Promise.resolve() } };
class FakeWorker {
  constructor() { FakeWorker.last = this; this.jobs = []; }
  postMessage(m) {
    if (m.type === 'load') {
      setTimeout(() => this.onmessage({ data: { type: 'progress', done: 50, total: 100 } }), 5);
      setTimeout(() => this.onmessage({ data: { type: 'ready', device: 'webgpu' } }), 15);
    } else if (m.type === 'decode') {
      this.jobs.push(m);
      setTimeout(() => this.onmessage({ data: { type: 'result', id: m.id, text: m.final ? 'final text ' + m.utt : 'live text ' + m.utt,
        final: m.final, utt: m.utt, len: m.len, ms: 5 } }), 40);
    }
  }
  terminate() {}
}
globalThis.Worker = FakeWorker;
const { LocalEngine } = await import('../src/offscreen.js');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let seed = 7;
const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; };
const noise = (amp, n = 1600) => Float32Array.from({ length: n }, () => rnd() * 3.46 * amp);  // rms = amp

// ---- 1. clean(): keeps real captions (incl. Korean), drops noise hallucinations
assert.equal(clean('안녕하세요 여러분'), '안녕하세요 여러분');
assert.equal(clean('Hello everyone'), 'Hello everyone');
for (const junk of ['...', '♪', ' ', '[BLANK_AUDIO]', '(music)', 'a', '']) assert.equal(clean(junk), '', junk);
console.log('1 clean() OK - Korean kept, "...", "[BLANK_AUDIO]", music symbols dropped');

// ---- 2. segmenter: quiet speech, partial -> final, sentence ids
async function run(amp) {
  const emitted = [];
  let decodes = 0;
  const seg = new Segmenter({
    speed: 'fast',
    requestDecode: (audio, final, utt, len) => {
      decodes++;
      queueMicrotask(() => seg.onResult({ text: `sentence ${utt}`, language: 'ko', final, utt, len }));
      return true;
    },
    emit: (c) => emitted.push(c),
  });
  const feed = async (a, sec) => { for (let i = 0; i < sec * 10; i++) { seg.push(noise(a)); await Promise.resolve(); } };
  await feed(0.0003, 1); await feed(amp, 2); await feed(0.0003, 1.2);
  await feed(amp, 2); await feed(0.0003, 1.5);
  await sleep(5);
  return { emitted, decodes };
}
for (const [label, amp] of [['very quiet', 0.004], ['normal', 0.05], ['loud', 0.3]]) {
  const { emitted } = await run(amp);
  const finals = emitted.filter((c) => c.final);
  assert.equal(finals.length, 2, `${label}: ${finals.length} finals`);
  assert.deepEqual(finals.map((c) => c.uid), [0, 1]);
  assert.ok(emitted.some((c) => !c.final), 'live updates streamed');
  console.log(`2 ${label.padEnd(10)} speech: ${emitted.length} captions, finals = ${finals.map((c) => c.translated)}`);
}

// ---- 3. a late live update of a finished sentence is ignored
{
  const out = [];
  const seg = new Segmenter({ speed: 'fast', requestDecode: () => true, emit: (c) => out.push(c) });
  seg.utt = 3;
  seg.onResult({ text: 'old live text', final: false, utt: 2, len: 100 });
  assert.equal(out.length, 0);
  console.log('3 stale live update dropped');
}

// ---- 4. LocalEngine: worker busy -> live updates skipped, finals never lost
{
  const out = [], status = [];
  const eng = new LocalEngine({ speed: 'fast', model: 'base', source: 'ko', target: 'en', translator: 'whisper' },
                              (c) => out.push(c), (s) => status.push(s));
  eng.start();
  await sleep(60);
  assert.ok(eng.ready, 'engine became ready');
  assert.ok(status.some((s) => s.text.startsWith('Downloading speech model')), 'download progress shown');
  assert.ok(status.some((s) => s.text.startsWith('Ready') && !s.sticky), 'Ready message shown');
  const feed = async (a, sec) => { for (let i = 0; i < sec * 10; i++) { eng.push(noise(a)); await sleep(15); } };
  await feed(0.0003, 1); await feed(0.05, 2.5); await feed(0.0003, 1.2);
  await feed(0.05, 2.5); await feed(0.0003, 1.5);
  await sleep(300);
  const finals = out.filter((c) => c.final);
  assert.equal(finals.length, 2, 'both sentences finished: ' + JSON.stringify(out.map((c) => [c.final, c.uid])));
  assert.deepEqual(finals.map((c) => c.uid), [0, 1]);
  const jobs = FakeWorker.last.jobs;
  assert.equal(jobs.filter((j) => j.task === 'translate').length, jobs.length, 'task=translate for English output');
  assert.equal(jobs[0].language, 'korean');
  console.log(`4 LocalEngine OK - ${jobs.length} decodes, ${out.length} captions, finals: ${finals.map((c) => c.translated)}`);
}

// ---- 5. Google Translate: Whisper transcribes (original language), Google translates the text
async function runEngine(settings) {
  const out = [];
  const eng = new LocalEngine({ speed: 'fast', model: 'base', ...settings }, (c) => out.push(c), () => {});
  eng.start();
  await sleep(60);
  const feed = async (a, sec) => { for (let i = 0; i < sec * 10; i++) { eng.push(noise(a)); await sleep(15); } };
  await feed(0.0003, 1); await feed(0.05, 2.5); await feed(0.0003, 1.5);
  await sleep(300);
  return { out, jobs: FakeWorker.last.jobs };
}
{
  let calls = 0;
  globalThis.fetch = async (url) => {
    calls++;
    assert.ok(String(url).startsWith('https://translate.googleapis.com/'), 'asks Google');
    assert.ok(String(url).includes('tl=en') && String(url).includes('sl=ko'));
    return { ok: true, json: async () => [[['Hello everyone', '안녕 여러분']], null, 'ko'] };
  };
  const { out, jobs } = await runEngine({ source: 'ko', target: 'en', translator: 'google' });
  const fin = out.filter((c) => c.final);
  assert.equal(fin.length, 1);
  assert.equal(fin[0].translated, 'Hello everyone');
  assert.ok(fin[0].original.startsWith('live text'), 'original text kept for the small line');
  assert.equal(fin[0].note, '');
  assert.ok(jobs.every((j) => j.task === 'transcribe'), 'Whisper only transcribes in Google mode');
  console.log(`5 Google OK - "${fin[0].original}" -> "${fin[0].translated}" (${calls} requests, whisper task = transcribe)`);
}

// ---- 6. Google unreachable: clear message, original text still shown, no endless waiting
{
  let calls = 0;
  globalThis.fetch = async () => { calls++; throw new TypeError('Failed to fetch'); };
  const { out } = await runEngine({ source: 'ko', target: 'en', translator: 'google' });
  const fin = out.filter((c) => c.final);
  assert.equal(fin.length, 1);
  assert.ok(fin[0].note.includes('Google Translate could not be reached'), fin[0].note);
  assert.equal(fin[0].translated, fin[0].original, 'falls back to the original text');
  assert.ok(calls <= 2, 'stops retrying during the cool-down, calls=' + calls);
  console.log(`6 Google down -> note: "${fin[0].note}" (only ${calls} request(s))`);
}

// ---- 7. Whisper -> English and "original only" never call Google
{
  let calls = 0;
  globalThis.fetch = async () => { calls++; return { ok: true, json: async () => [[['x']]] }; };
  const a = await runEngine({ source: 'ko', target: 'en', translator: 'whisper' });
  assert.ok(a.jobs.every((j) => j.task === 'translate'));
  const b = await runEngine({ source: 'ko', target: 'en', translator: 'none' });
  assert.ok(b.jobs.every((j) => j.task === 'transcribe'));
  assert.equal(calls, 0);
  console.log('7 Whisper->English uses task=translate, "original only" uses transcribe, no Google calls');
}
console.log('ALL OK');
