const LANGS = [['auto', 'Auto-detect'], ['ko', 'Korean'], ['ja', 'Japanese'], ['zh', 'Chinese'],
  ['en', 'English'], ['es', 'Spanish'], ['fr', 'French'], ['de', 'German'], ['ru', 'Russian'],
  ['pt', 'Portuguese'], ['it', 'Italian'], ['id', 'Indonesian'], ['th', 'Thai'], ['vi', 'Vietnamese'],
  ['hi', 'Hindi'], ['ar', 'Arabic'], ['tr', 'Turkish'], ['tl', 'Tagalog']];
const DEFAULTS = { mode: 'local', source: 'auto', localTranslator: 'google', localTarget: 'en',
  remoteTarget: 'en', translator: 'whisper', model: 'base', speed: 'fast', hideAfter: '1000',
  server: 'localhost:8765', showOriginal: true };

const $ = (id) => document.getElementById(id);
const FIELDS = ['mode', 'source', 'localTranslator', 'localTarget', 'remoteTarget', 'translator', 'model', 'speed',
  'hideAfter', 'server'];
let running = false;

for (const [code, name] of LANGS) {
  $('source').add(new Option(name, code));
  if (code !== 'auto') {
    $('remoteTarget').add(new Option(name, code));
    $('localTarget').add(new Option(name, code));
  }
}

function applyMode() {
  const remote = $('mode').value === 'remote';
  document.querySelectorAll('.local').forEach((e) => e.classList.toggle('hidden', remote));
  document.querySelectorAll('.remote').forEach((e) => e.classList.toggle('hidden', !remote));
  // the language list only matters for Google Translate (Whisper can only translate to English)
  $('localTargetRow').classList.toggle('hidden', remote || $('localTranslator').value !== 'google');
}

function setRunning(r) {
  running = r;
  $('go').textContent = r ? 'Stop captions' : 'Start captions on this tab';
  $('go').classList.toggle('stop', r);
  if (!r) $('bar').style.width = '0';
}

function readSettings() {
  const s = { showOriginal: $('showOriginal').checked };
  for (const f of FIELDS) s[f] = $(f).value;
  return s;
}

async function init() {
  const saved = { ...DEFAULTS, ...(await chrome.storage.local.get(Object.keys(DEFAULTS))) };
  for (const f of FIELDS) {
    $(f).value = saved[f];
    if ($(f).value !== String(saved[f])) $(f).value = DEFAULTS[f];   // value no longer offered
  }
  $('showOriginal').checked = saved.showOriginal;
  applyMode();
  const st = await chrome.runtime.sendMessage({ target: 'background', type: 'getState' });
  setRunning(!!(st && st.running));
  if (st && st.status) $('status').textContent = st.status;
}

$('mode').addEventListener('change', applyMode);
$('localTranslator').addEventListener('change', applyMode);

$('go').addEventListener('click', async () => {
  if (running) {
    await chrome.runtime.sendMessage({ target: 'background', type: 'stop' });
    setRunning(false);
    $('status').textContent = 'Stopped.';
    return;
  }
  const s = readSettings();
  await chrome.storage.local.set(s);
  const local = s.mode === 'local';
  const settings = {
    mode: s.mode, source: s.source, speed: s.speed, model: s.model,
    translator: local ? s.localTranslator : s.translator,
    server: s.server.trim(), showOriginal: s.showOriginal, hideAfter: Number(s.hideAfter),
    target: local ? (s.localTranslator === 'google' ? s.localTarget : 'en') : s.remoteTarget,
  };
  if (settings.mode === 'remote' && settings.translator === 'whisper' && settings.target !== 'en') {
    settings.translator = 'argos';             // Whisper can only translate into English
  }
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) { $('status').textContent = 'Open the video tab first.'; return; }
  $('status').textContent = 'Starting ...';
  setRunning(true);
  const r = await chrome.runtime.sendMessage({ target: 'background', type: 'start', tabId: tab.id, settings });
  if (!r || !r.ok) {
    setRunning(false);
    $('status').textContent = 'Could not start: ' + ((r && r.error) || 'unknown error') +
      '\n(This page type may not allow audio capture.)';
  }
});

chrome.runtime.onMessage.addListener((m) => {
  if (m.target !== 'popup') return;
  if (m.type === 'status') $('status').textContent = m.text;
  if (m.type === 'level') {
    $('bar').style.width = Math.min(100, (m.value / 0.1) * 100) + '%';
    $('bar').classList.toggle('speech', !!m.speaking);
  }
});

init();
