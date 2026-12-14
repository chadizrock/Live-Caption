// background.js - service worker: starts/stops a captioning session for one tab.

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const EMPTY = { running: false, tabId: null, status: '', settings: null };

async function getState() {
  const { state } = await chrome.storage.session.get('state');
  return state || { ...EMPTY };
}
async function setState(patch) {
  const s = { ...(await getState()), ...patch };
  await chrome.storage.session.set({ state: s });
  return s;
}

async function ensureOffscreen() {
  const ctxs = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  if (ctxs.length) return;
  await chrome.offscreen.createDocument({
    url: 'offscreen.html',
    reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
    justification: 'Capture the tab audio and run speech recognition for live captions',
  });
}

async function waitOffscreen() {
  for (let i = 0; i < 40; i++) {
    try {
      const r = await chrome.runtime.sendMessage({ target: 'offscreen', type: 'ping' });
      if (r && r.ok) return;
    } catch { /* not ready yet */ }
    await sleep(100);
  }
  throw new Error('The audio engine page did not start.');
}

async function injectContent(tabId, settings) {
  await chrome.scripting.executeScript({ target: { tabId }, files: ['content.js'] });
  await chrome.tabs.sendMessage(tabId, {
    type: 'config', hideAfter: settings.hideAfter, showOriginal: settings.showOriginal });
}

async function start(tabId, settings) {
  await stop();
  await setState({ running: true, tabId, status: 'Starting ...', settings });
  await ensureOffscreen();
  await waitOffscreen();
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });
  await injectContent(tabId, settings);
  const r = await chrome.runtime.sendMessage({ target: 'offscreen', type: 'start', streamId, settings });
  if (!r || !r.ok) throw new Error((r && r.error) || 'The audio engine did not start.');
}

async function stop() {
  const st = await getState();
  try { await chrome.runtime.sendMessage({ target: 'offscreen', type: 'stop' }); } catch { /* none running */ }
  if (st.tabId != null) { try { await chrome.tabs.sendMessage(st.tabId, { type: 'clear' }); } catch { /* tab gone */ } }
  await setState({ ...EMPTY });
}

async function relay(msg) {
  const st = await getState();
  if (msg.type === 'status') {
    await setState({ status: msg.text });
    chrome.runtime.sendMessage({ target: 'popup', type: 'status', text: msg.text }).catch(() => {});
    if (st.tabId != null) {
      chrome.tabs.sendMessage(st.tabId, { type: 'status', text: msg.text, sticky: !!msg.sticky }).catch(() => {});
    }
  } else if (msg.type === 'caption' && st.tabId != null) {
    chrome.tabs.sendMessage(st.tabId, { type: 'caption', ...msg.caption }).catch(() => {});
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.target !== 'background') return;
  (async () => {
    try {
      switch (msg.type) {
        case 'start': await start(msg.tabId, msg.settings); return { ok: true };
        case 'stop': await stop(); return { ok: true };
        case 'getState': return await getState();
        case 'caption':
        case 'status': await relay(msg); return { ok: true };
        case 'ended': await stop(); return { ok: true };
        default: return { ok: false };
      }
    } catch (e) {
      const text = String((e && e.message) || e);
      await stop();
      return { ok: false, error: text };
    }
  })().then(sendResponse);
  return true;
});

// The page was reloaded/navigated: put the caption bar back.
chrome.tabs.onUpdated.addListener(async (tabId, info) => {
  const st = await getState();
  if (st.running && st.tabId === tabId && info.status === 'complete' && st.settings) {
    try { await injectContent(tabId, st.settings); }
    catch { /* new site: Chrome asks for a fresh click on the extension icon */ }
  }
});
chrome.tabs.onRemoved.addListener(async (tabId) => {
  const st = await getState();
  if (st.running && st.tabId === tabId) await stop();
});
