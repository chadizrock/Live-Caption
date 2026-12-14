// content.js - draws the caption bar on top of the page (and in fullscreen). White / blue text:
// every new sentence flips to the other colour. The bar disappears shortly after speech ends.
(() => {
  if (window.__lctInstalled) return;
  window.__lctInstalled = true;

  const WHITE = '#FFFFFF';
  const BLUE = '#4DA3FF';
  const cfg = { hideAfter: 1000, showOriginal: true };
  let host = null, noteEl, origEl, transEl, bar;
  let hideTimer = null;
  let lastUid = null, colorIdx = 1;      // first sentence flips to index 0 = white
  let offset = { x: 0, y: 0 };

  function build() {
    host = document.createElement('div');
    host.style.cssText = 'all:initial;position:fixed;left:0;right:0;bottom:8%;z-index:2147483647;' +
      'display:none;justify-content:center;pointer-events:none;';
    const root = host.attachShadow({ mode: 'open' });
    root.innerHTML = `
      <style>
        .bar{max-width:80vw;background:rgba(11,11,16,.9);border-radius:10px;padding:10px 22px;
             text-align:center;font-family:"Segoe UI",system-ui,sans-serif;pointer-events:auto;
             cursor:move;white-space:pre-line;user-select:none;box-shadow:0 2px 12px rgba(0,0,0,.5)}
        .note{font-size:13px;font-style:italic;color:${WHITE};margin-bottom:4px}
        .orig{font-size:16px;margin-bottom:2px;color:${WHITE}}
        .trans{font-size:28px;font-weight:700;line-height:1.25;color:${WHITE}}
        .note:empty,.orig:empty{display:none}
      </style>
      <div class="bar"><div class="note"></div><div class="orig"></div><div class="trans"></div></div>`;
    bar = root.querySelector('.bar');
    noteEl = root.querySelector('.note');
    origEl = root.querySelector('.orig');
    transEl = root.querySelector('.trans');

    let drag = null;                       // drag the bar anywhere
    bar.addEventListener('pointerdown', (e) => {
      drag = { x: e.clientX - offset.x, y: e.clientY - offset.y };
      bar.setPointerCapture(e.pointerId);
    });
    bar.addEventListener('pointermove', (e) => {
      if (!drag) return;
      offset = { x: e.clientX - drag.x, y: e.clientY - drag.y };
      bar.style.transform = `translate(${offset.x}px,${offset.y}px)`;
    });
    bar.addEventListener('pointerup', () => { drag = null; });
    attach();
  }

  // In fullscreen the bar must live inside the fullscreen element to stay visible.
  function attach() {
    if (!host) return;
    const fs = document.fullscreenElement;
    const parent = fs && fs.tagName !== 'VIDEO' && fs.tagName !== 'IFRAME' ? fs : document.documentElement;
    if (host.parentNode !== parent) parent.appendChild(host);
  }
  document.addEventListener('fullscreenchange', attach);

  function tail(s, n = 160) { return s.length <= n ? s : '...' + s.slice(-n); }

  function hide() {
    if (!host) return;
    host.style.display = 'none';
    noteEl.textContent = origEl.textContent = transEl.textContent = '';
  }

  function arm(ms) {
    clearTimeout(hideTimer);
    if (ms > 0) hideTimer = setTimeout(hide, ms);
  }

  function show(note, orig, trans, color) {
    if (!host) build();
    attach();
    noteEl.textContent = note || '';
    origEl.textContent = orig || '';
    transEl.textContent = trans || '';
    origEl.style.color = transEl.style.color = color;
    host.style.display = 'flex';
  }

  chrome.runtime.onMessage.addListener((m) => {
    if (m.type === 'config') {
      cfg.hideAfter = m.hideAfter ?? cfg.hideAfter;
      cfg.showOriginal = m.showOriginal ?? cfg.showOriginal;
    } else if (m.type === 'caption') {
      if (m.uid !== lastUid) { lastUid = m.uid; colorIdx ^= 1; }
      show(m.note, cfg.showOriginal ? tail(m.original || '') : '', tail(m.translated || ''),
           colorIdx ? BLUE : WHITE);
      arm(m.final ? cfg.hideAfter : Math.max(cfg.hideAfter, 4000));
    } else if (m.type === 'status') {
      show('', '', m.text, WHITE);
      arm(m.sticky ? 0 : 5000);
    } else if (m.type === 'clear') {
      clearTimeout(hideTimer);
      if (host) { host.remove(); host = null; }
      lastUid = null; colorIdx = 1; offset = { x: 0, y: 0 };
    }
  });
})();
