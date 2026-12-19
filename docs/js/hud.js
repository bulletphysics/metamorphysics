// The settings panel's behaviour (css/hud.css), as tinypathtracer's: closed at start (?hud=1 opens it), the menu
// button opens it, its X, H or Esc close it, the menu button and title fade out after IDLE seconds without input; on
// phones a bottom sheet that a swipe down (by its grabber or header) or a tap on the image closes.
import { SCENES } from './scenes.js';
const IDLE = 3;
const ARROW = (d) => `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="${d}" stroke="currentColor" stroke-width="2"
  stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;

// The previous / next scene buttons (B, N): to the scene's neighbours in SCENES, keeping the chosen renderer
function sceneNav() {
  const web = new URL('../', import.meta.url);
  const here = SCENES.findIndex((s) => new URL(s.path, web).pathname === location.pathname ||
    (s.path === 'index.html' && new URL('./', web).pathname === location.pathname));
  if (here < 0 || SCENES.length < 2) return;
  const go = (k) => {
    const s = SCENES[(here + k + SCENES.length) % SCENES.length];
    const url = new URL(s.path, web);
    const render = new URLSearchParams(location.search).get('render') || new URLSearchParams(location.search).get('backend');
    if (render) url.searchParams.set('render', render);
    location.href = url.href;
  };
  for (const [cls, k, d, label] of [['prev', -1, 'M12.5 4l-6 6 6 6', 'Previous scene (B)'], ['next', 1, 'M7.5 4l6 6-6 6', 'Next scene (N)']]) {
    const b = document.createElement('button');
    b.className = `scene-nav ${cls}`;
    b.type = 'button';
    b.title = `${label}: ${SCENES[(here + k + SCENES.length) % SCENES.length].name}`;
    b.setAttribute('aria-label', b.title);
    b.innerHTML = ARROW(d);
    b.addEventListener('click', () => go(k));
    document.body.appendChild(b);
  }
  window.addEventListener('keydown', (e) => {
    if (e.target.closest && e.target.closest('input, select, textarea')) return;
    if (e.code === 'KeyB') go(-1);
    else if (e.code === 'KeyN') go(1);
  });
}

export function setupHud({ viewport }) {
  sceneNav();
  const hud = document.getElementById('hud');
  const params = new URLSearchParams(location.search);
  const sheet = window.matchMedia('(max-width: 640px), (pointer: coarse) and (max-width: 1024px)');
  const setHud = (open) => { hud.classList.toggle('hidden', !open); hud.style.transform = ''; };
  if (params.get('hud') !== '1') setHud(false);
  document.getElementById('hud-toggle').addEventListener('click', () => setHud(true));
  hud.querySelector('.hud-close').addEventListener('click', () => setHud(false));
  window.addEventListener('keydown', (e) => {
    if (e.target.closest && e.target.closest('input, select, textarea')) return;
    if (e.code === 'KeyH') setHud(hud.classList.contains('hidden'));
    else if (e.code === 'Escape') setHud(false);
  });
  // (a tap on the image closes the sheet on phones)
  viewport.addEventListener('pointerdown', () => { if (sheet.matches && !hud.classList.contains('hidden')) setHud(false); });
  // idle: the menu button and the title fade out
  let timer = 0;
  const active = () => {
    document.body.classList.remove('idle');
    clearTimeout(timer);
    timer = setTimeout(() => document.body.classList.add('idle'), IDLE * 1000);
  };
  for (const ev of ['pointermove', 'pointerdown', 'keydown', 'wheel']) window.addEventListener(ev, active, { capture: true, passive: true });
  active();
  // swipe the sheet down to close it: it follows the finger, closes past a third of its height or on a flick
  let drag = null;
  for (const el of [hud.querySelector('.hud-grabber'), hud.querySelector('.hud-header')]) {
    el.addEventListener('pointerdown', (e) => {
      if (!sheet.matches || e.target.closest('button')) return;
      drag = { id: e.pointerId, y0: e.clientY, t0: performance.now(), dy: 0 };
      el.setPointerCapture(e.pointerId);
      hud.classList.add('dragging');
    });
    el.addEventListener('pointermove', (e) => {
      if (!drag || e.pointerId !== drag.id) return;
      drag.dy = Math.max(0, e.clientY - drag.y0);
      hud.style.transform = `translateY(${drag.dy}px)`;
    });
    const end = (e) => {
      if (!drag || e.pointerId !== drag.id) return;
      const { dy, t0 } = drag;
      drag = null;
      hud.classList.remove('dragging');
      const flick = dy / Math.max(1, performance.now() - t0) > 0.5;
      if (dy > hud.offsetHeight / 3 || (flick && dy > 24)) {
        hud.style.transform = `translateY(${hud.offsetHeight}px)`;
        setTimeout(() => setHud(false), 200);
      } else hud.style.transform = '';
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
  }
  return { setHud };
}

// The loading screen: loadingScreen('MMP box stack') shows it; .set(detail, fraction 0..1) updates it; .done() fades it
// out. .fromPathTracer(base, span) turns the path tracer's progress ("Compiling shaders 5 / 16 ...") into a fraction.
export function loadingScreen(title) {
  let el = document.getElementById('loading-overlay');
  if (!el) {
    el = document.createElement('div');
    el.id = 'loading-overlay';
    el.innerHTML = `<div class="loading-card"><div class="loading-brand">Metamorphysics</div>
      <div class="loading-title"></div><div class="progress-track"><div class="progress-bar"></div></div>
      <div class="loading-detail"></div></div>`;
    document.body.appendChild(el);
  }
  el.classList.remove('gone');
  el.querySelector('.loading-title').textContent = title;
  const bar = el.querySelector('.progress-bar'), detail = el.querySelector('.loading-detail');
  const api = {
    set(text, fraction = null) {
      if (text != null) detail.textContent = text;
      if (fraction != null) bar.style.width = `${Math.round(Math.max(0.03, Math.min(1, fraction)) * 100)}%`;
    },
    fromPathTracer(base, span) {
      return (title, d) => {
        const m = `${title} ${d || ''}`.match(/(\d+)\s*\/\s*(\d+)/);
        api.set(`${title} ${d || ''}`.trim(), m ? base + (span * Number(m[1])) / Number(m[2]) : null);
      };
    },
    done() { api.set('', 1); setTimeout(() => el.classList.add('gone'), 150); },
  };
  return api;
}
