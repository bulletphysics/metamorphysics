// Steering a walking robot: a velocity command { vx, vy, wz } (forward m/s, sideways m/s, turning rad/s) from the
// keys - W/S or up/down forward and back, A/D or left/right turn, Q/E sideways - or, on touch screens (or ?pad=1), a
// joystick in the bottom right corner (up and down: forward and back; left and right: turn). The command eases toward
// the target (rate: per second), within the limits the policy was trained on.
export function setupSteering({ max = { vx: 0.3, vy: 0.15, wz: 1.0 }, rate = 2.5, onChange = null } = {}) {
  const keys = new Set();
  const target = { vx: 0, vy: 0, wz: 0 }, cmd = { vx: 0, vy: 0, wz: 0 };
  const fromKeys = () => {
    const f = (a, b) => (keys.has(a) || keys.has(b) ? 1 : 0);
    target.vx = (f('KeyW', 'ArrowUp') - f('KeyS', 'ArrowDown')) * max.vx;
    target.wz = (f('KeyA', 'ArrowLeft') - f('KeyD', 'ArrowRight')) * max.wz;
    target.vy = (f('KeyQ', 'KeyQ') - f('KeyE', 'KeyE')) * max.vy;
  };
  const steerKeys = new Set(['KeyW', 'KeyS', 'KeyA', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']);
  window.addEventListener('keydown', (e) => {
    if (!steerKeys.has(e.code) || (e.target.closest && e.target.closest('input, select, textarea'))) return;
    e.preventDefault();
    keys.add(e.code);
    fromKeys();
  });
  window.addEventListener('keyup', (e) => { if (keys.delete(e.code)) fromKeys(); });
  window.addEventListener('blur', () => { keys.clear(); fromKeys(); });
  // the joystick
  const touch = matchMedia('(pointer: coarse)').matches || new URLSearchParams(location.search).get('pad') === '1';
  if (touch) {
    const pad = document.createElement('div');
    pad.className = 'steer-pad';
    pad.title = 'Steer: up and down walk, left and right turn';
    pad.innerHTML = '<div class="steer-knob"></div>';
    document.body.appendChild(pad);
    const knob = pad.firstChild;
    let id = null;
    const set = (e) => {
      const b = pad.getBoundingClientRect(), r = b.width / 2;
      let dx = (e.clientX - b.left - r) / r, dy = (e.clientY - b.top - r) / r;
      const l = Math.hypot(dx, dy);
      if (l > 1) { dx /= l; dy /= l; }
      knob.style.transform = `translate(${dx * r * 0.6}px, ${dy * r * 0.6}px)`;
      target.vx = -dy * max.vx;
      target.wz = -dx * max.wz;
      target.vy = 0;
    };
    pad.addEventListener('pointerdown', (e) => { e.stopPropagation(); id = e.pointerId; pad.setPointerCapture(id); pad.classList.add('active'); set(e); });
    pad.addEventListener('pointermove', (e) => { if (e.pointerId === id) set(e); });
    const up = (e) => {
      if (e.pointerId !== id) return;
      id = null; pad.classList.remove('active'); knob.style.transform = '';
      target.vx = target.vy = target.wz = 0;
    };
    pad.addEventListener('pointerup', up);
    pad.addEventListener('pointercancel', up);
  }
  // the command, eased toward the target: update(dt) each frame
  return {
    command: cmd,
    update(dt) {
      let changed = false;
      for (const k of ['vx', 'vy', 'wz']) {
        const step = rate * dt * (k === 'wz' ? max.wz / max.vx : 1) * max.vx;
        const d = target[k] - cmd[k];
        const next = Math.abs(d) <= step ? target[k] : cmd[k] + Math.sign(d) * step;
        if (next !== cmd[k]) { cmd[k] = next; changed = true; }
      }
      if (changed && onChange) onChange(cmd);
      return cmd;
    },
    setLimits(m) { Object.assign(max, m); fromKeys(); },
  };
}
