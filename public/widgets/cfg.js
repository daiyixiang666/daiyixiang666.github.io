// Interactive widgets for "What CFG amplifies". Vanilla JS, no dependencies.
// Each <div class="cw" data-widget="NAME"> in the article is mounted by the matching function below.
// Everything is computed in closed form: the toy models are Gaussian mixtures, so scores,
// velocities and densities are exact and there is no trained network anywhere.

const ZH = (document.documentElement.lang || '').toLowerCase().startsWith('zh');
const L = (zh, en) => (ZH ? zh : en);
const COL = { blue: '#3852c4', ochre: '#b17624', teal: '#138579', red: '#b8433a', gray: '#667080', light: '#d8dee7', ink: '#23262c', muted: '#737984' };
const CLS = [COL.blue, COL.ochre, COL.teal];
const CLS_NAME = [L('蓝', 'blue'), L('橙', 'orange'), L('绿', 'green')];
const REDUCE = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------- DOM helpers ----------
function h(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k === 'class') n.className = v;
    else if (k === 'html') n.innerHTML = v;
    else if (k === 'style') n.style.cssText = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) n.append(c.nodeType ? c : document.createTextNode(String(c)));
  return n;
}

function slider({ label, min, max, step, value, fmt = (v) => v.toFixed(1), onInput }) {
  const input = h('input', { type: 'range', min, max, step, value, 'aria-label': label.replace(/<[^>]+>/g, '') });
  const out = h('output');
  const show = () => (out.textContent = fmt(+input.value));
  input.addEventListener('input', () => { show(); onInput(+input.value); });
  show();
  return { node: h('label', { class: 'cw-slider' }, h('span', { class: 'cw-label', html: label }), input, out), get: () => +input.value, set(v) { input.value = v; show(); } };
}

function segmented(label, options, value, onChange) {
  const wrap = h('div', { class: 'cw-seg', role: 'group', 'aria-label': label || undefined });
  if (label) wrap.append(h('span', { class: 'cw-seg-label' }, label));
  const btns = options.map((o) => {
    const b = h('button', { type: 'button', 'aria-pressed': String(o.value === value), html: o.label });
    if (o.color) b.style.setProperty('--chip', o.color);
    b.addEventListener('click', () => { btns.forEach((x) => x.setAttribute('aria-pressed', 'false')); b.setAttribute('aria-pressed', 'true'); onChange(o.value); });
    wrap.append(b);
    return b;
  });
  return wrap;
}

function checkbox(label, checked, onChange) {
  const input = h('input', { type: 'checkbox' });
  input.checked = checked;
  input.addEventListener('change', () => onChange(input.checked));
  return h('label', { class: 'cw-check' }, input, h('span', { html: label }));
}

function legend(items) {
  return h('div', { class: 'cw-legend' }, items.map(([style, color, text]) => h('span', {}, h('i', { class: style, style: style === 'dot' ? `background:${color}` : `border-color:${color}` }), h('span', { html: text }))));
}

// A canvas that tracks its CSS width; fit() returns a context scaled to CSS pixels.
function canvasBox(aspect) {
  const c = h('canvas');
  return {
    c,
    fit() {
      const w = c.clientWidth || 300, ht = Math.round(w * aspect);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(ht * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(ht * dpr); }
      c.style.height = ht + 'px';
      const ctx = c.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, w, h: ht };
    },
  };
}

function onResize(node, fn) {
  let last = 0;
  new ResizeObserver((es) => { const w = Math.round(es[0].contentRect.width); if (w && w !== last) { last = w; fn(); } }).observe(node);
}

function whenVisible(node, fn) {
  const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); fn(); } }, { threshold: 0.35 });
  io.observe(node);
}

function arrow(ctx, x0, y0, x1, y1, color, width = 2) {
  const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy);
  if (len < 0.5) return;
  const hl = Math.min(9, 0.35 * len + 3), ux = dx / len, uy = dy / len;
  ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - ux * hl * 0.6, y1 - uy * hl * 0.6); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - ux * hl - uy * hl * 0.45, y1 - uy * hl + ux * hl * 0.45); ctx.lineTo(x1 - ux * hl + uy * hl * 0.45, y1 - uy * hl - ux * hl * 0.45); ctx.closePath(); ctx.fill();
}

const hex2rgb = (hx) => [parseInt(hx.slice(1, 3), 16), parseInt(hx.slice(3, 5), 16), parseInt(hx.slice(5, 7), 16)];
const pct = (v) => (100 * v).toFixed(v < 0.001 ? 1 : v < 0.1 ? 1 : 0) + '%';

// ---------- 2D Gaussian-mixture model (exact) ----------
// Data: three classes; class 0 has two sub-modes, one far from the others and one near the middle.
// Interpolation x_t = (1 - t) x_0 + t ε, t = 1 is pure noise; velocity v = E[ε - x_0 | x_t].
const SIG = 0.28;
const COMPS = [
  { mu: [-1.2, 1.0], c: 0 },
  { mu: [-0.2, 0.22], c: 0 },
  { mu: [1.0, 0.55], c: 1 },
  { mu: [0.05, -1.05], c: 2 },
];
const NC = [0, 1, 2].map((c) => COMPS.filter((k) => k.c === c).length);
const VIEW = 2.4;

// cls = -1 means unconditional (classes equally likely). sig lets us model a blurrier "trained" network.
function stats(x, y, t, cls, sig = SIG) {
  const a = 1 - t, s2 = a * a * sig * sig + t * t;
  let mx = -Infinity;
  const lw = [], ks = [];
  for (const k of COMPS) {
    if (cls >= 0 && k.c !== cls) continue;
    const dx = x - a * k.mu[0], dy = y - a * k.mu[1];
    const prior = cls >= 0 ? 1 / NC[k.c] : 1 / (3 * NC[k.c]);
    const l = Math.log(prior) - (dx * dx + dy * dy) / (2 * s2) - Math.log(2 * Math.PI * s2);
    lw.push(l); ks.push(k); if (l > mx) mx = l;
  }
  let z = 0;
  for (const l of lw) z += Math.exp(l - mx);
  const logp = mx + Math.log(z);
  let Dx = 0, Dy = 0, Ex = 0, Ey = 0;
  const g = (a * sig * sig) / s2, e = t / s2;
  for (let i = 0; i < ks.length; i++) {
    const r = Math.exp(lw[i] - logp), m0 = a * ks[i].mu[0], m1 = a * ks[i].mu[1];
    Dx += r * (ks[i].mu[0] + g * (x - m0)); Dy += r * (ks[i].mu[1] + g * (y - m1));
    Ex += r * e * (x - m0); Ey += r * e * (y - m1);
  }
  return { Dx, Dy, Ex, Ey, vx: Ex - Dx, vy: Ey - Dy, logp, s2, a };
}
// Score from x_0- and ε-predictions: x_t = a x_0 + t ε  ⇒  ∇log p_t = -E[ε | x_t] / t.
const score = (s, t) => [-s.Ex / t, -s.Ey / t];

function rng(seed) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function gaussians(n, seed) {
  const r = rng(seed), out = new Float64Array(2 * n);
  for (let i = 0; i < 2 * n; i += 2) { const u = Math.max(r(), 1e-12), v = r(), R = Math.sqrt(-2 * Math.log(u)); out[i] = R * Math.cos(2 * Math.PI * v); out[i + 1] = R * Math.sin(2 * Math.PI * v); }
  return out;
}

const STEPS = 64;
function simulate(step, eps) {
  const n = eps.length / 2, traj = new Float32Array((STEPS + 1) * 2 * n), x = Float64Array.from(eps);
  traj.set(x, 0);
  for (let i = 0; i < STEPS; i++) {
    const t = 1 - i / STEPS, tn = 1 - (i + 1) / STEPS;
    for (let j = 0; j < n; j++) { const p = step(x[2 * j], x[2 * j + 1], t, tn, i); x[2 * j] = p[0]; x[2 * j + 1] = p[1]; }
    traj.set(x, (i + 1) * 2 * n);
  }
  return traj;
}

// Samplers. Each returns step(x, y, t, tn, i) -> [x', y'] going from noise level t to tn < t.
const euler = (x, y, t, tn, vx, vy) => [x - (t - tn) * vx, y - (t - tn) * vy];
function sampler(method, P) {
  const sg = P.sigma ?? SIG, c = P.cls;
  const cfgV = (x, y, t, w) => { const u = stats(x, y, t, -1, sg), k = stats(x, y, t, c, sg); return [u.vx + w * (k.vx - u.vx), u.vy + w * (k.vy - u.vy), u, k]; };
  switch (method) {
    case 'cond': return (x, y, t, tn) => { const k = stats(x, y, t, c, sg); return euler(x, y, t, tn, k.vx, k.vy); };
    case 'cfg': return (x, y, t, tn) => { const v = cfgV(x, y, t, P.w); return euler(x, y, t, tn, v[0], v[1]); };
    case 'interval': return (x, y, t, tn) => { const w = t >= P.lo && t <= P.hi ? P.w : 1; const v = cfgV(x, y, t, w); return euler(x, y, t, tn, v[0], v[1]); };
    case 'apg': return (x, y, t, tn) => {
      // APG works on the denoised (x_0) prediction: split Δ = D_c - D_u into the part parallel to D_c and the rest.
      const u = stats(x, y, t, -1, sg), k = stats(x, y, t, c, sg);
      const dx = k.Dx - u.Dx, dy = k.Dy - u.Dy, nn = k.Dx * k.Dx + k.Dy * k.Dy || 1e-9;
      const pr = (dx * k.Dx + dy * k.Dy) / nn, px = pr * k.Dx, py = pr * k.Dy;
      const Gx = k.Dx + (P.w - 1) * (dx - px + P.eta * px), Gy = k.Dy + (P.w - 1) * (dy - py + P.eta * py);
      return euler(x, y, t, tn, (x - Gx) / t, (y - Gy) / t);
    };
    case 'zero': return (x, y, t, tn, i) => {
      if (i < P.k) return [x, y]; // zero-init: skip the first k steps (velocity set to 0)
      const u = stats(x, y, t, -1, sg), k = stats(x, y, t, c, sg);
      const s = (k.vx * u.vx + k.vy * u.vy) / (u.vx * u.vx + u.vy * u.vy || 1e-9); // optimised scale: project v_c onto v_u
      const vx = s * u.vx + P.w * (k.vx - s * u.vx), vy = s * u.vy + P.w * (k.vy - s * u.vy);
      return euler(x, y, t, tn, vx, vy);
    };
    case 'renorm': return (x, y, t, tn) => {
      const v = cfgV(x, y, t, P.w), k = v[3];
      const r = Math.min(1, Math.max(P.rmin, Math.hypot(k.vx, k.vy) / (Math.hypot(v[0], v[1]) || 1e-9)));
      return euler(x, y, t, tn, v[0] * r, v[1] * r);
    };
    case 'auto': return (x, y, t, tn) => {
      const weak = stats(x, y, t, c, sg * P.weak), good = stats(x, y, t, c, sg);
      return euler(x, y, t, tn, weak.vx + P.w * (good.vx - weak.vx), weak.vy + P.w * (good.vy - weak.vy));
    };
    case 'cfgpp': return (x, y, t, tn) => {
      // CFG++: guided x_0 estimate, but renoise with the unconditional ε prediction.
      const u = stats(x, y, t, -1, sg), k = stats(x, y, t, c, sg);
      const Dx = u.Dx + P.lam * (k.Dx - u.Dx), Dy = u.Dy + P.lam * (k.Dy - u.Dy);
      return [(1 - tn) * Dx + tn * u.Ex, (1 - tn) * Dy + tn * u.Ey];
    };
  }
}

// Exact samples from the tilted density p_0(x) p_0(c|x)^w  ∝  p_0(x|c)^w p_0(x)^(1-w), via a fine grid.
function tiltedSamples(cls, w, n, seed) {
  const G = 150, d = (2 * VIEW) / G, lq = new Float64Array(G * G);
  let mx = -Infinity;
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
    const x = -VIEW + (j + 0.5) * d, y = -VIEW + (i + 0.5) * d;
    const v = w * stats(x, y, 0, cls).logp + (1 - w) * stats(x, y, 0, -1).logp;
    lq[i * G + j] = v; if (v > mx) mx = v;
  }
  const cdf = new Float64Array(G * G);
  let acc = 0;
  for (let q = 0; q < G * G; q++) { acc += Math.exp(lq[q] - mx); cdf[q] = acc; }
  const r = rng(seed), out = new Float32Array(2 * n);
  for (let s = 0; s < n; s++) {
    const u = r() * acc;
    let lo = 0, hi = G * G - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cdf[m] < u) lo = m + 1; else hi = m; }
    out[2 * s] = -VIEW + ((lo % G) + r()) * d; out[2 * s + 1] = -VIEW + (Math.floor(lo / G) + r()) * d;
  }
  return out;
}

// Summary numbers against the TRUE data: spill beyond 3σ of every target sub-mode, and the split between sub-modes.
function summary(pts, off, n, cls) {
  const ks = COMPS.filter((k) => k.c === cls);
  let out = 0;
  const cnt = ks.map(() => 0);
  for (let j = 0; j < n; j++) {
    const x = pts[off + 2 * j], y = pts[off + 2 * j + 1];
    let best = Infinity, bi = 0;
    ks.forEach((k, i) => { const dd = Math.hypot(x - k.mu[0], y - k.mu[1]); if (dd < best) { best = dd; bi = i; } });
    if (best > 3 * SIG) out++;
    cnt[bi]++;
  }
  return { out: out / n, split: cnt.map((v) => v / n) };
}
function summaryHTML(s) {
  let txt = L('超出真实分布 3σ：', 'Beyond 3σ of the data: ') + `<b>${pct(s.out)}</b>`;
  if (s.split.length === 2) txt += L('　·　远/近子模式：', ' · far / near sub-mode: ') + `<b>${Math.round(100 * s.split[0])} : ${Math.round(100 * s.split[1])}</b>`;
  return txt;
}

// Drawing in world coordinates [-VIEW, VIEW]^2.
function sceneMap(S) { return { X: (x) => ((x + VIEW) / (2 * VIEW)) * S, Y: (y) => ((VIEW - y) / (2 * VIEW)) * S, k: S / (2 * VIEW) }; }
function drawRings(ctx, S, cls) {
  const m = sceneMap(S);
  for (const k of COMPS) {
    const on = k.c === cls;
    ctx.strokeStyle = CLS[k.c]; ctx.globalAlpha = on ? 0.75 : 0.4; ctx.lineWidth = on ? 1.4 : 1;
    ctx.setLineDash(on ? [] : [3, 3]);
    for (const r of [1, 2]) { ctx.beginPath(); ctx.arc(m.X(k.mu[0]), m.Y(k.mu[1]), r * SIG * m.k, 0, 2 * Math.PI); ctx.stroke(); }
  }
  ctx.setLineDash([]); ctx.globalAlpha = 1;
}
function drawDots(ctx, S, pts, off, n, color, alpha = 0.5) {
  const m = sceneMap(S);
  ctx.fillStyle = color; ctx.globalAlpha = alpha;
  for (let j = 0; j < n; j++) { ctx.beginPath(); ctx.arc(m.X(pts[off + 2 * j]), m.Y(pts[off + 2 * j + 1]), 1.7, 0, 2 * Math.PI); ctx.fill(); }
  ctx.globalAlpha = 1;
}
function drawTrails(ctx, S, traj, n, frame, count, color) {
  const m = sceneMap(S);
  ctx.strokeStyle = color; ctx.globalAlpha = 0.16; ctx.lineWidth = 1;
  for (let j = 0; j < count; j++) {
    ctx.beginPath();
    for (let f = 0; f <= frame; f++) { const o = f * 2 * n + 2 * j; f ? ctx.lineTo(m.X(traj[o]), m.Y(traj[o + 1])) : ctx.moveTo(m.X(traj[o]), m.Y(traj[o + 1])); }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}
function tLabel(ctx, S, text) { ctx.font = '11px ' + getComputedStyle(document.body).getPropertyValue('--sans'); ctx.fillStyle = COL.muted; ctx.fillText(text, 8, S - 8); }

// Shared animation driver: plays frames 0..STEPS once.
function player(draw) {
  let raf = 0;
  return {
    play() { cancelAnimationFrame(raf); if (REDUCE) return draw(STEPS); const t0 = performance.now(), dur = 1700; const tick = (now) => { const f = Math.min(STEPS, Math.floor(((now - t0) / dur) * STEPS)); draw(f); if (f < STEPS) raf = requestAnimationFrame(tick); }; raf = requestAnimationFrame(tick); },
    stop() { cancelAnimationFrame(raf); },
  };
}

function panel(title) {
  const cv = canvasBox(1), ttl = h('div', { class: 'cw-ptitle', html: title }), met = h('div', { class: 'cw-metrics' });
  return { node: h('div', { class: 'cw-panel' }, ttl, cv.c, met), cv, ttl, met };
}

// ======================================================================
// 1. Three candidates: original conditional vs powered conditional vs CFG
// ======================================================================
function widgetBars(root) {
  const px = [0.8, 0.15, 0.05], pc = [0.05, 0.3, 0.9];
  const names = [L('A　普通的猫', 'A  ordinary cat'), L('B　红色的猫', 'B  red cat'), L('C　坐在月球上的红猫', 'C  red cat on the moon')];
  const cols = [
    { title: L('原始条件分布', 'Original conditional'), sub: 'p(x|c)', color: COL.gray },
    { title: L('直接指数放大', 'Power the conditional'), sub: 'p(x|c)<sup>w</sup>', color: COL.ochre },
    { title: 'CFG', sub: 'p(x)·p(c|x)<sup>w</sup>', color: COL.blue },
  ];
  const grid = h('div', { class: 'cw-bars' }, h('div'), cols.map((c) => h('div', { class: 'hd', html: `${c.title}<small>${c.sub}</small>` })));
  const cells = [];
  names.forEach((nm, i) => {
    grid.append(h('div', { class: 'nm', html: `${nm}<small>p(x)=${px[i].toFixed(2)} · p(c|x)=${pc[i].toFixed(2)}</small>` }));
    cells.push(cols.map((c) => { const fill = h('span', { style: `background:${c.color};opacity:.28` }), b = h('b'); grid.append(h('div', { class: 'cw-bar' }, fill, b)); return { fill, b }; }));
  });
  // normalise from log-weights (stable for large w)
  const soft = (lg) => { const m = Math.max(...lg), e = lg.map((v) => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map((v) => v / z); };
  const update = (w) => {
    const lp = px.map(Math.log), lc = pc.map(Math.log);
    const cols3 = [soft(lp.map((v, i) => v + lc[i])), soft(lp.map((v, i) => w * (v + lc[i]))), soft(lp.map((v, i) => v + w * lc[i]))];
    cols3.forEach((col, j) => { const mx = Math.max(...col); col.forEach((v, i) => { const c = cells[i][j]; c.fill.style.width = (100 * v).toFixed(2) + '%'; c.fill.style.opacity = v === mx ? '.55' : '.28'; c.b.textContent = (100 * v).toFixed(1) + '%'; }); });
  };
  const s = slider({ label: L('guidance 强度 w', 'Guidance scale w'), min: 0, max: 10, step: 0.1, value: 4, onInput: update });
  root.append(h('div', { class: 'cw-controls' }, s.node), grid, h('div', { class: 'cw-note', html: L('w = 1 时三列相同；w = 0 时，直接放大退化为均匀分布，CFG 退化为 p(x)。', 'At w = 1 all three columns agree. At w = 0 the powered conditional becomes uniform and CFG becomes p(x).') }));
  update(4);
}

// ======================================================================
// 2. One-dimensional tilt: where does the CFG density put its mass?
// ======================================================================
function widgetTilt1D(root) {
  const MU = 0.75, X0 = -4, X1 = 5, N = 600, xs = Array.from({ length: N }, (_, i) => X0 + ((X1 - X0) * i) / (N - 1)), dx = (X1 - X0) / (N - 1);
  const lN = (x, m) => -0.5 * (x - m) ** 2 - 0.5 * Math.log(2 * Math.PI);
  const lpc = xs.map((x) => lN(x, MU)), lpu = xs.map((x) => Math.log(0.5 * Math.exp(lN(x, -MU)) + 0.5 * Math.exp(lN(x, MU))));
  const dens = (lg) => { const m = Math.max(...lg); const p = lg.map((v) => Math.exp(v - m)); const z = p.reduce((a, b) => a + b, 0) * dx; return p.map((v) => v / z); };
  const pU = dens(lpu), pC = dens(lpc);
  let w = 4, showTemp = true;
  const cv = canvasBox(0.42), read = h('div', { class: 'cw-note' });
  const draw = () => {
    const { ctx, w: W, h: H } = cv.fit();
    const tilt = dens(lpc.map((v, i) => w * v + (1 - w) * lpu[i])), temp = dens(lpc.map((v) => w * v));
    const curves = [pU, pC, tilt].concat(showTemp ? [temp] : []);
    const ymax = Math.max(...curves.map((c) => Math.max(...c))) * 1.1;
    const pad = { l: 10, r: 10, t: 12, b: 24 }, X = (x) => pad.l + ((x - X0) / (X1 - X0)) * (W - pad.l - pad.r), Y = (y) => H - pad.b - (y / ymax) * (H - pad.t - pad.b);
    ctx.clearRect(0, 0, W, H);
    ctx.font = '11px ' + getComputedStyle(document.body).getPropertyValue('--sans');
    ctx.strokeStyle = COL.light; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad.l, Y(0)); ctx.lineTo(W - pad.r, Y(0)); ctx.stroke();
    ctx.fillStyle = COL.muted; ctx.textAlign = 'center';
    for (let k = Math.ceil(X0); k <= X1; k++) { ctx.fillRect(X(k) - 0.5, Y(0), 1, 4); ctx.fillText(k, X(k), H - 6); }
    const line = (p, color, width, dash = []) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); p.forEach((v, i) => (i ? ctx.lineTo(X(xs[i]), Y(v)) : ctx.moveTo(X(xs[i]), Y(v)))); ctx.stroke(); ctx.setLineDash([]); };
    ctx.fillStyle = COL.blue; ctx.globalAlpha = 0.13; ctx.beginPath(); ctx.moveTo(X(X0), Y(0)); tilt.forEach((v, i) => ctx.lineTo(X(xs[i]), Y(v))); ctx.lineTo(X(X1), Y(0)); ctx.fill(); ctx.globalAlpha = 1;
    line(pU, COL.gray, 1.5); line(pC, COL.gray, 1.5, [5, 4]);
    if (showTemp) line(temp, COL.ochre, 1.8);
    line(tilt, COL.blue, 2.2);
    const am = (p) => xs[p.indexOf(Math.max(...p))];
    const pk = am(tilt), mean = tilt.reduce((a, v, i) => a + v * xs[i], 0) * dx, left = tilt.reduce((a, v, i) => a + (xs[i] < 0 ? v : 0), 0) * dx;
    ctx.strokeStyle = COL.blue; ctx.globalAlpha = 0.5; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(X(pk), Y(0)); ctx.lineTo(X(pk), pad.t); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    read.innerHTML = L(`p(x|c) 的峰在 <b>x = ${MU.toFixed(2)}</b>；CFG 分布的峰在 <b>x = ${pk.toFixed(2)}</b>，均值 <b>${mean.toFixed(2)}</b>，落在 x &lt; 0 一侧的质量 <b>${pct(left)}</b>（p(x|c) 是 ${pct(0.2266)}）。`, `p(x|c) peaks at <b>x = ${MU.toFixed(2)}</b>; the CFG density peaks at <b>x = ${pk.toFixed(2)}</b> with mean <b>${mean.toFixed(2)}</b>, and puts <b>${pct(left)}</b> of its mass at x &lt; 0 (p(x|c): ${pct(0.2266)}).`);
  };
  const s = slider({ label: L('guidance 强度 w', 'Guidance scale w'), min: 0, max: 10, step: 0.1, value: w, onInput: (v) => { w = v; draw(); } });
  root.append(
    h('div', { class: 'cw-controls' }, s.node, checkbox(L('显示直接指数放大 p(x|c)<sup>w</sup>', 'Show powered conditional p(x|c)<sup>w</sup>'), showTemp, (v) => { showTemp = v; draw(); })),
    cv.c,
    legend([['', COL.gray, L('p(x)：两类各占一半', 'p(x): two classes, half each')], ['dash', COL.gray, 'p(x|c)'], ['', COL.blue, L('CFG：p(x|c)<sup>w</sup> / p(x)<sup>w−1</sup>', 'CFG: p(x|c)<sup>w</sup> / p(x)<sup>w−1</sup>')], ['', COL.ochre, 'p(x|c)<sup>w</sup>']]),
    read,
  );
  onResize(root, draw);
}

// ======================================================================
// 3. Score field: the three arrows at a point, and the implicit classifier
// ======================================================================
function widgetField(root) {
  const mode = root.dataset.mode || 'geometry';
  let t = +(root.dataset.t || (mode === 'geometry' ? 0.35 : 0.5)), w = 3, cls = 0, P = [-0.55, -0.1];
  const cv = canvasBox(1), read = h('div', { class: 'cw-note' });
  const off = document.createElement('canvas'), R = 96; off.width = off.height = R;
  const draw = () => {
    const { ctx, w: S } = cv.fit(), m = sceneMap(S);
    // heat map of p_t(c | x)
    const oc = off.getContext('2d'), img = oc.createImageData(R, R), rgb = hex2rgb(CLS[cls]);
    for (let i = 0; i < R; i++) for (let j = 0; j < R; j++) {
      const x = -VIEW + ((j + 0.5) / R) * 2 * VIEW, y = VIEW - ((i + 0.5) / R) * 2 * VIEW;
      const p = Math.exp(stats(x, y, t, cls).logp + Math.log(1 / 3) - stats(x, y, t, -1).logp), q = 4 * (i * R + j);
      img.data[q] = rgb[0]; img.data[q + 1] = rgb[1]; img.data[q + 2] = rgb[2]; img.data[q + 3] = Math.round(255 * 0.42 * p);
    }
    oc.putImageData(img, 0, 0);
    ctx.clearRect(0, 0, S, S); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, S, S);
    drawRings(ctx, S, cls);
    // arrows are σ_t²·score: the step that points to the denoised mean, in data units
    const vec = (x, y) => { const u = stats(x, y, t, -1), k = stats(x, y, t, cls), su = score(u, t), sk = score(k, t); return { u: [su[0] * u.s2, su[1] * u.s2], c: [sk[0] * k.s2, sk[1] * k.s2] }; };
    if (mode === 'classifier') {
      const G = 9;
      for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
        const x = -VIEW + ((j + 0.5) / G) * 2 * VIEW, y = -VIEW + ((i + 0.5) / G) * 2 * VIEW, v = vec(x, y);
        arrow(ctx, m.X(x), m.Y(y), m.X(x + v.c[0] - v.u[0]), m.Y(y + v.c[1] - v.u[1]), COL.red, 1.4);
      }
      let tot = 0, cnt = 0;
      for (let i = 0; i < 25; i++) for (let j = 0; j < 25; j++) { const x = -2 + (4 * j) / 24, y = -2 + (4 * i) / 24, v = vec(x, y); tot += Math.hypot(v.c[0] - v.u[0], v.c[1] - v.u[1]); cnt++; }
      const pr = (x, y) => Math.exp(stats(x, y, t, cls).logp + Math.log(1 / 3) - stats(x, y, t, -1).logp);
      read.innerHTML = L(`在 [−2, 2]² 上，guidance 方向的平均长度 σ<sub>t</sub>²‖∇log p<sub>t</sub>(c|x)‖ = <b>${(tot / cnt).toFixed(3)}</b>；类中心处 p<sub>t</sub>(c|x) = <b>${pr(COMPS[0].mu[0] * (1 - t), COMPS[0].mu[1] * (1 - t)).toFixed(2)}</b>（先验是 0.33）。`, `Average guidance length over [−2, 2]²: σ<sub>t</sub>²‖∇log p<sub>t</sub>(c|x)‖ = <b>${(tot / cnt).toFixed(3)}</b>; p<sub>t</sub>(c|x) at a class centre = <b>${pr(COMPS[0].mu[0] * (1 - t), COMPS[0].mu[1] * (1 - t)).toFixed(2)}</b> (prior 0.33).`);
    } else {
      const v = vec(P[0], P[1]), g = [v.u[0] + w * (v.c[0] - v.u[0]), v.u[1] + w * (v.c[1] - v.u[1])];
      const px = m.X(P[0]), py = m.Y(P[1]);
      ctx.strokeStyle = COL.muted; ctx.globalAlpha = 0.55; ctx.setLineDash([4, 4]); ctx.lineWidth = 1; ctx.beginPath();
      ctx.moveTo(m.X(P[0] + v.u[0]), m.Y(P[1] + v.u[1])); ctx.lineTo(m.X(P[0] + v.u[0] + 8 * (v.c[0] - v.u[0])), m.Y(P[1] + v.u[1] + 8 * (v.c[1] - v.u[1]))); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      for (let k = 0; k <= 8; k++) { ctx.fillStyle = COL.muted; ctx.beginPath(); ctx.arc(m.X(P[0] + v.u[0] + k * (v.c[0] - v.u[0])), m.Y(P[1] + v.u[1] + k * (v.c[1] - v.u[1])), k <= 1 ? 2.6 : 1.6, 0, 2 * Math.PI); ctx.fill(); }
      arrow(ctx, px, py, m.X(P[0] + v.u[0]), m.Y(P[1] + v.u[1]), COL.gray, 2);
      arrow(ctx, px, py, m.X(P[0] + v.c[0]), m.Y(P[1] + v.c[1]), CLS[cls], 2.2);
      arrow(ctx, px, py, m.X(P[0] + g[0]), m.Y(P[1] + g[1]), COL.red, 2.6);
      ctx.fillStyle = '#fff'; ctx.strokeStyle = COL.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      const pr = Math.exp(stats(P[0], P[1], t, cls).logp + Math.log(1 / 3) - stats(P[0], P[1], t, -1).logp);
      read.innerHTML = L(`拖动白点。此处 p<sub>t</sub>(c|x) = <b>${pr.toFixed(2)}</b>，guidance 方向长度 σ<sub>t</sub>²‖s<sub>c</sub> − s<sub>u</sub>‖ = <b>${Math.hypot(v.c[0] - v.u[0], v.c[1] - v.u[1]).toFixed(3)}</b>。虚线上的点依次是 w = 0, 1, 2, …, 8。`, `Drag the white dot. Here p<sub>t</sub>(c|x) = <b>${pr.toFixed(2)}</b> and σ<sub>t</sub>²‖s<sub>c</sub> − s<sub>u</sub>‖ = <b>${Math.hypot(v.c[0] - v.u[0], v.c[1] - v.u[1]).toFixed(3)}</b>. Dots on the dashed line mark w = 0, 1, 2, …, 8.`);
    }
    tLabel(ctx, S, `t = ${t.toFixed(2)}`);
  };
  const controls = h('div', { class: 'cw-controls' });
  controls.append(slider({ label: L('噪声水平 t', 'Noise level t'), min: 0.02, max: 0.98, step: 0.01, value: t, fmt: (v) => v.toFixed(2), onInput: (v) => { t = v; draw(); } }).node);
  if (mode === 'geometry') controls.append(slider({ label: 'w', min: 0, max: 8, step: 0.1, value: w, onInput: (v) => { w = v; draw(); } }).node);
  controls.append(segmented(L('目标类', 'Target class'), [0, 1, 2].map((c) => ({ value: c, label: CLS_NAME[c], color: CLS[c] })), cls, (v) => { cls = v; draw(); }));
  root.append(controls, h('div', { style: 'max-width:440px;margin:0 auto' }, cv.c));
  root.append(mode === 'geometry'
    ? legend([['', COL.gray, L('无条件 s<sub>u</sub>', 'unconditional s<sub>u</sub>')], ['', COL.blue, L('条件 s<sub>c</sub>', 'conditional s<sub>c</sub>')], ['', COL.red, 'CFG: s<sub>u</sub> + w(s<sub>c</sub> − s<sub>u</sub>)'], ['dot', COL.blue, L('底色：p<sub>t</sub>(c|x)', 'shading: p<sub>t</sub>(c|x)')]])
    : legend([['', COL.red, L('隐式分类器梯度 s<sub>c</sub> − s<sub>u</sub>', 'implicit-classifier gradient s<sub>c</sub> − s<sub>u</sub>')], ['dot', COL.blue, L('底色：p<sub>t</sub>(c|x)', 'shading: p<sub>t</sub>(c|x)')]]));
  root.append(read);
  if (mode === 'geometry') {
    cv.c.style.touchAction = 'none'; cv.c.style.cursor = 'grab';
    let drag = false;
    const at = (e) => { const r = cv.c.getBoundingClientRect(); P = [-VIEW + ((e.clientX - r.left) / r.width) * 2 * VIEW, VIEW - ((e.clientY - r.top) / r.height) * 2 * VIEW]; draw(); };
    cv.c.addEventListener('pointerdown', (e) => { drag = true; cv.c.setPointerCapture(e.pointerId); at(e); });
    cv.c.addEventListener('pointermove', (e) => drag && at(e));
    cv.c.addEventListener('pointerup', () => (drag = false));
  }
  onResize(root, draw);
}

// ======================================================================
// 4. Particles: what CFG actually samples vs the tilted density it is supposed to target
// ======================================================================
function widgetParticles(root) {
  const N = 600, TR = 70;
  let w = 4, cls = 0, seed = 1, eps = gaussians(N, seed), traj = null, tilt = null, frame = STEPS;
  const A = panel(''), B = panel(L('目标分布 p(x)·p(c|x)<sup>w</sup> 的精确样本', 'Exact samples of p(x)·p(c|x)<sup>w</sup>'));
  const compute = () => { traj = simulate(sampler('cfg', { w, cls }), eps); tilt = tiltedSamples(cls, w, N, seed + 99); A.ttl.innerHTML = L(`CFG 实际采样（w = ${w.toFixed(1)}）`, `What CFG samples (w = ${w.toFixed(1)})`); B.ttl.innerHTML = L(`目标分布 p(x)·p(c|x)<sup>${w.toFixed(1)}</sup> 的精确样本`, `Exact samples of p(x)·p(c|x)<sup>${w.toFixed(1)}</sup>`); A.met.innerHTML = summaryHTML(summary(traj, STEPS * 2 * N, N, cls)); B.met.innerHTML = summaryHTML(summary(tilt, 0, N, cls)); };
  const draw = (f = frame) => {
    frame = f;
    { const { ctx, w: S } = A.cv.fit(); ctx.clearRect(0, 0, S, S); drawRings(ctx, S, cls); drawTrails(ctx, S, traj, N, f, TR, CLS[cls]); drawDots(ctx, S, traj, f * 2 * N, N, CLS[cls], 0.5); tLabel(ctx, S, `t = ${(1 - f / STEPS).toFixed(2)}`); }
    { const { ctx, w: S } = B.cv.fit(); ctx.clearRect(0, 0, S, S); drawRings(ctx, S, cls); drawDots(ctx, S, tilt, 0, N, CLS[cls], 0.5); }
  };
  const pl = player(draw);
  const s = slider({ label: L('guidance 强度 w', 'Guidance scale w'), min: 1, max: 10, step: 0.5, value: w, onInput: (v) => { w = v; compute(); pl.stop(); draw(STEPS); } });
  root.append(
    h('div', { class: 'cw-controls' }, s.node,
      segmented(L('目标类', 'Target class'), [0, 1, 2].map((c) => ({ value: c, label: CLS_NAME[c], color: CLS[c] })), cls, (v) => { cls = v; compute(); pl.play(); }),
      h('button', { type: 'button', class: 'cw-btn', onclick: () => { seed++; eps = gaussians(N, seed); compute(); pl.play(); } }, L('重新采样 ↻', 'Resample ↻'))),
    h('div', { class: 'cw-panels' }, A.node, B.node),
    legend([['', COL.blue, L('实线圈：目标类的 1σ、2σ 范围', 'solid rings: 1σ and 2σ of the target class')], ['dash', COL.ochre, L('虚线圈：其他类', 'dashed rings: other classes')]]),
  );
  compute();
  onResize(root, () => draw());
  whenVisible(root, () => pl.play());
}

// ======================================================================
// 5. Fixes: plain CFG vs one modified sampler, same noise
// ======================================================================
function widgetFixes(root) {
  const N = 500, TR = 50, cls = 0, SG = SIG * 1.3; // the "trained" model is slightly blurrier than the data
  let w = 4, seed = 7, eps = gaussians(N, seed), method = root.dataset.method || 'interval', frame = STEPS;
  const prm = { lo: 0.2, hi: 0.8, eta: 0, k: 2, rmin: 0, weak: 2, lam: 0.1 };
  const METHODS = [
    { value: 'interval', label: 'Interval', desc: L('只在 t ∈ [t<sub>lo</sub>, t<sub>hi</sub>] 内用 w，其余步数退回条件采样（相当于 w = 1）。', 'Use w only for t ∈ [t<sub>lo</sub>, t<sub>hi</sub>]; elsewhere fall back to conditional sampling (w = 1).'), ctl: () => [slider({ label: 't<sub>lo</sub>', min: 0, max: 1, step: 0.05, value: prm.lo, fmt: (v) => v.toFixed(2), onInput: (v) => { prm.lo = v; rerun(); } }), slider({ label: 't<sub>hi</sub>', min: 0, max: 1, step: 0.05, value: prm.hi, fmt: (v) => v.toFixed(2), onInput: (v) => { prm.hi = v; rerun(); } })] },
    { value: 'apg', label: 'APG', desc: L('把 D<sub>c</sub> − D<sub>u</sub> 拆成平行于 D<sub>c</sub> 的分量和正交分量，平行分量乘以 η。', 'Split D<sub>c</sub> − D<sub>u</sub> into the part parallel to D<sub>c</sub> and the orthogonal rest; scale the parallel part by η.'), ctl: () => [slider({ label: 'η', min: 0, max: 1, step: 0.05, value: prm.eta, fmt: (v) => v.toFixed(2), onInput: (v) => { prm.eta = v; rerun(); } })] },
    { value: 'zero', label: 'CFG-Zero*', desc: L('先把 v<sub>u</sub> 乘以最优缩放 s* = ⟨v<sub>c</sub>, v<sub>u</sub>⟩ / ‖v<sub>u</sub>‖²，再做外推；并把最初 k 步的速度置零。', 'Rescale v<sub>u</sub> by s* = ⟨v<sub>c</sub>, v<sub>u</sub>⟩ / ‖v<sub>u</sub>‖² before extrapolating, and zero the velocity for the first k steps.'), ctl: () => [slider({ label: L('置零步数 k', 'zeroed steps k'), min: 0, max: 12, step: 1, value: prm.k, fmt: (v) => String(v), onInput: (v) => { prm.k = v; rerun(); } })] },
    { value: 'renorm', label: 'Renorm', desc: L('把 CFG 速度的模长压回 ‖v<sub>c</sub>‖，缩放系数夹在 [min, 1]（BAGEL 的 global renorm）。', 'Shrink the CFG velocity back to ‖v<sub>c</sub>‖, with the factor clipped to [min, 1] (BAGEL’s global renorm).'), ctl: () => [slider({ label: 'min', min: 0, max: 1, step: 0.05, value: prm.rmin, fmt: (v) => v.toFixed(2), onInput: (v) => { prm.rmin = v; rerun(); } })] },
    { value: 'auto', label: 'Autoguidance', desc: L('基线换成同一条件下更模糊的"弱模型"（σ 放大若干倍），而不是无条件模型。', 'Replace the unconditional baseline with a blurrier "weak model" under the same condition (σ multiplied by a factor).'), ctl: () => [slider({ label: L('弱模型 σ 倍数', 'weak-model σ ×'), min: 1.1, max: 3, step: 0.1, value: prm.weak, onInput: (v) => { prm.weak = v; rerun(); } })] },
    { value: 'cfgpp', label: 'CFG++', desc: L('用 guided 的 x̂<sub>0</sub>，但重新加噪时用无条件的 ε̂<sub>u</sub>；λ 不受下方 w 影响；它的等效强度随步数变化，这里是 64 步。', 'Use the guided x̂<sub>0</sub> but renoise with the unconditional ε̂<sub>u</sub>; λ ignores w below; its effective strength depends on the step count (64 here).'), ctl: () => [slider({ label: 'λ', min: 0, max: 0.5, step: 0.01, value: prm.lam, fmt: (v) => v.toFixed(2), onInput: (v) => { prm.lam = v; rerun(); } })] },
  ];
  const A = panel(''), B = panel(''), params = h('div', { class: 'cw-params' }), note = h('div', { class: 'cw-note' });
  let tA, tB;
  const compute = () => {
    tA = simulate(sampler('cfg', { w, cls, sigma: SG }), eps);
    tB = simulate(sampler(method, { w, cls, sigma: SG, ...prm }), eps);
    const M = METHODS.find((m) => m.value === method);
    A.ttl.innerHTML = L(`标准 CFG <small>w = ${w.toFixed(1)}</small>`, `Plain CFG <small>w = ${w.toFixed(1)}</small>`);
    B.ttl.innerHTML = `${M.label} <small>${method === 'cfgpp' ? 'λ = ' + prm.lam.toFixed(2) : 'w = ' + w.toFixed(1)}</small>`;
    A.met.innerHTML = summaryHTML(summary(tA, STEPS * 2 * N, N, cls)); B.met.innerHTML = summaryHTML(summary(tB, STEPS * 2 * N, N, cls));
  };
  const draw = (f = frame) => {
    frame = f;
    for (const [P, tr] of [[A, tA], [B, tB]]) { const { ctx, w: S } = P.cv.fit(); ctx.clearRect(0, 0, S, S); drawRings(ctx, S, cls); drawTrails(ctx, S, tr, N, f, TR, CLS[cls]); drawDots(ctx, S, tr, f * 2 * N, N, CLS[cls], 0.5); tLabel(ctx, S, `t = ${(1 - f / STEPS).toFixed(2)}`); }
  };
  const pl = player(draw);
  const rerun = () => { compute(); pl.stop(); draw(STEPS); };
  const setMethod = (m) => { method = m; const M = METHODS.find((x) => x.value === m); params.replaceChildren(...M.ctl().map((s) => s.node), h('p', { class: 'cw-desc', html: M.desc })); compute(); pl.play(); };
  const ref = () => { const s0 = summary(simulate(sampler('cond', { cls, sigma: SG }), eps), STEPS * 2 * N, N, cls); note.innerHTML = L(`参考：不加 guidance（w = 1）时，${summaryHTML(s0)}。真实数据约为 1% 和 50 : 50。`, `Reference without guidance (w = 1): ${summaryHTML(s0)}. The data itself gives about 1% and 50 : 50.`); };
  root.append(
    h('div', { class: 'cw-controls' }, segmented(L('方法', 'Method'), METHODS.map((m) => ({ value: m.value, label: m.label })), method, setMethod)),
    params,
    h('div', { class: 'cw-controls' }, slider({ label: L('guidance 强度 w', 'Guidance scale w'), min: 1, max: 8, step: 0.5, value: w, onInput: (v) => { w = v; rerun(); } }).node, h('button', { type: 'button', class: 'cw-btn', onclick: () => { seed++; eps = gaussians(N, seed); ref(); compute(); pl.play(); } }, L('重新采样 ↻', 'Resample ↻'))),
    h('div', { class: 'cw-panels' }, A.node, B.node),
    note,
  );
  const M0 = METHODS.find((x) => x.value === method);
  params.replaceChildren(...M0.ctl().map((s) => s.node), h('p', { class: 'cw-desc', html: M0.desc }));
  ref(); compute();
  onResize(root, () => draw());
  whenVisible(root, () => pl.play());
}

// ======================================================================
// 6. Two conditions: BAGEL's nested CFG vs InstructPix2Pix's additive CFG
// ======================================================================
function widgetMulti(root) {
  let wT = 4, wI = 1.5, code = false;
  const card = (title, sub) => { const coef = h('div', { class: 'cw-coef' }), exp = h('div', { class: 'cw-exp' }), cnt = h('div', { class: 'cw-cnt' }); return { node: h('div', { class: 'cw-card' }, h('h4', {}, title), h('div', { class: 'sub', html: sub }), coef, exp, cnt), coef, exp, cnt }; };
  const nested = card(L('BAGEL：嵌套', 'BAGEL: nested'), "v' = v<sub>I</sub> + w<sub>T</sub>(v<sub>TI</sub> − v<sub>I</sub>);  v'' = v<sub>T</sub> + w<sub>I</sub>(v' − v<sub>T</sub>)");
  const add = card(L('InstructPix2Pix：加性', 'InstructPix2Pix: additive'), 'v<sub>∅</sub> + s<sub>I</sub>(v<sub>I</sub> − v<sub>∅</sub>) + s<sub>T</sub>(v<sub>TI</sub> − v<sub>I</sub>)');
  const MAX = 8;
  const rows = (c, list) => c.coef.replaceChildren(...list.flatMap(([name, val, skipped]) => {
    const wd = Math.min(50, (Math.abs(val) / MAX) * 50), sp = h('span', { style: `background:${val >= 0 ? COL.blue : COL.red};opacity:${skipped ? 0.15 : 0.6};${val >= 0 ? `left:50%;width:${wd}%` : `right:50%;width:${wd}%`}` });
    return [h('span', { html: name, class: skipped ? 'skip' : '' }), h('div', { class: 'track' }, sp), h('span', { class: 'v' + (skipped ? ' skip' : '') }, (val >= 0 ? '+' : '') + val.toFixed(2))];
  }));
  const sup = (v) => `<sup class="${v < 0 ? 'neg' : ''}">${v.toFixed(2)}</sup>`;
  const update = () => {
    // In BAGEL's code the image step sits inside `if cfg_text_scale > 1.0`, so it never runs without text guidance.
    const skipT = code && !(wT > 1), skipI = code && (skipT || !(wI > 1));
    const eT = skipT ? 1 : wT, eI = skipI ? 1 : wI;
    rows(nested, [['v<sub>T</sub>', 1 - eI, skipI], ['v<sub>I</sub>', eI * (1 - eT), skipT], ['v<sub>TI</sub>', eI * eT, false]]);
    nested.exp.innerHTML = `<span class="lbl">${L('等价的目标密度', 'Equivalent target density')}</span>p(x) · p(I|x)${sup(eI)} · p(T|x,I)${sup(eI * eT)} · p(T|x)${sup(1 - eI)}`;
    nested.cnt.textContent = L(`每步 forward 次数：${1 + (skipT ? 0 : 1) + (skipI ? 0 : 1)}`, `Forward passes per step: ${1 + (skipT ? 0 : 1) + (skipI ? 0 : 1)}`) + (skipT ? L('（w_T ≤ 1：两层都不执行）', ' (w_T ≤ 1: neither step runs)') : skipI ? L('（w_I ≤ 1：图像层被跳过）', ' (w_I ≤ 1: image step skipped)') : '');
    rows(add, [['v<sub>∅</sub>', 1 - wI, false], ['v<sub>I</sub>', wI - wT, false], ['v<sub>TI</sub>', wT, false]]);
    add.exp.innerHTML = `<span class="lbl">${L('等价的目标密度', 'Equivalent target density')}</span>p(x) · p(I|x)${sup(wI)} · p(T|x,I)${sup(wT)}`;
    add.cnt.textContent = L('每步 forward 次数：3', 'Forward passes per step: 3');
  };
  root.append(
    h('div', { class: 'cw-controls' },
      slider({ label: L('文字 w<sub>T</sub> / s<sub>T</sub>', 'text w<sub>T</sub> / s<sub>T</sub>'), min: 0, max: 8, step: 0.1, value: wT, onInput: (v) => { wT = v; update(); } }).node,
      slider({ label: L('图像 w<sub>I</sub> / s<sub>I</sub>', 'image w<sub>I</sub> / s<sub>I</sub>'), min: 0, max: 4, step: 0.1, value: wI, onInput: (v) => { wI = v; update(); } }).node,
      checkbox(L('按 BAGEL 代码执行（只在 scale &gt; 1 时执行该层）', 'Follow BAGEL’s code (a step runs only when its scale &gt; 1)'), code, (v) => { code = v; update(); })),
    h('div', { class: 'cw-cards' }, nested.node, add.node),
    h('div', { class: 'cw-note', html: L('v<sub>T</sub>：只给文字；v<sub>I</sub>：只给图像；v<sub>TI</sub>：两者都给；v<sub>∅</sub>：都不给。三个系数之和恒为 1。', 'v<sub>T</sub>: text only; v<sub>I</sub>: image only; v<sub>TI</sub>: both; v<sub>∅</sub>: neither. The coefficients always sum to 1.') }),
  );
  update();
}

const WIDGETS = { bars: widgetBars, tilt1d: widgetTilt1D, field: widgetField, particles: widgetParticles, fixes: widgetFixes, multi: widgetMulti };
for (const node of document.querySelectorAll('.cw[data-widget]')) {
  const fn = WIDGETS[node.dataset.widget];
  if (!fn) continue;
  node.replaceChildren();
  try { fn(node); } catch (e) { console.error('widget', node.dataset.widget, e); node.textContent = L('交互组件加载失败。', 'This interactive figure failed to load.'); }
}
