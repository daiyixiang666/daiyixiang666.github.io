// Interactive widgets for "Reweight the sampler, or the loss?". Vanilla JS, no dependencies.
// Each <div class="tw-mount" data-widget="NAME"> is replaced by the matching widget; its contents are the no-JS fallback.
// Everything is closed form or a direct sum over a grid, so the numbers match the article exactly.

const ZH = (document.documentElement.lang || '').toLowerCase().startsWith('zh');
const L = (zh, en) => (ZH ? zh : en);
const C = { blue: '#3852c4', teal: '#138579', gold: '#b17624', gray: '#83909e', grid: '#e8ebf0', ink: '#23262c', muted: '#737984' };
const NS = 'http://www.w3.org/2000/svg';

// ---------- DOM helpers ----------
function h(tag, cls, parent, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  if (parent) parent.appendChild(n);
  return n;
}
function s(tag, attrs, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (parent) parent.appendChild(n);
  return n;
}
function slider(parent, label, min, max, step, value, fmt, onInput) {
  const row = h('label', 'tw-slider', parent);
  h('span', 'tw-label', row, label);
  const input = h('input', '', row);
  Object.assign(input, { type: 'range', min: String(min), max: String(max), step: String(step), value: String(value) });
  const out = h('output', '', row);
  const show = () => (out.textContent = fmt(+input.value));
  input.addEventListener('input', () => { show(); onInput(+input.value); });
  show();
  return { set(v) { input.value = String(v); show(); } };
}
function presets(parent, label, options, onPick, first = 0) {
  const row = h('div', 'tw-seg', parent);
  h('span', 'tw-label', row, label);
  const buttons = options.map((o) => {
    const b = h('button', '', row, o.label);
    b.type = 'button';
    b.addEventListener('click', () => { mark(b); onPick(o); });
    return b;
  });
  function mark(active) { buttons.forEach((b) => b.setAttribute('aria-pressed', String(b === active))); }
  mark(buttons[first]);
  return { clear: () => mark(null) };
}
function legend(parent, items) {
  const row = h('div', 'tw-legend', parent);
  for (const [color, dashed, text] of items) {
    const span = h('span', '', row);
    const i = h('i', dashed ? 'dash' : '', span);
    i.style.borderColor = color;
    h('span', '', span, text);
  }
}
function stats(el, rows) {
  el.replaceChildren(...rows.map(([k, v]) => {
    const d = h('div', 'tw-stat');
    h('span', 'tw-k', d, k);
    h('span', 'tw-v', d, v);
    return d;
  }));
}
function svgText(svg, x, y, text, cls, anchor = 'start', color) {
  const t = s('text', { x, y, 'text-anchor': anchor, class: cls }, svg);
  if (color) t.setAttribute('fill', color);
  t.textContent = text;
  return t;
}
// Redraw on width changes, at most once per frame.
function onResize(el, draw) {
  let raf = 0, last = 0;
  new ResizeObserver(() => {
    const w = el.clientWidth;
    if (w === last) return;
    last = w;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(draw);
  }).observe(el);
}

// ---------- math ----------
const logit = (x) => Math.log(x / (1 - x));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const npdf = (x, m, sd) => Math.exp(-((x - m) ** 2) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI));
const lnpdf = (u, m, sd) => npdf(logit(u), m, sd) / (u * (1 - u));
function erf(x) { // Abramowitz-Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
const Phi = (x) => 0.5 * (1 + erf(x / Math.SQRT2));
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const pct = (x) => `${Math.round(100 * x)}%`;
const f2 = (x) => x.toFixed(2);
const grid = (n, a, b) => Array.from({ length: n }, (_, i) => a + ((b - a) * (i + 0.5)) / n);

// ---------- plotting ----------
// Sizes the SVG to its container in real pixels (so text stays readable on phones) and draws x ticks.
function frame(svg, H, x0, x1, ymax, ticks, fmt, xlabel) {
  const W = Math.max(240, svg.parentElement.clientWidth);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('width', W);
  svg.setAttribute('height', H);
  svg.replaceChildren();
  const m = { l: 6, r: 8, t: 12, b: xlabel ? 38 : 22 };
  const X = (x) => m.l + ((x - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (y) => H - m.b - Math.min(y / ymax, 1.04) * (H - m.b - m.t);
  for (const tk of ticks) {
    s('line', { x1: X(tk), x2: X(tk), y1: m.t, y2: H - m.b, stroke: C.grid }, svg);
    svgText(svg, X(tk), H - m.b + 15, fmt(tk), 'tw-tick', 'middle');
  }
  s('line', { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: C.gray }, svg);
  if (xlabel) svgText(svg, (m.l + W - m.r) / 2, H - 5, xlabel, 'tw-axis', 'middle');
  return { W, H, X, Y, m };
}
function curve(svg, F, xs, ys, color, { width = 2.2, dash = '', fill = false } = {}) {
  let d = xs.map((x, i) => `${i ? 'L' : 'M'}${F.X(x).toFixed(1)},${F.Y(ys[i]).toFixed(1)}`).join('');
  if (fill) {
    const base = F.H - F.m.b;
    s('path', { d: `${d}L${F.X(xs[xs.length - 1]).toFixed(1)},${base}L${F.X(xs[0]).toFixed(1)},${base}Z`, fill: color, 'fill-opacity': 0.08, stroke: 'none' }, svg);
  }
  return s('path', { d, fill: 'none', stroke: color, 'stroke-width': width, 'stroke-dasharray': dash, 'stroke-linejoin': 'round' }, svg);
}

/* ---------- Widget 1: a shift is a translation in logit space ---------- */
function mountShift(root) {
  let sh = 3;
  root.replaceChildren();
  const box = h('figure', 'tw', root);
  const ctr = h('div', 'tw-controls', box);
  slider(ctr, 'shift s', 1, 12, 0.1, sh, (v) => v.toFixed(1), (v) => { sh = v; draw(); });
  const panels = h('div', 'tw-panels', box);
  const p1 = h('div', 'tw-panel', panels);
  h('div', 'tw-ptitle', p1, L('σ 轴：分布被推向纯噪声', 'σ axis: pushed toward pure noise'));
  const sv1 = s('svg', { class: 'tw-plot', role: 'img' }, p1);
  const p2 = h('div', 'tw-panel', panels);
  h('div', 'tw-ptitle', p2, L('logit σ 轴：只是平移了 ln s', 'logit σ axis: just moved by ln s'));
  const sv2 = s('svg', { class: 'tw-plot', role: 'img' }, p2);
  legend(box, [[C.gray, true, 'logit-normal(0, 1)'], [C.blue, false, L('shift s 之后', 'after shift s')]]);
  const rd = h('div', 'tw-stats', box);
  h('figcaption', '', box, L(
    '可交互：拖动 s。左图在 σ 轴上看，s 越大，分布越往纯噪声那头挤，形状也在变；右图在 logit σ 轴上看，同一个分布只是整体右移了 ln s，形状完全不变。s = 1 时不做 shift。',
    'Interactive: drag s. On the σ axis (left), a larger s squeezes the distribution toward pure noise and its shape changes; on the logit σ axis (right), the same distribution just moves right by ln s with its shape unchanged. s = 1 means no shift.'));

  const xs = grid(500, 0, 1);
  const zs = grid(300, -5, 7);
  function draw() {
    const ls = Math.log(sh);
    const b1 = xs.map((x) => lnpdf(x, 0, 1)), a1 = xs.map((x) => lnpdf(x, ls, 1));
    const F1 = frame(sv1, 200, 0, 1, Math.max(...b1, ...a1) * 1.08, [0, 0.25, 0.5, 0.75, 1], (v) => String(v), 'σ');
    curve(sv1, F1, xs, b1, C.gray, { dash: '5 4', width: 1.8 });
    curve(sv1, F1, xs, a1, C.blue, { fill: true });

    const F2 = frame(sv2, 200, -5, 7, 0.44, [-4, -2, 0, 2, 4, 6], (v) => String(v), 'logit σ');
    curve(sv2, F2, zs, zs.map((z) => npdf(z, 0, 1)), C.gray, { dash: '5 4', width: 1.8 });
    curve(sv2, F2, zs, zs.map((z) => npdf(z, ls, 1)), C.blue, { fill: true });
    if (ls > 0.15) {
      const y = F2.Y(0.405);
      s('line', { x1: F2.X(0), y1: y, x2: F2.X(ls), y2: y, stroke: C.blue, 'stroke-width': 1.5 }, sv2);
      s('path', { d: `M${F2.X(ls)},${y}l-7,-4v8z`, fill: C.blue }, sv2);
    }
    svgText(sv2, F2.X(ls) + 8, F2.Y(0.405) + 4, `+ ln s = ${f2(ls)}`, 'tw-lab', 'start', C.blue);

    const median = sh / (1 + sh);
    const tail = 1 - Phi(logit(0.9) - ls);
    stats(rd, [
      [L('logit 均值', 'Logit mean'), `0 + ln s = ${f2(ls)}`],
      [L('σ 的中位数', 'Median σ'), f2(median)],
      [L('σ > 0.9 的样本比例', 'Samples with σ > 0.9'), pct(tail)],
    ]);
    const label = L(`shift ${sh.toFixed(1)}：logit 均值 ${f2(ls)}，σ 中位数 ${f2(median)}`, `shift ${sh.toFixed(1)}: logit mean ${f2(ls)}, median σ ${f2(median)}`);
    sv1.setAttribute('aria-label', label);
    sv2.setAttribute('aria-label', label);
  }
  draw();
  onResize(box, draw);
}

/* ---------- Widget 2: weights waste samples; ESS counts the ones that work ---------- */
function mountEss(root) {
  const N = 64;
  let m = 0, sd = 1, A = [], B = [];
  root.replaceChildren();
  const box = h('figure', 'tw', root);
  const ctr = h('div', 'tw-controls', box);
  const pre = presets(ctr, L('目标分布', 'Target'), [
    { label: L('SD3 默认', 'SD3 default'), m: 0, sd: 1 },
    { label: 'SD3 + shift 3', m: Math.log(3), sd: 1 },
    { label: 'SenseNova, L = 1024', m: 2.19, sd: 0.8 },
  ], (o) => { m = o.m; sd = o.sd; sm.set(m); ss.set(sd); resample(); });
  const sm = slider(ctr, L('logit 均值', 'Logit mean'), -1, 3, 0.01, m, f2, (v) => { m = v; pre.clear(); resample(); });
  const ss = slider(ctr, L('标准差', 'Std'), 0.4, 1.5, 0.01, sd, f2, (v) => { sd = v; pre.clear(); resample(); });
  const btn = h('button', 'tw-btn', ctr, L('重新抽样', 'Draw again'));
  btn.type = 'button';
  btn.addEventListener('click', resample);

  h('div', 'tw-ptitle', box, L('目标分布 p*，和均匀的基础分布', 'Target p* and the uniform base'));
  const sv1 = s('svg', { class: 'tw-plot', role: 'img' }, box);
  h('div', 'tw-ptitle', box, L(`各抽 ${N} 个样本`, `${N} samples each`));
  const sv2 = s('svg', { class: 'tw-plot', role: 'img' }, box);
  const rd = h('div', 'tw-stats', box);
  h('figcaption', '', box, L(
    `可交互：选一个目标分布 p*，比较两种实现。A 直接按 p* 抽 ${N} 个样本，每个权重都是 1；B 均匀抽 ${N} 个样本，再乘权重 p*(σ)，圆点面积表示权重。p* 越集中，B 里越多样本落在权重接近 0 的地方，等于白算。ESS 就是 B 里真正起作用的样本比例。三个预设就是正文里举的三个例子。`,
    `Interactive: pick a target p* and compare the two implementations. A draws ${N} samples from p*, each with weight 1; B draws ${N} samples uniformly and multiplies by the weight p*(σ), shown as dot area. The more concentrated p*, the more of B's samples land where the weight is nearly 0, which is wasted work. ESS is the fraction of B's samples that actually count. The three presets are the three examples from the text.`));

  const xs = grid(2000, 0, 1);
  function resample() {
    A = Array.from({ length: N }, () => sigmoid(m + sd * gauss()));
    B = Array.from({ length: N }, () => { const u = Math.random(); return [u, lnpdf(u, m, sd)]; });
    draw();
  }
  function draw() {
    const p = xs.map((x) => lnpdf(x, m, sd));
    const mean = p.reduce((a, b) => a + b, 0) / p.length;
    const ess = mean * mean / (p.reduce((a, b) => a + b * b, 0) / p.length);
    const F1 = frame(sv1, 170, 0, 1, Math.max(...p, 1) * 1.1, [0, 0.25, 0.5, 0.75, 1], (v) => String(v), '');
    s('line', { x1: F1.X(0), x2: F1.X(1), y1: F1.Y(1), y2: F1.Y(1), stroke: C.gray, 'stroke-width': 1.8, 'stroke-dasharray': '5 4' }, sv1);
    svgText(sv1, F1.X(0.01), F1.Y(1) - 6, L('均匀分布（B 的抽样分布）', 'uniform (where B samples)'), 'tw-lab', 'start', C.muted);
    curve(sv1, F1, xs, p, C.blue, { fill: true });
    const peak = xs[p.indexOf(Math.max(...p))];
    svgText(sv1, F1.X(peak), F1.Y(Math.max(...p)) - 6, 'p*', 'tw-lab', 'middle', C.blue);

    const F2 = frame(sv2, 172, 0, 1, 1, [0, 0.25, 0.5, 0.75, 1], (v) => String(v), 'σ');
    const rowA = 34, rowB = 112;
    svgText(sv2, F2.X(0), rowA - 16, L('A：按 p* 抽，权重都是 1', 'A: draw from p*, weight 1'), 'tw-lab', 'start', C.teal);
    svgText(sv2, F2.X(0), rowB - 26, L('B：均匀抽，权重 p*(σ)', 'B: draw uniformly, weight p*(σ)'), 'tw-lab', 'start', C.gold);
    for (const u of A) s('circle', { cx: F2.X(u), cy: rowA + 6 * Math.sin(u * 997), r: 4, fill: C.teal, 'fill-opacity': 0.55 }, sv2);
    const wb = B.map(([, w]) => w), wm = wb.reduce((a, b) => a + b, 0) / N || 1;
    for (const [u, w] of B) {
      const r = Math.min(13, 4 * Math.sqrt(w / wm));
      if (r < 0.6) s('circle', { cx: F2.X(u), cy: rowB, r: 2.2, fill: 'none', stroke: C.gold, 'stroke-width': 1 }, sv2);
      else s('circle', { cx: F2.X(u), cy: rowB, r, fill: C.gold, 'fill-opacity': 0.45 }, sv2);
    }
    const essBatch = (wb.reduce((a, b) => a + b, 0) ** 2) / (N * wb.reduce((a, b) => a + b * b, 0) || 1);
    stats(rd, [
      ['ESS', f2(ess)],
      [L('B 的梯度噪声 ÷ A（≈ 1/ESS）', 'B’s gradient noise ÷ A’s (≈ 1/ESS)'), `${f2(1 / ess)}×`],
      [L(`B 的 ${N} 个样本相当于 A 的`, `B’s ${N} samples are worth A’s`), `${Math.round(N * ess)}`],
      [L('这一批 B 的实际 ESS', 'ESS of this batch of B'), f2(essBatch)],
    ]);
    sv2.setAttribute('aria-label', L(`ESS ${f2(ess)}，B 的 ${N} 个样本约等于 A 的 ${Math.round(N * ess)} 个`, `ESS ${f2(ess)}; B's ${N} samples are worth about ${Math.round(N * ess)} of A's`));
    sv1.setAttribute('aria-label', L(`目标分布 logit-normal(${f2(m)}, ${f2(sd)})`, `Target logit-normal(${f2(m)}, ${f2(sd)})`));
  }
  resample();
  onResize(box, draw);
}

/* ---------- Widget 3: DiffSynth's shift grid and bell weight pulling against each other ---------- */
function mountDiffSynth(root) {
  let sh = 5, a = 2;
  root.replaceChildren();
  const box = h('figure', 'tw', root);
  const ctr = h('div', 'tw-controls', box);
  slider(ctr, L('网格 shift s', 'Grid shift s'), 1, 10, 0.5, sh, (v) => v.toFixed(1), (v) => { sh = v; draw(); });
  slider(ctr, L('钟形权重的尖锐程度 a', 'Bell sharpness a'), 0.5, 20, 0.5, a, (v) => v.toFixed(1), (v) => { a = v; draw(); });
  const sv = s('svg', { class: 'tw-plot', role: 'img' }, box);
  legend(box, [
    [C.gold, false, L('抽样密度 p(σ)', 'Sampling density p(σ)')],
    [C.teal, true, L('loss 权重 w(σ)', 'Loss weight w(σ)')],
    [C.blue, false, L('真正起作用的分布 p·w', 'Effective distribution p·w')],
  ]);
  const rd = h('div', 'tw-stats', box);
  h('figcaption', '', box, L(
    '可交互：DiffSynth 训练 Wan 时，在 shift 网格上均匀抽下标（黄色），再乘一个两端为 0 的钟形权重 w ∝ exp(−a(σ−0.5)²) − 端点值（绿色）。蓝色是两者相乘后真正起作用的分布。默认 s = 5、a = 2 就是它的代码。把 s 拉大，抽样更偏向纯噪声，但权重在那一端接近 0，白算的样本更多；把 s 调回 1，两者不再互相抵消，ESS 回升。',
    'Interactive: when DiffSynth trains Wan, it draws a grid index uniformly on a shift grid (gold) and multiplies by a bell weight w ∝ exp(−a(σ−0.5)²) − its endpoint value, which is zero at both ends (green). Blue is the product, the distribution that actually takes effect. The defaults s = 5, a = 2 are its code. Raise s and sampling leans further toward pure noise, but the weight there is nearly 0, so more samples are wasted; bring s back to 1 and the two stop canceling, and the ESS recovers.'));

  const xs = grid(500, 0, 1);
  function draw() {
    // DiffSynth's grid: u = linspace(1, 0, 1001)[:-1], sigma = s u / (1 + (s - 1) u), index drawn uniformly.
    const sig = Array.from({ length: 1000 }, (_, i) => { const u = 1 - i / 1000; return (sh * u) / (1 + (sh - 1) * u); });
    const y = sig.map((v) => Math.exp(-a * (v - 0.5) ** 2));
    const ymin = Math.min(...y);
    const raw = y.map((v) => v - ymin);
    const norm = raw.reduce((p, q) => p + q, 0) / 1000;
    const w = raw.map((v) => v / norm); // mean 1 over the grid, as in the code
    const ess = 1000 / w.reduce((p, q) => p + q * q, 0);
    let nTail = 0, wTail = 0;
    sig.forEach((v, i) => { if (v >= 0.9) { nTail++; wTail += w[i]; } });

    const pd = xs.map((x) => sh / (sh - (sh - 1) * x) ** 2);
    const wd = xs.map((x) => (Math.exp(-a * (x - 0.5) ** 2) - ymin) / norm);
    const qd = pd.map((p, i) => p * wd[i]);
    const top = Math.min(Math.max(...pd, ...wd, ...qd) * 1.08, 8);
    const F = frame(sv, 220, 0, 1, top, [0, 0.25, 0.5, 0.75, 1], (v) => String(v), 'σ');
    s('rect', { x: F.X(0.9), y: F.m.t, width: F.X(1) - F.X(0.9), height: F.H - F.m.b - F.m.t, fill: C.gray, 'fill-opacity': 0.08 }, sv);
    svgText(sv, F.X(0.95), F.m.t + 12, '[0.9, 1)', 'tw-tick', 'middle');
    curve(sv, F, xs, pd, C.gold);
    curve(sv, F, xs, wd, C.teal, { dash: '6 4' });
    curve(sv, F, xs, qd, C.blue, { fill: true, width: 2.6 });
    const peak = xs[qd.indexOf(Math.max(...qd))];

    stats(rd, [
      [L('权重的 ESS', 'ESS of the weights'), f2(ess)],
      [L('白算的 batch', 'Batch wasted'), pct(1 - ess)],
      [L('[0.9, 1) 的样本占比', 'Samples in [0.9, 1)'), pct(nTail / 1000)],
      [L('[0.9, 1) 的权重占比', 'Weight in [0.9, 1)'), pct(wTail / 1000)],
      [L('p·w 的峰值位置', 'Peak of p·w'), `σ ≈ ${f2(peak)}`],
    ]);
    sv.setAttribute('aria-label', L(
      `shift ${sh.toFixed(1)}、a = ${a.toFixed(1)}：ESS ${f2(ess)}，[0.9, 1) 拿到 ${pct(nTail / 1000)} 的样本、${pct(wTail / 1000)} 的权重`,
      `shift ${sh.toFixed(1)}, a = ${a.toFixed(1)}: ESS ${f2(ess)}; [0.9, 1) gets ${pct(nTail / 1000)} of samples and ${pct(wTail / 1000)} of the weight`));
  }
  draw();
  onResize(box, draw);
}

/* ---------- shared for widgets 4 and 5: log-SNR coordinates ---------- */
// lambda = ln SNR = 2 ln(sd) - 2 ln(sigma_e), with sigma_e the EDM noise scale (x + sigma_e * eps).
// flow: sigma_e = sigma / (1 - sigma); VP: sigma_e = sqrt((1 - abar) / abar).
const DDPM = (() => { // DDPM linear beta, 1000 steps, exact cumprod; u = ln sigma_e at t = i / 1000
  const T = [], U = [];
  let ab = 1;
  for (let i = 1; i <= 1000; i++) {
    ab *= 1 - (1e-4 + ((0.02 - 1e-4) * (i - 1)) / 999);
    T.push(i / 1000);
    U.push(0.5 * Math.log((1 - ab) / ab));
  }
  return { T, U };
})();
function ddpmT(u) {
  const { T, U } = DDPM;
  if (u < U[0] || u > U[U.length - 1]) return null;
  let lo = 0, hi = U.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (U[m] < u) lo = m; else hi = m; }
  return T[lo] + ((u - U[lo]) / (U[hi] - U[lo])) * (T[hi] - T[lo]);
}
function ddpmPu(u) { // density of u = ln sigma_e when t is uniform: dt/du
  const { U } = DDPM;
  if (u < U[0] || u > U[U.length - 1]) return 0;
  let lo = 0, hi = U.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (U[m] < u) lo = m; else hi = m; }
  return 0.001 / (U[hi] - U[lo]);
}
// General frame with a y range and y tick labels.
function frameXY(svg, H, [x0, x1], [y0, y1], xt, yt, xlabel) {
  const W = Math.max(200, svg.parentElement.clientWidth);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('width', W);
  svg.setAttribute('height', H);
  svg.replaceChildren();
  const m = { l: 34, r: 8, t: 10, b: xlabel ? 36 : 22 };
  const X = (x) => m.l + ((x - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (y) => m.t + (1 - (y - y0) / (y1 - y0)) * (H - m.t - m.b);
  for (const t of yt) {
    s('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: C.grid }, svg);
    svgText(svg, m.l - 5, Y(t) + 4, String(t), 'tw-tick', 'end');
  }
  for (const t of xt) svgText(svg, X(t), H - m.b + 15, String(t), 'tw-tick', 'middle');
  s('line', { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: C.gray }, svg);
  if (xlabel) svgText(svg, (m.l + W - m.r) / 2, H - 5, xlabel, 'tw-axis', 'middle');
  return { W, H, X, Y, m, x0, x1, y0, y1 };
}
// Polyline that breaks on non-finite or out-of-range points (in x or y).
function lineXY(svg, F, pts, color, dash = '') {
  let d = '', pen = false;
  for (const [x, y] of pts) {
    if (!isFinite(y) || y < F.y0 - 1e-9 || y > F.y1 + 1e-9 || x < F.x0 - 1e-9 || x > F.x1 + 1e-9) { pen = false; continue; }
    d += `${pen ? 'L' : 'M'}${F.X(x).toFixed(1)},${F.Y(y).toFixed(1)}`;
    pen = true;
  }
  return s('path', { d, fill: 'none', stroke: color, 'stroke-width': 2.2, 'stroke-dasharray': dash, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
}
function segButtons(parent, label, options, value, onPick) {
  const row = h('div', 'tw-seg', parent);
  h('span', 'tw-label', row, label);
  const bs = options.map(([v, text]) => {
    const b = h('button', '', row, text);
    b.type = 'button';
    b.addEventListener('click', () => { set(v); onPick(v); });
    return [v, b];
  });
  function set(v) { bs.forEach(([k, b]) => b.setAttribute('aria-pressed', String(k === v))); }
  set(value);
  return { set };
}

/* ---------- Widget 4: the same SNR written three ways ---------- */
function mountSnr(root) {
  let lam = 0, sd = 1;
  root.replaceChildren();
  const box = h('figure', 'tw', root);
  const ctr = h('div', 'tw-controls', box);
  slider(ctr, 'log-SNR λ', -10, 10, 0.1, lam, (v) => v.toFixed(1), (v) => { lam = v; draw(); });
  segButtons(ctr, L('数据标准差 σ_d', 'Data std σ_d'), [[1, '1'], [0.5, '0.5']], sd, (v) => { sd = v; draw(); });
  const imgs = h('div', 'tw-imgs', box);
  const cvs = [
    L('flow 输入 (1−σ)x + σε', 'Flow input (1−σ)x + σε'),
    L('EDM 原始输入 x + σ_e ε', 'Raw EDM input x + σ_e ε'),
    L('EDM 乘 c_in 之后', 'EDM input after c_in'),
  ].map((cap) => {
    const d = h('div', '', imgs);
    const c = h('canvas', '', d);
    c.width = c.height = 48;
    h('div', 'tw-icap', d, cap);
    return c;
  });
  const rd = h('div', 'tw-stats', box);
  h('div', 'tw-ptitle', box, L('同一个 λ 在三种 schedule 里对应的位置', 'Where the same λ sits in three schedules'));
  const sv = s('svg', { class: 'tw-plot', role: 'img' }, box);
  legend(box, [
    [C.blue, false, L('flow：横轴是 σ', 'Flow: x-axis is σ')],
    [C.gold, true, L('VP cosine：横轴是 t', 'VP cosine: x-axis is t')],
    [C.teal, true, L('DDPM 线性 β：横轴是 t', 'DDPM linear β: x-axis is t')],
  ]);
  h('figcaption', '', box, L(
    '可交互：拖动 λ。三张图用的是同一张干净图和同一份噪声。左边 flow 的输入和右边 EDM 乘 c_in 之后的输入，只差一个整体亮度，比例见读数里的"flow ÷ 归一化"；中间 EDM 的原始输入数值很大，低 SNR 时显示会饱和。下图里，同一个 λ 在三种 schedule 里对应不同的位置；DDPM 线性 β 在 λ ≈ −10 就到头了，取不到纯噪声。',
    'Interactive: drag λ. All three images use the same clean image and the same noise. The flow input (left) and the EDM input after c_in (right) differ only in overall brightness; the ratio is the "flow ÷ normalized" readout. The raw EDM input (middle) has large values and saturates at low SNR. Below, the same λ sits at a different position in each schedule; DDPM linear β stops at λ ≈ −10 and never reaches pure noise.'));

  const G = 48, img = [], eps = [];
  let a = 12345;
  const rnd = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
    const cx = (j - 23.5) / 24, cy = (i - 23.5) / 24, r = Math.hypot(cx, cy);
    let v = r < 0.85 && r > 0.62 ? 1 : 0;
    if (Math.abs(cx) < 0.28 && Math.abs(cy) < 0.28) v = 1;
    if (Math.abs(cx + cy) < 0.08 && r < 0.62) v = 0;
    img.push(v);
    eps.push(Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-9))) * Math.cos(2 * Math.PI * rnd()));
  }
  const mu = img.reduce((p, q) => p + q, 0) / img.length;
  const sdev = Math.sqrt(img.reduce((p, q) => p + (q - mu) ** 2, 0) / img.length);
  for (let k = 0; k < img.length; k++) img[k] = (img[k] - mu) / sdev;
  function paint(cv, f) {
    const ctx = cv.getContext('2d'), im = ctx.createImageData(G, G);
    for (let k = 0; k < G * G; k++) {
      const g = Math.max(0, Math.min(255, 255 * (0.5 + f(k) / 5)));
      im.data[4 * k] = im.data[4 * k + 1] = im.data[4 * k + 2] = g;
      im.data[4 * k + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }
  const ts = grid(400, 0, 1);
  function draw() {
    const u = Math.log(sd) - lam / 2, se = Math.exp(u), sg = sigmoid(u);
    const tc = (2 / Math.PI) * Math.atan(se), td = ddpmT(u), cin = 1 / Math.sqrt(se * se + sd * sd);
    paint(cvs[0], (k) => (1 - sg) * sd * img[k] + sg * eps[k]);
    paint(cvs[1], (k) => sd * img[k] + se * eps[k]);
    paint(cvs[2], (k) => cin * (sd * img[k] + se * eps[k]));
    const f = (x) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(3));
    stats(rd, [
      ['SNR', f(Math.exp(lam))],
      [L('flow 的 σ', 'Flow σ'), sg.toFixed(3)],
      [L('EDM 的 σ_e', 'EDM σ_e'), f(se)],
      [L('cosine 的 t', 'Cosine t'), tc.toFixed(3)],
      [L('DDPM 的 t', 'DDPM t'), td === null ? L('取不到', 'out of range') : td.toFixed(3)],
      [L('flow ÷ 归一化', 'Flow ÷ normalized'), `${((1 - sg) * Math.sqrt(se * se + sd * sd)).toFixed(2)}×`],
    ]);
    const Lm = (uu) => 2 * Math.log(sd) - 2 * uu;
    const F = frameXY(sv, 210, [0, 1], [-12, 12], [0, 0.25, 0.5, 0.75, 1], [-12, -6, 0, 6, 12], L('σ（flow）或 t（VP）', 'σ (flow) or t (VP)'));
    s('line', { x1: F.m.l, x2: F.W - F.m.r, y1: F.Y(lam), y2: F.Y(lam), stroke: C.muted, 'stroke-dasharray': '3 3' }, sv);
    lineXY(sv, F, ts.map((t) => [t, Lm(logit(t))]), C.blue);
    lineXY(sv, F, ts.map((t) => [t, Lm(Math.log(Math.tan((Math.PI * t) / 2)))]), C.gold, '6 4');
    lineXY(sv, F, DDPM.T.filter((_, i) => i % 5 === 0).map((t, i) => [t, Lm(DDPM.U[i * 5])]), C.teal, '2 3');
    const dots = [[sg, C.blue], [tc, C.gold]];
    if (td !== null) dots.push([td, C.teal]);
    for (const [x, c] of dots) s('circle', { cx: F.X(x), cy: F.Y(lam), r: 4.5, fill: c, stroke: '#fff', 'stroke-width': 2 }, sv);
    sv.setAttribute('aria-label', L(`λ = ${lam.toFixed(1)}：flow σ = ${sg.toFixed(3)}，cosine t = ${tc.toFixed(3)}`, `λ = ${lam.toFixed(1)}: flow σ = ${sg.toFixed(3)}, cosine t = ${tc.toFixed(3)}`));
  }
  draw();
  onResize(box, draw);
}

/* ---------- Widget 5: when are two training setups the same training? ---------- */
function mountEquiv(root) {
  let sd = 1;
  const SAMP = {
    fmU: L('flow：σ 均匀', 'Flow: uniform σ'),
    fmShift: L('flow：σ 均匀 + shift', 'Flow: uniform σ + shift'),
    lnN: L('ln σ_e ~ N(m, s²)（= flow logit-normal）', 'ln σ_e ~ N(m, s²) (= flow logit-normal)'),
    lnNsh: L('flow：logit-normal + shift', 'Flow: logit-normal + shift'),
    cos: L('VP cosine：t 均匀', 'VP cosine: uniform t'),
    ddpm: L('DDPM 线性 β：t 均匀', 'DDPM linear β: uniform t'),
  };
  const OUT = {
    eps: L('ε，在 ε 上算 MSE', 'ε, MSE on ε'),
    x: L('x，在 x 上算 MSE', 'x, MSE on x'),
    vfm: L('flow 的 v = ε − x', 'Flow v = ε − x'),
    xv: L('x，在 flow 的 v 上算 MSE（JiT）', 'x, MSE on flow v (JiT)'),
    vvp: L('VP 的 v-prediction', 'VP v-prediction'),
    F: L('EDM 的 F（带 λ(σ)）', 'EDM F (with λ(σ))'),
  };
  const COORD = {
    fm: L('flow：(1−σ)x + σε', 'Flow: (1−σ)x + σε'),
    fmN: L('flow，噪声 ×c：(1−σ)x + cσε', 'Flow, noise ×c: (1−σ)x + cσε'),
    vp: 'VP: √ᾱ x + √(1−ᾱ) ε',
    edm: L('EDM：c_in (x + σ_e ε)', 'EDM: c_in (x + σ_e ε)'),
  };
  const DEF = { m: 0, s: 1, sh: 3, c: 4, match: false };
  const PRE = [
    { label: L('SD3 ↔ EDM，同一个 p', 'SD3 ↔ EDM, same p'), sd: 1, A: { coord: 'fm', samp: 'lnN', out: 'vfm' }, B: { coord: 'edm', samp: 'lnN', out: 'F' } },
    { label: L('EDM（σ_d = 1）↔ VP v-pred', 'EDM (σ_d = 1) ↔ VP v-pred'), sd: 1, A: { coord: 'edm', samp: 'lnN', m: -1.2, s: 1.2, out: 'F' }, B: { coord: 'vp', samp: 'lnN', m: -1.2, s: 1.2, out: 'vvp' } },
    { label: L('同一个目标，换一种拆法', 'Same objective, split differently'), sd: 1, A: { coord: 'fm', samp: 'lnN', out: 'vfm' }, B: { coord: 'fm', samp: 'fmU', out: 'vfm', match: true } },
    { label: L('flow 均匀 σ ↔ EDM 默认', 'Flow uniform σ ↔ EDM default'), sd: 0.5, A: { coord: 'fm', samp: 'fmU', out: 'vfm' }, B: { coord: 'edm', samp: 'lnN', m: -1.2, s: 1.2, out: 'F' } },
    { label: L('cosine ↔ DDPM 线性', 'Cosine ↔ DDPM linear'), sd: 1, A: { coord: 'vp', samp: 'cos', out: 'eps' }, B: { coord: 'vp', samp: 'ddpm', out: 'eps' } },
    { key: 'noise', label: L('shift 8 ↔ 噪声 ×8（SenseNova）', 'Shift 8 ↔ noise ×8 (SenseNova)'), sd: 1, A: { coord: 'fm', samp: 'lnNsh', m: 0.8, s: 0.8, sh: 8, out: 'xv' }, B: { coord: 'fmN', samp: 'lnN', m: 0.8, s: 0.8, c: 8, out: 'xv' } },
  ];
  // data-preset="KEY" on the mount picks the example shown first
  const first = Math.max(0, PRE.findIndex((o) => o.key && o.key === root.dataset.preset));
  sd = PRE[first].sd;
  const cfg = { A: { ...DEF, ...PRE[first].A }, B: { ...DEF, ...PRE[first].B } };
  // noise multiplier: only the "noise ×c" input has one
  const nc = (c) => (c.coord === 'fmN' ? c.c : 1);

  root.replaceChildren();
  const box = h('figure', 'tw', root);
  const ctr = h('div', 'tw-controls', box);
  const pre = presets(ctr, L('例子', 'Examples'), PRE, (o) => {
    sd = o.sd; sdSeg.set(sd);
    cfg.A = { ...DEF, ...o.A }; cfg.B = { ...DEF, ...o.B };
    buildCards(); draw();
  }, first);
  const sdSeg = segButtons(ctr, L('数据标准差 σ_d', 'Data std σ_d'), [[1, '1'], [0.5, '0.5']], sd, (v) => { sd = v; pre.clear(); draw(); });
  const cards = h('div', 'tw-cfgs', box);
  legend(box, [[C.blue, false, L('配置 A', 'Setup A')], [C.gold, true, L('配置 B', 'Setup B')]]);
  const panels = h('div', 'tw-panels', box);
  const p1 = h('div', 'tw-panel', panels);
  h('div', 'tw-ptitle', p1, L('采样密度 p(λ)', 'Sampling density p(λ)'));
  const svP = s('svg', { class: 'tw-plot', role: 'img' }, p1);
  const p2 = h('div', 'tw-panel', panels);
  h('div', 'tw-ptitle', p2, L('log₁₀(p·w)，相对 ε-MSE，上下平移对齐', 'log₁₀(p·w) vs ε-MSE, shifted to align'));
  const svQ = s('svg', { class: 'tw-plot', role: 'img' }, p2);
  h('div', 'tw-ptitle', box, L('预处理，换算到 EDM 坐标 z = x + σ_e ε', 'Preconditioning in EDM coordinates z = x + σ_e ε'));
  const p3 = h('div', 'tw-panels3', box);
  const svC = [L('网络输入的标准差', 'Std of network input'), 'c_skip', '|c_out|'].map((t) => {
    const d = h('div', 'tw-panel', p3);
    h('div', 'tw-ptitle', d, t);
    return s('svg', { class: 'tw-plot', role: 'img', 'aria-label': t }, d);
  });
  const badges = h('div', 'tw-badges', box);
  const verdict = h('div', 'tw-verdict', box);
  h('figcaption', '', box, L(
    '可交互：A、B 各选一套"网络输入的写法、噪声水平怎么抽、网络输出什么"，图把它们都换算到 log-SNR λ 上。右上图里两条曲线重合（允许上下平移）就说明目标函数相同；左上图重合说明采样相同；下面三张小图重合说明预处理相同。勾选 B 的"重要性权重"会让 B 的目标强行等于 A，这时目标相同但梯度噪声不同，见第 5 节。',
    'Interactive: for A and B, pick how the network input is written, how noise levels are drawn, and what the network outputs. Everything is converted to log-SNR λ. If the two curves on the top right overlap (up to a vertical shift), the objectives are the same; overlap on the top left means the same sampling; overlap in the three small plots means the same preconditioning. Ticking B\'s "importance weight" forces B\'s objective to equal A\'s; the objective is then the same but the gradient noise is not (Section 5).'));

  function sel(parent, label, options, value, onChange) {
    const lab = h('label', 'tw-field', parent);
    h('span', 'tw-label', lab, label);
    const se = h('select', '', lab);
    for (const [k, t] of Object.entries(options)) { const o = h('option', '', se, t); o.value = k; if (k === value) o.selected = true; }
    se.addEventListener('change', () => onChange(se.value));
  }
  function buildCards() {
    cards.replaceChildren();
    for (const n of ['A', 'B']) {
      const c = cfg[n];
      const card = h('div', 'tw-cfg', cards);
      card.style.borderTopColor = n === 'A' ? C.blue : C.gold;
      h('div', 'tw-ptitle', card, L(`配置 ${n}`, `Setup ${n}`));
      const ch = (k) => (v) => { c[k] = v; pre.clear(); buildCards(); draw(); };
      sel(card, L('网络输入', 'Network input'), COORD, c.coord, ch('coord'));
      if (c.coord === 'fmN') slider(card, 'c', 1, 10, 0.5, c.c, (v) => v.toFixed(1), (v) => { c.c = v; pre.clear(); draw(); });
      sel(card, L('噪声水平怎么抽', 'How noise is drawn'), SAMP, c.samp, ch('samp'));
      if (c.samp === 'lnN' || c.samp === 'lnNsh') {
        slider(card, 'm', -2, 2, 0.1, c.m, (v) => v.toFixed(1), (v) => { c.m = v; pre.clear(); draw(); });
        slider(card, 's', 0.4, 2.5, 0.1, c.s, (v) => v.toFixed(1), (v) => { c.s = v; pre.clear(); draw(); });
      }
      if (c.samp === 'fmShift' || c.samp === 'lnNsh') slider(card, 'shift', 1, 10, 0.5, c.sh, (v) => v.toFixed(1), (v) => { c.sh = v; pre.clear(); draw(); });
      sel(card, L('网络输出和 loss', 'Output and loss'), OUT, c.out, ch('out'));
      if (n === 'B') {
        const lab = h('label', 'tw-check', card);
        const cb = h('input', '', lab);
        cb.type = 'checkbox'; cb.checked = c.match;
        cb.addEventListener('change', () => { c.match = cb.checked; pre.clear(); draw(); });
        h('span', '', lab, L('再乘重要性权重，让目标等于 A', 'Multiply by an importance weight so the objective equals A\'s'));
      }
    }
  }

  const DL = 0.02, LG = Array.from({ length: 1601 }, (_, i) => -16 + i * DL);
  const pOf = (c, lam) => {
    const u = Math.log(sd) - lam / 2 - Math.log(nc(c)); // ln σ_e before the noise is multiplied by c
    switch (c.samp) {
      case 'fmU': { const q = sigmoid(u); return 0.5 * q * (1 - q); }
      case 'fmShift': { const q = sigmoid(u - Math.log(c.sh)); return 0.5 * q * (1 - q); }
      case 'lnN': return 0.5 * npdf(u, c.m, c.s);
      case 'lnNsh': return 0.5 * npdf(u, c.m + Math.log(c.sh), c.s);
      case 'cos': return 0.5 / (Math.PI * Math.cosh(u));
      default: return 0.5 * ddpmPu(u);
    }
  };
  const wOf = (o, se, c) => ({ eps: 1, x: se * se, vfm: (c + se) ** 2, xv: (c + se) ** 2, vvp: 1 + se * se, F: 1 + (se * se) / (sd * sd) })[o];
  function prec(c, se) {
    const k0 = nc(c);
    const cin = c.coord === 'fm' || c.coord === 'fmN' ? k0 / (k0 + se) : c.coord === 'vp' ? 1 / Math.sqrt(1 + se * se) : 1 / Math.sqrt(se * se + sd * sd);
    const [k, o] = {
      eps: [1, se], x: [0, 1], vfm: [k0 / (k0 + se), se / (k0 + se)], xv: [0, 1], vvp: [1 / (1 + se * se), se / Math.sqrt(1 + se * se)],
      F: [(sd * sd) / (se * se + sd * sd), (se * sd) / Math.sqrt(se * se + sd * sd)],
    }[c.out];
    return [cin * Math.sqrt(se * se + sd * sd), k, o];
  }

  function draw() {
    const norm = (a) => { const z = a.reduce((p, q) => p + q, 0) * DL; return a.map((v) => v / z); };
    const pA = norm(LG.map((l) => pOf(cfg.A, l))), pB = norm(LG.map((l) => pOf(cfg.B, l)));
    const ses = LG.map((l) => Math.exp(Math.log(sd) - l / 2));
    const wA = ses.map((x) => wOf(cfg.A.out, x, nc(cfg.A)));
    const wB = cfg.B.match ? LG.map((_, i) => (pB[i] > 1e-12 ? (pA[i] * wA[i]) / pB[i] : 0)) : ses.map((x) => wOf(cfg.B.out, x, nc(cfg.B)));
    const qA = pA.map((p, i) => p * wA[i]), qB = pB.map((p, i) => p * wB[i]);
    const pmax = Math.max(...pA, ...pB), R = LG.map((_, i) => pA[i] + pB[i] > 1e-4 * pmax);
    const pSame = 0.5 * pA.reduce((acc, p, i) => acc + Math.abs(p - pB[i]), 0) * DL < 0.01;
    // equal up to a constant factor, on the region where either setup samples
    function sameShape(fa, fb) {
      let only = 0, tot = 0, sw = 0, s1 = 0, s2 = 0;
      for (let i = 0; i < LG.length; i++) {
        if (!R[i]) continue;
        const m = pA[i] + pB[i];
        tot += m;
        if (!(fa[i] > 0) || !(fb[i] > 0)) { only += m; continue; }
        const d = Math.log(fa[i]) - Math.log(fb[i]);
        sw += m; s1 += m * d; s2 += m * d * d;
      }
      if (only / tot > 0.002) return false;
      const mu = s1 / sw;
      return Math.sqrt(Math.max(0, s2 / sw - mu * mu)) < 0.01;
    }
    const wSame = sameShape(wA, wB), qSame = sameShape(qA, qB);
    const PA = [], PB = [];
    let pd = 0;
    for (let i = 0; i < LG.length; i += 3) {
      if (!R[i]) continue;
      const a = prec(cfg.A, ses[i]), b = prec(cfg.B, ses[i]);
      PA.push([LG[i], a]); PB.push([LG[i], b]);
      for (let j = 0; j < 3; j++) pd = Math.max(pd, Math.abs(a[j] - b[j]));
    }
    const cSame = pd < 0.01;

    const vis = (i) => Math.abs(LG[i]) <= 12;
    const ymax = Math.max(0.05, ...pA.filter((_, i) => vis(i)), ...pB.filter((_, i) => vis(i))) * 1.1;
    const pts = (arr) => LG.map((l, i) => [l, arr[i]]).filter((_, i) => i % 2 === 0);
    const yt = ymax > 0.3 ? [0, 0.2, 0.4] : ymax > 0.15 ? [0, 0.1, 0.2] : [0, 0.05, 0.1];
    const FP = frameXY(svP, 190, [-12, 12], [0, ymax], [-12, -6, 0, 6, 12], yt.filter((t) => t <= ymax), 'λ');
    lineXY(svP, FP, pts(pA), C.blue);
    lineXY(svP, FP, pts(pB), C.gold, '6 4');
    const lq = (q) => {
      const v = q.map((x, i) => (R[i] && x > 0 ? Math.log10(x) : NaN));
      let sum = 0, n = 0;
      v.forEach((x, i) => { const m = pA[i] + pB[i]; if (isFinite(x)) { sum += m * x; n += m; } });
      const mu = n ? sum / n : 0;
      return v.map((x) => x - mu);
    };
    const FQ = frameXY(svQ, 190, [-12, 12], [-4, 4], [-12, -6, 0, 6, 12], [-4, -2, 0, 2, 4], 'λ');
    lineXY(svQ, FQ, pts(lq(qA)), C.blue);
    lineXY(svQ, FQ, pts(lq(qB)), C.gold, '6 4');
    const cm = Math.max(nc(cfg.A), nc(cfg.B));
    [[0, [0, cm > 1.4 ? 1.1 * cm : 1.6], cm > 1.4 ? [0, cm / 2, cm] : [0, 0.5, 1, 1.5]], [1, [0, 1.05], [0, 0.5, 1]], [2, [0, 1.05], [0, 0.5, 1]]].forEach(([j, yr, ytk], k) => {
      const F = frameXY(svC[k], 140, [-12, 12], yr, [-10, 0, 10], ytk, '');
      const cut = (P) => P.map(([l, v]) => [l, Math.min(v[j], yr[1])]);
      lineXY(svC[k], F, cut(PA), C.blue);
      lineXY(svC[k], F, cut(PB), C.gold, '6 4');
    });

    const bd = (ok, t) => { const e = h('span', `tw-badge ${ok ? 'ok' : 'no'}`); e.textContent = `${t}：${ok ? L('相同', 'same') : L('不同', 'different')}`; return e; };
    badges.replaceChildren(bd(pSame, L('采样 p', 'Sampling p')), bd(wSame, L('权重 w', 'Weight w')), bd(qSame, L('目标 p·w', 'Objective p·w')), bd(cSame, L('预处理', 'Preconditioning')));
    let v;
    if (pSame && wSame && cSame) v = L('同一个训练。采样、权重、网络的输入和输出尺度都相同，每一步的梯度分布也相同，只是坐标和名字不同。', 'The same training. Sampling, weights, and the scales of network input and output all match, so every step has the same gradient distribution. Only the coordinates and names differ.');
    else if (pSame && wSame) v = L('目标函数和梯度噪声都相同，只有网络的输入、输出尺度不同。网络足够大时学到同一个解，但优化的难易会不同。', 'Same objective and same gradient noise; only the scales of network input and output differ. A large enough network learns the same solution, but optimization is easier or harder.');
    else if (qSame) {
      const ess = 1 / (pA.reduce((acc, p, i) => acc + (pB[i] > 1e-12 ? (p * p) / pB[i] : p > 1e-9 ? Infinity : 0), 0) * DL);
      const e = isFinite(ess) ? f2(ess) : '0';
      v = L(`目标函数相同（右上两条曲线重合），但样本按不同的分布抽，梯度噪声不同。B 相对 A 的 ESS ≈ ${e}：B 一批 N 个样本，约等于 A 的 ${e}N 个。`, `Same objective (the top-right curves overlap), but samples come from different distributions, so the gradient noise differs. ESS of B relative to A ≈ ${e}: a batch of N samples in B is worth about ${e}N in A.`)
        + (cSame ? '' : L('预处理也不同，优化难易还会再有差别。', ' The preconditioning also differs, which changes optimization further.'));
    } else v = L('目标函数不同：p·w 的形状不一样，两边侧重的噪声水平不同，训练出的模型一般也不同。', 'Different objectives: p·w has a different shape, so the two emphasize different noise levels and generally train different models.');
    verdict.textContent = v;
    svP.setAttribute('aria-label', v);
    svQ.setAttribute('aria-label', v);
  }
  buildCards();
  draw();
  onResize(box, draw);
}

const REGISTRY = { shift: mountShift, ess: mountEss, diffsynth: mountDiffSynth, snr: mountSnr, equiv: mountEquiv };
document.querySelectorAll('.tw-mount[data-widget]').forEach((root) => {
  try { REGISTRY[root.dataset.widget]?.(root); } catch (e) { console.error(e); }
});
