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
function presets(parent, label, options, onPick) {
  const row = h('div', 'tw-seg', parent);
  h('span', 'tw-label', row, label);
  const buttons = options.map((o) => {
    const b = h('button', '', row, o.label);
    b.type = 'button';
    b.addEventListener('click', () => { mark(b); onPick(o); });
    return b;
  });
  function mark(active) { buttons.forEach((b) => b.setAttribute('aria-pressed', String(b === active))); }
  mark(buttons[0]);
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

const REGISTRY = { shift: mountShift, ess: mountEss, diffsynth: mountDiffSynth };
document.querySelectorAll('.tw-mount[data-widget]').forEach((root) => {
  try { REGISTRY[root.dataset.widget]?.(root); } catch (e) { console.error(e); }
});
