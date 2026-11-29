// Interactive figures for the reward-noise article ("When the reward model lies").
// rnaffine: §1, expected noisy reward vs FP/FN.  rncurves: §3, live two-action PG/GRPO simulation.
// rnkl: §4.2, GRPO + KL force balance and where training settles.

import { svgEl, htmlEl, segmented, slider, setStats, t, f2, GRAY, GRID } from './widget-kit';

const INK = '#23262c';
const BLUE = '#3852c4';
const TEAL = '#138579';
const ORANGE = '#b17624';
const RED = '#c0392b';
const LABEL = '#667080';

const sig = (x: number) => 1 / (1 + Math.exp(-x));
const logit = (p: number) => Math.log(p / (1 - p));
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

/* ---------- small chart helper ---------- */

type Axis = { min: number; max: number; log?: boolean; ticks: number[]; fmt?: (v: number) => string; label: string };

function makeChart(parent: Element, x: Axis, y: Axis, w = 520, h = 320, fontSize = 15) {
  const m = { l: 68, r: 18, t: 14, b: 50 };
  const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, class: w < 450 ? 'w-plot w-chart w-chart-sm' : 'w-plot w-chart', role: 'img', 'font-size': fontSize }, parent);
  const tx = (v: number) => (x.log ? Math.log(v) : v);
  const X = (v: number) => m.l + ((tx(v) - tx(x.min)) / (tx(x.max) - tx(x.min))) * (w - m.l - m.r);
  const Y = (v: number) => h - m.b - ((v - y.min) / (y.max - y.min)) * (h - m.t - m.b);
  const fmt = (a: Axis, v: number) => (a.fmt ? a.fmt(v) : String(v));
  for (const v of y.ticks) {
    svgEl('line', { x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v), stroke: GRID }, svg);
    svgEl('text', { x: m.l - 8, y: Y(v) + 5, 'text-anchor': 'end', fill: LABEL }, svg).textContent = fmt(y, v);
  }
  for (const v of x.ticks) {
    svgEl('line', { x1: X(v), x2: X(v), y1: m.t, y2: h - m.b, stroke: GRID }, svg);
    svgEl('text', { x: X(v), y: h - m.b + 20, 'text-anchor': 'middle', fill: LABEL }, svg).textContent = fmt(x, v);
  }
  svgEl('line', { x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b, stroke: GRAY }, svg);
  svgEl('line', { x1: m.l, x2: m.l, y1: m.t, y2: h - m.b, stroke: GRAY }, svg);
  svgEl('text', { x: (m.l + w - m.r) / 2, y: h - 8, 'text-anchor': 'middle', fill: LABEL }, svg).textContent = x.label;
  const yl = svgEl('text', { x: 0, y: 0, 'text-anchor': 'middle', fill: LABEL, transform: `translate(16 ${(m.t + h - m.b) / 2}) rotate(-90)` }, svg);
  yl.textContent = y.label;
  const path = (pts: [number, number][]) =>
    pts.length ? 'M' + pts.map(([a, b]) => `${X(a).toFixed(1)},${Y(clamp(b, y.min, y.max)).toFixed(1)}`).join('L') : '';
  return { svg, X, Y, path, m, w, h };
}

function legend(parent: Element, items: [string, string, boolean?][]) {
  const box = htmlEl('div', 'w-legend', parent);
  for (const [text, color, dashed] of items) {
    const k = htmlEl('span', dashed ? 'w-key w-key-dash' : 'w-key', box, text);
    k.style.setProperty('--c', color);
  }
  return box;
}

function setSlider(s: ReturnType<typeof slider>, v: number) {
  s.input.value = String(v);
  s.out.textContent = f2(v);
}

/* ---------- §1: expected observed reward is affine in the true reward ---------- */

export function mountRnAffine(root: HTMLElement) {
  let fp = 0.3;
  let fn = 0.1;

  root.replaceChildren();
  const fig = htmlEl('figure', 'w-figure', root);
  const controls = htmlEl('div', 'w-controls', fig);
  const sFp = slider(controls, t('假阳性 FP', 'False positive FP'), 0, 1, 0.01, fp, (v) => { fp = v; draw(); });
  const sFn = slider(controls, t('假阴性 FN', 'False negative FN'), 0, 1, 0.01, fn, (v) => { fn = v; draw(); });
  const btnRow = htmlEl('div', 'w-row', controls);
  htmlEl('span', 'w-label', btnRow, '');
  const swap = htmlEl('button', 'w-btn', btnRow, t('交换 FP 与 FN', 'Swap FP and FN'));
  swap.type = 'button';
  swap.addEventListener('click', () => {
    [fp, fn] = [fn, fp];
    setSlider(sFp, fp);
    setSlider(sFn, fn);
    draw();
  });

  const ch = makeChart(fig,
    { min: -0.32, max: 1.42, ticks: [0, 1], fmt: (v) => (v === 0 ? t('错误答案 a=0', 'wrong, a=0') : t('正确答案 a=1', 'correct, a=1')), label: '' },
    { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: 'E[R | a]' }, 520, 330, 16);
  const { svg, X, Y } = ch;
  svgEl('line', { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: GRAY, 'stroke-width': 2, 'stroke-dasharray': '7 6' }, svg);
  const fpGuide = svgEl('line', { stroke: ORANGE, 'stroke-width': 2, 'stroke-dasharray': '3 4' }, svg);
  const fnGuide = svgEl('line', { stroke: ORANGE, 'stroke-width': 2, 'stroke-dasharray': '3 4' }, svg);
  const fpText = svgEl('text', { 'text-anchor': 'end', fill: ORANGE }, svg);
  const fnText = svgEl('text', { 'text-anchor': 'end', fill: ORANGE }, svg);
  const line = svgEl('line', { 'stroke-width': 3.2, 'stroke-linecap': 'round' }, svg);
  const d0 = svgEl('circle', { r: 6.5 }, svg);
  const d1 = svgEl('circle', { r: 6.5 }, svg);
  const brace = svgEl('path', { fill: 'none', 'stroke-width': 2 }, svg);
  const braceText = svgEl('text', { 'font-style': 'italic' }, svg);

  const readout = htmlEl('div', 'w-readout', fig);
  legend(fig, [[t('带噪奖励的期望', 'expected noisy reward'), BLUE], [t('干净奖励', 'clean reward'), GRAY, true]]);
  htmlEl('figcaption', '', fig, t(
    '拖动滑块改变两类错误的比例。两端的高度差就是信号差 Δ = 1 − FP − FN。点“交换”时线会变形，但 Δ 不变：这就是 FP/FN 对称。FP + FN 超过 1 时，线向下倾斜，奖励模型开始偏好错误答案。',
    'Drag the sliders to change the two error rates. The height difference between the ends is the signal gap Δ = 1 − FP − FN. Swapping changes the line but not Δ: this is the FP/FN symmetry. Once FP + FN exceeds 1, the line slopes down and the reward model prefers the wrong answer.'));

  function draw() {
    const delta = 1 - fp - fn;
    const color = delta > 0.005 ? BLUE : delta < -0.005 ? RED : GRAY;
    const y0 = fp;
    const y1 = 1 - fn;
    Object.entries({ x1: X(0), y1: Y(y0), x2: X(1), y2: Y(y1), stroke: color }).forEach(([k, v]) => line.setAttribute(k, String(v)));
    for (const [c, x, y] of [[d0, 0, y0], [d1, 1, y1]] as const) {
      c.setAttribute('cx', String(X(x)));
      c.setAttribute('cy', String(Y(y)));
      c.setAttribute('fill', color);
    }
    const gx0 = X(0) - 14;
    const gx1 = X(1) - 14;
    Object.entries({ x1: gx0, x2: gx0, y1: Y(0), y2: Y(y0) }).forEach(([k, v]) => fpGuide.setAttribute(k, String(v)));
    Object.entries({ x1: gx1, x2: gx1, y1: Y(1), y2: Y(y1) }).forEach(([k, v]) => fnGuide.setAttribute(k, String(v)));
    fpText.setAttribute('x', String(gx0 - 6));
    fpText.setAttribute('y', String((Y(0) + Y(y0)) / 2 + 5));
    fpText.textContent = fp > 0.04 ? `+FP` : '';
    fnText.setAttribute('x', String(gx1 - 6));
    fnText.setAttribute('y', String((Y(1) + Y(y1)) / 2 + 5));
    fnText.textContent = fn > 0.04 ? `−FN` : '';
    const bx = X(1) + 24;
    brace.setAttribute('d', `M${bx - 6},${Y(y0)} L${bx},${Y(y0)} L${bx},${Y(y1)} L${bx - 6},${Y(y1)}`);
    brace.setAttribute('stroke', color);
    braceText.setAttribute('x', String(bx + 8));
    braceText.setAttribute('y', String((Y(y0) + Y(y1)) / 2 + 6));
    braceText.setAttribute('fill', color);
    braceText.textContent = `Δ = ${f2(delta)}`;
    setStats(readout, [
      [t('信号差 Δ', 'Signal gap Δ'), f2(delta)],
      [t('截距（被基线减掉）', 'Intercept (removed by baseline)'), f2(fp)],
      [t('奖励模型偏好', 'Reward model prefers'), delta > 0.005 ? t('正确答案', 'correct answer') : delta < -0.005 ? t('错误答案', 'wrong answer') : t('无偏好', 'neither')],
      [t('策略梯度的速度', 'Policy-gradient speed'), `×${f2(delta)}`],
    ]);
    svg.setAttribute('aria-label', t(
      `FP = ${f2(fp)}，FN = ${f2(fn)}：错误答案的期望奖励 ${f2(y0)}，正确答案 ${f2(y1)}，Δ = ${f2(delta)}`,
      `FP = ${f2(fp)}, FN = ${f2(fn)}: expected reward ${f2(y0)} for the wrong answer and ${f2(y1)} for the correct one, Δ = ${f2(delta)}`));
  }
  draw();
}

/* ---------- §3: live Monte Carlo of the two-action model ---------- */

// Same settings as scripts/plot_reward_noise.py: SGD on the logit, p0 = 0.1, 64 runs, GRPO lr 0.08,
// group-mean baseline lr 0.32 (the script's lr * 4). A fixed seed gives common random numbers, so curves
// move smoothly as the sliders change instead of jumping with fresh noise.
const STEPS = 800;
const RUNS = 64;
const TARGET = 0.95;

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let r = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function simulate(fp: number, fn: number, G: number, grpo: boolean, seed: number) {
  const rand = mulberry32(seed);
  const lr = grpo ? 0.08 : 0.32;
  const theta = new Float64Array(RUNS).fill(logit(0.1));
  const a = new Float64Array(G);
  const R = new Float64Array(G);
  const mean = new Float64Array(STEPS);
  for (let s = 0; s < STEPS; s++) {
    let sum = 0;
    for (let k = 0; k < RUNS; k++) {
      const p = sig(theta[k]);
      let rm = 0;
      for (let i = 0; i < G; i++) {
        a[i] = rand() < p ? 1 : 0;
        R[i] = rand() < (a[i] ? 1 - fn : fp) ? 1 : 0;
        rm += R[i];
      }
      rm /= G;
      let sd = 1;
      if (grpo) {
        let v = 0;
        for (let i = 0; i < G; i++) v += (R[i] - rm) ** 2;
        sd = Math.sqrt(v / G) + 1e-4;
      }
      let grad = 0;
      for (let i = 0; i < G; i++) grad += ((R[i] - rm) / sd) * (a[i] - p);
      theta[k] = clamp(theta[k] + (lr * grad) / G, -12, 12);
      sum += sig(theta[k]);
    }
    mean[s] = sum / RUNS;
  }
  return mean;
}

const hitStep = (traj: Float64Array) => {
  const i = traj.findIndex((p) => p >= TARGET);
  return i < 0 ? null : i + 1;
};

export function mountRnCurves(root: HTMLElement) {
  let fp = 0.3;
  let fn = 0;
  let G = 8;
  let seed = 7;

  root.replaceChildren();
  const fig = htmlEl('figure', 'w-figure', root);
  const controls = htmlEl('div', 'w-controls', fig);
  slider(controls, t('假阳性 FP', 'False positive FP'), 0, 0.6, 0.05, fp, (v) => { fp = v; schedule(); });
  slider(controls, t('假阴性 FN', 'False negative FN'), 0, 0.6, 0.05, fn, (v) => { fn = v; schedule(); });
  segmented(controls, t('组大小 G', 'Group size G'), [['2', '2'], ['4', '4'], ['8', '8'], ['16', '16'], ['32', '32']], '8',
    (v) => { G = +v; schedule(); });
  const btnRow = htmlEl('div', 'w-row', controls);
  htmlEl('span', 'w-label', btnRow, '');
  const replay = htmlEl('button', 'w-btn', btnRow, t('换一组随机数重跑', 'Rerun with new randomness'));
  replay.type = 'button';
  replay.addEventListener('click', () => { seed += 1; compute(); reveal(); });

  const ch = makeChart(fig,
    { min: 0, max: STEPS, ticks: [0, 200, 400, 600, 800], label: t('训练步数', 'training step') },
    { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: 'P(correct)' }, 520, 320, 16);
  const { svg, X, Y } = ch;
  const clipId = `rnclip${Math.random().toString(36).slice(2, 8)}`;
  const clipRect = svgEl('rect', { x: 0, y: 0, width: ch.w, height: ch.h }, svgEl('clipPath', { id: clipId }, svgEl('defs', {}, svg)));
  svgEl('line', { x1: X(0), x2: X(STEPS), y1: Y(TARGET), y2: Y(TARGET), stroke: GRAY, 'stroke-dasharray': '2 4' }, svg);
  svgEl('text', { x: X(STEPS) - 4, y: Y(TARGET) + 18, 'text-anchor': 'end', fill: LABEL }, svg).textContent = 'P = 0.95';
  const g = svgEl('g', { 'clip-path': `url(#${clipId})`, fill: 'none', 'stroke-linejoin': 'round' }, svg);
  const paths = {
    pgClean: svgEl('path', { stroke: TEAL, 'stroke-width': 1.8, 'stroke-dasharray': '6 5', opacity: 0.75 }, g),
    grpoClean: svgEl('path', { stroke: BLUE, 'stroke-width': 1.8, 'stroke-dasharray': '6 5', opacity: 0.75 }, g),
    pg: svgEl('path', { stroke: TEAL, 'stroke-width': 3 }, g),
    grpo: svgEl('path', { stroke: BLUE, 'stroke-width': 3 }, g),
  };

  const readout = htmlEl('div', 'w-readout', fig);
  legend(fig, [
    [t('组均值基线（带噪）', 'group-mean baseline (noisy)'), TEAL],
    [t('GRPO（带噪）', 'GRPO (noisy)'), BLUE],
    [t('干净奖励', 'clean reward'), GRAY, true],
  ]);
  htmlEl('figcaption', '', fig, t(
    '在你的浏览器里实时模拟双动作模型：64 次运行取平均，从 p = 0.1 出发，学习率等设置与上图相同（两种算法的学习率不同，所以只比较各自相对干净奖励慢了多少倍）。实线是当前噪声，虚线是同一算法在干净奖励下的结果。组均值基线正好慢 1/Δ 倍（结论 2）。GRPO 也接近 1/Δ：组内标准差里包含噪声本身，除以它抵消不了噪声；有 FN 时还要再慢一点。',
    'A live simulation of the two-action model in your browser: mean of 64 runs from p = 0.1, same settings as the figure above (the two algorithms use different learning rates, so compare each one with its own clean run). Solid lines use the current noise, dashed lines the same algorithm on clean reward. The group-mean baseline is slower by exactly 1/Δ (Result 2). GRPO is also close to 1/Δ: the group std includes the noise itself, so dividing by it does not cancel the noise, and with FN it is a little slower still.'));

  let curves: Record<keyof typeof paths, Float64Array> | null = null;
  function compute() {
    curves = {
      pgClean: simulate(0, 0, G, false, seed),
      grpoClean: simulate(0, 0, G, true, seed),
      pg: simulate(fp, fn, G, false, seed),
      grpo: simulate(fp, fn, G, true, seed),
    };
    const stride = 4;
    for (const key of Object.keys(paths) as (keyof typeof paths)[]) {
      const pts: [number, number][] = [[0, 0.1]];
      const c = curves[key];
      for (let s = stride - 1; s < STEPS; s += stride) pts.push([s + 1, c[s]]);
      paths[key].setAttribute('d', ch.path(pts));
    }
    const delta = 1 - fp - fn;
    const fmtSteps = (n: number | null) => (n === null ? t('800 步内未到', 'not within 800') : t(`${n} 步`, `${n} steps`));
    const ratio = (a: number | null, b: number | null) => (a && b ? ` (×${(b / a).toFixed(1)})` : '');
    const [pc, pn, gc, gn] = [hitStep(curves.pgClean), hitStep(curves.pg), hitStep(curves.grpoClean), hitStep(curves.grpo)];
    setStats(readout, [
      [t('信号差 Δ', 'Signal gap Δ'), `${f2(delta)}${delta > 0.005 ? t(`，1/Δ = ${(1 / delta).toFixed(1)}`, `, 1/Δ = ${(1 / delta).toFixed(1)}`) : ''}`],
      [t('组均值基线到 0.95', 'Group-mean baseline to 0.95'), `${fmtSteps(pn)}${ratio(pc, pn)}`],
      [t('GRPO 到 0.95', 'GRPO to 0.95'), `${fmtSteps(gn)}${ratio(gc, gn)}`],
      [t('干净奖励下（基线 / GRPO）', 'Clean reward (baseline / GRPO)'), `${pc ?? '—'} / ${gc ?? '—'}`],
    ]);
    svg.setAttribute('aria-label', t(
      `FP = ${f2(fp)}，FN = ${f2(fn)}，G = ${G}：组均值基线 ${fmtSteps(pn)}到 0.95，GRPO ${fmtSteps(gn)}`,
      `FP = ${f2(fp)}, FN = ${f2(fn)}, G = ${G}: group-mean baseline reaches 0.95 in ${fmtSteps(pn)}, GRPO in ${fmtSteps(gn)}`));
  }

  let pending = false;
  function schedule() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; compute(); });
  }

  // Curves draw from left to right like training progress: on first view and on every rerun.
  let anim = 0;
  function reveal() {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    cancelAnimationFrame(anim);
    const start = performance.now();
    const left = X(0);
    const full = ch.w;
    const tick = (now: number) => {
      const k = Math.min(1, (now - start) / 1400);
      const e = 1 - (1 - k) ** 2;
      clipRect.setAttribute('width', String(left + e * (full - left)));
      if (k < 1) anim = requestAnimationFrame(tick);
    };
    clipRect.setAttribute('width', String(left));
    anim = requestAnimationFrame(tick);
  }

  compute();
  if ('IntersectionObserver' in window) {
    clipRect.setAttribute('width', String(X(0)));
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); reveal(); }
    }, { threshold: 0.35 });
    io.observe(svg);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { io.disconnect(); clipRect.setAttribute('width', String(ch.w)); }
  }
}

/* ---------- §4.2: GRPO + KL, push vs pull and where training settles ---------- */

const P_REF = 0.1;
const TH0 = logit(P_REF);

// Reward push on the logit (common factor p(1-p) dropped): Δ/s(p) for GRPO (G → ∞), Δ for raw reward.
function push(p: number, fp: number, fn: number, grpo: boolean) {
  const d = 1 - fp - fn;
  if (!grpo) return d;
  const m = fp + d * p;
  return d / Math.sqrt(Math.max(m * (1 - m), 1e-12));
}

// The expected dynamics start at p_ref and climb until push = pull; no crossing means p saturates to 1.
function settle(fp: number, fn: number, beta: number, grpo: boolean) {
  if (!grpo) return sig(TH0 + (1 - fp - fn) / beta);
  const f = (th: number) => push(sig(th), fp, fn, true) - beta * (th - TH0);
  const h = 0.02;
  for (let th = TH0; th < TH0 + 30; th += h) {
    if (f(th + h) < 0) {
      let lo = th;
      let hi = th + h;
      for (let i = 0; i < 40; i++) {
        const mid = (lo + hi) / 2;
        if (f(mid) > 0) lo = mid; else hi = mid;
      }
      return sig((lo + hi) / 2);
    }
  }
  return 1;
}

export function mountRnKl(root: HTMLElement) {
  let fp = 0.2;
  let fn = 0;
  let beta = 0.5;
  const B0 = 0.2;
  const B1 = 3;

  root.replaceChildren();
  const fig = htmlEl('figure', 'w-figure', root);
  const controls = htmlEl('div', 'w-controls', fig);
  const sBeta = slider(controls, t('KL 系数 β', 'KL coefficient β'), Math.log10(B0), Math.log10(B1), 0.005, Math.log10(beta), (v) => {
    beta = 10 ** v;
    sBeta.out.textContent = f2(beta);
    draw();
  });
  sBeta.out.textContent = f2(beta);
  slider(controls, t('假阳性 FP', 'False positive FP'), 0, 0.45, 0.01, fp, (v) => { fp = v; draw(); });
  slider(controls, t('假阴性 FN', 'False negative FN'), 0, 0.45, 0.01, fn, (v) => { fn = v; draw(); });

  const two = htmlEl('div', 'w-two', fig);
  const left = htmlEl('div', '', two);
  const right = htmlEl('div', '', two);
  htmlEl('div', 'w-chart-title', left, t('当前 β 下的推力与拉力', 'Push and pull at the current β'));
  htmlEl('div', 'w-chart-title', right, t('训练停在哪里', 'Where training settles'));
  const YMAX = 5;
  const A = makeChart(left,
    { min: P_REF, max: 1, ticks: [0.1, 0.4, 0.7, 1], label: 'p = P(correct)' },
    { min: 0, max: YMAX, ticks: [0, 1, 2, 3, 4, 5], label: t('对 logit 的推/拉', 'push / pull on the logit') }, 380, 310, 15);
  const Bc = makeChart(right,
    { min: B0, max: B1, log: true, ticks: [0.2, 0.5, 1, 2, 3], label: t('KL 系数 β（对数）', 'KL coefficient β (log)') },
    { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: t('终点 p*', 'settled p*') }, 380, 310, 15);

  const aRaw = svgEl('path', { fill: 'none', stroke: GRAY, 'stroke-width': 2, 'stroke-dasharray': '6 5' }, A.svg);
  const aPull = svgEl('path', { fill: 'none', stroke: ORANGE, 'stroke-width': 2.6 }, A.svg);
  const aPush = svgEl('path', { fill: 'none', stroke: BLUE, 'stroke-width': 3 }, A.svg);
  const aDrop = svgEl('line', { stroke: BLUE, 'stroke-width': 1.4, 'stroke-dasharray': '3 4' }, A.svg);
  const aDot = svgEl('circle', { r: 6, fill: BLUE, stroke: '#fff', 'stroke-width': 2 }, A.svg);
  const aNote = svgEl('text', { fill: BLUE }, A.svg);

  const bClean = svgEl('path', { fill: 'none', stroke: INK, 'stroke-width': 1.4, opacity: 0.35 }, Bc.svg);
  const bRaw = svgEl('path', { fill: 'none', stroke: GRAY, 'stroke-width': 2, 'stroke-dasharray': '6 5' }, Bc.svg);
  const bGrpo = svgEl('path', { fill: 'none', stroke: BLUE, 'stroke-width': 3 }, Bc.svg);
  const bNow = svgEl('line', { stroke: INK, 'stroke-width': 1, opacity: 0.5 }, Bc.svg);
  const bDotRaw = svgEl('circle', { r: 5, fill: '#fff', stroke: GRAY, 'stroke-width': 2 }, Bc.svg);
  const bDot = svgEl('circle', { r: 6, fill: BLUE, stroke: '#fff', 'stroke-width': 2 }, Bc.svg);

  const readout = htmlEl('div', 'w-readout', fig);
  legend(fig, [
    [t('GRPO 推力 Δ/s(p)', 'GRPO push Δ/s(p)'), BLUE],
    [t('KL 拉力 β(θ − θ_ref)', 'KL pull β(θ − θ_ref)'), ORANGE],
    [t('原始奖励推力 Δ', 'raw-reward push Δ'), GRAY, true],
    [t('GRPO，干净奖励', 'GRPO, clean reward'), 'rgba(35,38,44,.35)'],
  ]);
  htmlEl('figcaption', '', fig, t(
    '左：策略从 p_ref = 0.1 出发往上走，直到奖励推力等于 KL 拉力（两边都去掉了公共因子 p(1−p)）。FN = 0 时，组内标准差 s 在 p → 1 时趋于零，推力冲向无穷；β 小时两条线不相交，策略饱和到 1。把 FN 调高一点，推力就有了上限。右：终点随 β 的变化（G → ∞）。原始奖励只看 Δ，交换 FP 和 FN 不改变灰线，但会改变蓝线。',
    'Left: the policy starts at p_ref = 0.1 and climbs until the reward push equals the KL pull (both with the common factor p(1−p) removed). With FN = 0 the group std s goes to zero as p → 1 and the push shoots to infinity; for small β the curves never meet and the policy saturates at 1. Raise FN a little and the push becomes bounded. Right: the settled point against β (G → ∞). Raw reward depends only on Δ, so swapping FP and FN leaves the gray curve alone but moves the blue one.'));

  const ps = Array.from({ length: 500 }, (_, i) => P_REF + (1 - P_REF) * (1 - (1 - i / 499) ** 2) * 0.9995);
  const betas = Array.from({ length: 90 }, (_, i) => B0 * (B1 / B0) ** (i / 89));

  function draw() {
    const delta = 1 - fp - fn;
    aPush.setAttribute('d', A.path(ps.map((p) => [p, push(p, fp, fn, true)])));
    aRaw.setAttribute('d', A.path(ps.map((p) => [p, delta])));
    aPull.setAttribute('d', A.path(ps.map((p) => [p, beta * (logit(p) - TH0)])));
    const pStar = settle(fp, fn, beta, true);
    const pRaw = settle(fp, fn, beta, false);
    const saturated = pStar >= 1 - 1e-9;
    aDot.setAttribute('visibility', saturated ? 'hidden' : 'visible');
    aDrop.setAttribute('visibility', saturated ? 'hidden' : 'visible');
    if (!saturated) {
      const yv = Math.min(YMAX, beta * (logit(pStar) - TH0));
      aDot.setAttribute('cx', String(A.X(pStar)));
      aDot.setAttribute('cy', String(A.Y(yv)));
      Object.entries({ x1: A.X(pStar), x2: A.X(pStar), y1: A.Y(yv), y2: A.Y(0) }).forEach(([k, v]) => aDrop.setAttribute(k, String(v)));
    }
    aNote.setAttribute('x', String(A.X(P_REF) + 10));
    aNote.setAttribute('y', String(A.m.t + 20));
    aNote.textContent = saturated ? t('推力始终更大：p → 1', 'push always wins: p → 1') : `p* = ${f2(pStar)}`;

    bClean.setAttribute('d', Bc.path(betas.map((b) => [b, settle(0, 0, b, true)])));
    bRaw.setAttribute('d', Bc.path(betas.map((b) => [b, settle(fp, fn, b, false)])));
    bGrpo.setAttribute('d', Bc.path(betas.map((b) => [b, settle(fp, fn, b, true)])));
    Object.entries({ x1: Bc.X(beta), x2: Bc.X(beta), y1: Bc.Y(0), y2: Bc.Y(1) }).forEach(([k, v]) => bNow.setAttribute(k, String(v)));
    bDot.setAttribute('cx', String(Bc.X(beta)));
    bDot.setAttribute('cy', String(Bc.Y(pStar)));
    bDotRaw.setAttribute('cx', String(Bc.X(beta)));
    bDotRaw.setAttribute('cy', String(Bc.Y(pRaw)));

    const sFloor = Math.sqrt(fn * (1 - fn));
    setStats(readout, [
      [t('GRPO 终点 p*', 'GRPO settles at p*'), saturated ? t('1（饱和）', '1 (saturated)') : f2(pStar)],
      [t('原始奖励终点', 'Raw reward settles at'), f2(pRaw)],
      [t('等效 KL 系数 β/Δ', 'Effective KL β/Δ'), f2(beta / delta)],
      [t('p → 1 时组内标准差', 'Group std as p → 1'), fn > 0.005 ? `√(FN(1−FN)) = ${f2(sFloor)}` : t('→ 0（推力无界）', '→ 0 (push unbounded)')],
    ]);
    A.svg.setAttribute('aria-label', t(
      `β = ${f2(beta)}，FP = ${f2(fp)}，FN = ${f2(fn)}：GRPO 终点 ${saturated ? '饱和到 1' : f2(pStar)}，原始奖励终点 ${f2(pRaw)}`,
      `β = ${f2(beta)}, FP = ${f2(fp)}, FN = ${f2(fn)}: GRPO settles at ${saturated ? '1 (saturated)' : f2(pStar)}, raw reward at ${f2(pRaw)}`));
    Bc.svg.setAttribute('aria-label', A.svg.getAttribute('aria-label')!);
  }
  draw();
}
