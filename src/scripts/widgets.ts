// Interactive figures for articles. Markdown places <div class="widget" data-widget="...">;
// anything inside it is a static fallback that gets replaced when the script runs.

type Vec = [number, number];
type Ruler = 'l2' | 'linf' | 'l1' | 'w';
type Rule = 'hard' | 'pen';

const SVG = 'http://www.w3.org/2000/svg';
const zh = () => document.documentElement.lang.startsWith('zh');
const t = (zhText: string, enText: string) => (zh() ? zhText : enText);
const f2 = (x: number) => (Math.abs(x) < 0.005 ? '0.00' : x.toFixed(2));

const COLORS: Record<Ruler, string> = { l2: '#3852c4', linf: '#138579', l1: '#b17624', w: '#8a4fbf' };
const GRAY = '#83909e';
const GRID = '#e3e7ee';

let uid = 0;

function svgEl<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, parent?: Element) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

function htmlEl<K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, parent?: Element, text?: string) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  parent?.appendChild(node);
  return node;
}

function segmented<T extends string>(parent: Element, label: string, options: [T, string][], value: T, onChange: (v: T) => void) {
  const row = htmlEl('div', 'w-row', parent);
  htmlEl('span', 'w-label', row, label);
  const group = htmlEl('div', 'w-seg', row);
  group.setAttribute('role', 'radiogroup');
  group.setAttribute('aria-label', label);
  const buttons = options.map(([v, text]) => {
    const b = htmlEl('button', '', group, text);
    b.type = 'button';
    b.setAttribute('role', 'radio');
    b.addEventListener('click', () => select(v));
    return [v, b] as const;
  });
  function select(v: T) {
    for (const [bv, b] of buttons) b.setAttribute('aria-checked', String(bv === v));
    onChange(v);
  }
  for (const [bv, b] of buttons) b.setAttribute('aria-checked', String(bv === value));
  return row;
}

function slider(parent: Element, label: string, min: number, max: number, step: number, value: number, onInput: (v: number) => void) {
  const row = htmlEl('label', 'w-row', parent);
  const name = htmlEl('span', 'w-label', row, label);
  const input = htmlEl('input', 'w-range', row);
  Object.assign(input, { type: 'range', min: String(min), max: String(max), step: String(step), value: String(value) });
  const out = htmlEl('output', 'w-value', row, f2(value));
  input.addEventListener('input', () => {
    out.textContent = f2(+input.value);
    onInput(+input.value);
  });
  return { row, name, input, out };
}

/* ---------- Widget 1: steepest-descent step under a chosen ruler ---------- */

function dualAndDir(g: Vec, ruler: Ruler, D: Vec): { dual: number; d: Vec } {
  const [a, b] = g;
  if (a === 0 && b === 0) return { dual: 0, d: [0, 0] };
  switch (ruler) {
    case 'l2': {
      const n = Math.hypot(a, b);
      return { dual: n, d: [-a / n, -b / n] };
    }
    case 'linf':
      return { dual: Math.abs(a) + Math.abs(b), d: [-Math.sign(a), -Math.sign(b)] };
    case 'l1':
      return Math.abs(a) >= Math.abs(b)
        ? { dual: Math.abs(a), d: [-Math.sign(a), 0] }
        : { dual: Math.abs(b), d: [0, -Math.sign(b)] };
    case 'w': {
      const n = Math.sqrt((a * a) / D[0] + (b * b) / D[1]);
      return { dual: n, d: [-a / D[0] / n, -b / D[1] / n] };
    }
  }
}

function ballPoints(ruler: Ruler, rho: number, D: Vec): Vec[] {
  if (ruler === 'linf') return [[rho, rho], [-rho, rho], [-rho, -rho], [rho, -rho]];
  if (ruler === 'l1') return [[rho, 0], [0, rho], [-rho, 0], [0, -rho]];
  const [sx, sy] = ruler === 'w' ? [rho / Math.sqrt(D[0]), rho / Math.sqrt(D[1])] : [rho, rho];
  return Array.from({ length: 120 }, (_, i) => {
    const th = (2 * Math.PI * i) / 120;
    return [sx * Math.cos(th), sy * Math.sin(th)] as Vec;
  });
}

function mountSteepest(root: HTMLElement) {
  const S = 100; // svg units per math unit
  const R = 2.2; // visible half-width in math units
  const P = (v: Vec) => [v[0] * S, -v[1] * S]; // math -> svg (y up)
  const id = `w${++uid}`;

  let g: Vec = [0.9, 1.2];
  let ruler: Ruler = 'l2';
  let rule: Rule = 'hard';
  let lr = 1;
  const D: Vec = [9, 4];

  root.replaceChildren();
  const fig = htmlEl('figure', 'w-figure', root);
  const controls = htmlEl('div', 'w-controls', fig);

  segmented<Ruler>(controls, t('尺子', 'Ruler'),
    [['l2', 'L2'], ['linf', 'L∞'], ['l1', 'L1'], ['w', t('加权 L2', 'Weighted L2')]],
    ruler, (v) => { ruler = v; weightRows.forEach((r) => (r.hidden = v !== 'w')); draw(); });
  const weightRows = [
    slider(controls, 'D₁', 0.25, 9, 0.25, D[0], (v) => { D[0] = v; draw(); }).row,
    slider(controls, 'D₂', 0.25, 9, 0.25, D[1], (v) => { D[1] = v; draw(); }).row,
  ];
  weightRows.forEach((r) => (r.hidden = true));
  segmented<Rule>(controls, t('步长规则', 'Step rule'),
    [['hard', t('硬预算', 'Hard budget')], ['pen', t('惩罚', 'Penalty')]],
    rule, (v) => {
      rule = v;
      // Each rule gets a default that keeps the step on screen: r = 1 for hard, η = 0.4 for penalty.
      lr = v === 'hard' ? 1 : 0.4;
      lrSlider.input.value = String(lr);
      lrSlider.out.textContent = f2(lr);
      lrSlider.name.textContent = lrLabel();
      draw();
    });
  const lrLabel = () => (rule === 'hard' ? t('学习率 r', 'Learning rate r') : t('学习率 η', 'Learning rate η'));
  const lrSlider = slider(controls, lrLabel(), 0.05, 1.5, 0.05, lr, (v) => { lr = v; draw(); });

  const svg = svgEl('svg', { viewBox: `${-R * S} ${-R * S} ${2 * R * S} ${2 * R * S}`, class: 'w-plot', role: 'img' }, fig);
  const defs = svgEl('defs', {}, svg);
  for (const [name, color] of [['g', GRAY], ['d', COLORS.l2]] as const) {
    const m = svgEl('marker', { id: `${id}-${name}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
    svgEl('path', { d: 'M0,0 L10,5 L0,10 z', fill: color, class: `w-head-${name}` }, m);
  }
  for (let k = -2; k <= 2; k++) {
    svgEl('line', { x1: k * S, y1: -R * S, x2: k * S, y2: R * S, stroke: GRID, 'stroke-width': k === 0 ? 0 : 1 }, svg);
    svgEl('line', { x1: -R * S, y1: k * S, x2: R * S, y2: k * S, stroke: GRID, 'stroke-width': k === 0 ? 0 : 1 }, svg);
  }
  svgEl('line', { x1: -R * S, y1: 0, x2: R * S, y2: 0, stroke: GRAY, 'stroke-width': 1 }, svg);
  svgEl('line', { x1: 0, y1: -R * S, x2: 0, y2: R * S, stroke: GRAY, 'stroke-width': 1 }, svg);
  const level = svgEl('line', { stroke: GRAY, 'stroke-width': 1.2, 'stroke-dasharray': '5 5' }, svg);
  const ball = svgEl('polygon', { fill: 'none', 'stroke-width': 2.4 }, svg);
  const gArrow = svgEl('line', { stroke: GRAY, 'stroke-width': 3, 'marker-end': `url(#${id}-g)` }, svg);
  const dArrow = svgEl('line', { 'stroke-width': 4, 'marker-end': `url(#${id}-d)` }, svg);
  const gLabel = svgEl('text', { class: 'w-svg-label', fill: '#667080' }, svg);
  gLabel.textContent = 'g';
  const dLabel = svgEl('text', { class: 'w-svg-label' }, svg);
  dLabel.textContent = 'Δ';
  const handle = svgEl('circle', { r: 16, fill: GRAY, 'fill-opacity': 0.18, stroke: GRAY, 'stroke-width': 1.5, class: 'w-handle' }, svg);

  const readout = htmlEl('div', 'w-readout', fig);
  htmlEl('figcaption', '', fig, t(
    '图 4（可交互）。拖动灰色箭头改变梯度 g。蓝色箭头是这一步 Δ，彩色轮廓是 Δ 所在的那个范数球，虚线是经过 Δ 的等值线。换尺子，方向会变；拖学习率，只有长度会变；把梯度拉长，惩罚式的步子跟着变长，硬预算不变。',
    'Figure 4 (interactive). Drag the gray arrow to change the gradient g. The colored arrow is the step Δ, the colored outline is the norm ball Δ lies on, and the dashed line is the level set through Δ. Change the ruler and the direction changes; move the learning rate and only the length changes; stretch the gradient and the penalty step grows while the hard-budget step does not.'));

  function draw() {
    const { dual, d } = dualAndDir(g, ruler, D);
    const len = rule === 'hard' ? lr : lr * dual;
    const step: Vec = [len * d[0], len * d[1]];
    const color = COLORS[ruler];

    ball.setAttribute('points', ballPoints(ruler, len, D).map((v) => P(v).join(',')).join(' '));
    ball.setAttribute('stroke', color);
    const [gx, gy] = P(g);
    Object.entries({ x1: 0, y1: 0, x2: gx, y2: gy }).forEach(([k, v]) => gArrow.setAttribute(k, String(v)));
    handle.setAttribute('cx', String(gx));
    handle.setAttribute('cy', String(gy));
    gLabel.setAttribute('x', String(gx + 14));
    gLabel.setAttribute('y', String(gy - 10));

    const [dx, dy] = P(step);
    Object.entries({ x1: 0, y1: 0, x2: dx, y2: dy }).forEach(([k, v]) => dArrow.setAttribute(k, String(v)));
    dArrow.setAttribute('stroke', color);
    (defs.querySelector('.w-head-d') as SVGPathElement).setAttribute('fill', color);
    dArrow.style.display = len > 0.001 ? '' : 'none';
    dLabel.setAttribute('x', String(dx - 24));
    dLabel.setAttribute('y', String(dy + 26));
    dLabel.setAttribute('fill', color);

    const gn = Math.hypot(g[0], g[1]);
    if (gn > 0) {
      const u: Vec = [-g[1] / gn, g[0] / gn];
      const a = P([step[0] - 5 * u[0], step[1] - 5 * u[1]]);
      const b = P([step[0] + 5 * u[0], step[1] + 5 * u[1]]);
      Object.entries({ x1: a[0], y1: a[1], x2: b[0], y2: b[1] }).forEach(([k, v]) => level.setAttribute(k, String(v)));
    }

    const rows: [string, string][] = [
      ['g', `(${f2(g[0])}, ${f2(g[1])})`],
      [t('对偶范数 ‖g‖*', 'Dual norm ‖g‖*'), f2(dual)],
      ['Δ', `(${f2(step[0])}, ${f2(step[1])})`],
      [t('步长（用这把尺子量）', 'Step length (this ruler)'), rule === 'hard' ? `r = ${f2(len)}` : `η‖g‖* = ${f2(len)}`],
      [t('一阶变化 ⟨g, Δ⟩', 'First-order change ⟨g, Δ⟩'), f2(-len * dual)],
    ];
    readout.replaceChildren(...rows.map(([k, v]) => {
      const div = htmlEl('div', 'w-stat');
      htmlEl('span', 'w-stat-k', div, k);
      htmlEl('span', 'w-stat-v', div, v);
      return div;
    }));
    svg.setAttribute('aria-label', t(
      `梯度 g = (${f2(g[0])}, ${f2(g[1])})，最优步 Δ = (${f2(step[0])}, ${f2(step[1])})`,
      `Gradient g = (${f2(g[0])}, ${f2(g[1])}); optimal step Δ = (${f2(step[0])}, ${f2(step[1])})`));
  }

  function setFromPointer(e: PointerEvent) {
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const m = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    const clamp = (x: number) => Math.max(-2, Math.min(2, Math.round(x * 20) / 20));
    g = [clamp(m.x / S), clamp(-m.y / S)];
    draw();
  }
  let dragging = false;
  // Touch drags start only on the handle so the page can still scroll; a mouse can click anywhere.
  svg.addEventListener('pointerdown', (e) => {
    if (e.pointerType !== 'mouse' && e.target !== handle) return;
    dragging = true;
    svg.setPointerCapture(e.pointerId);
    setFromPointer(e);
    e.preventDefault();
  });
  svg.addEventListener('pointermove', (e) => dragging && setFromPointer(e));
  const stop = () => (dragging = false);
  svg.addEventListener('pointerup', stop);
  svg.addEventListener('pointercancel', stop);

  draw();
}

/* ---------- Widget 2: singular values of Frobenius vs spectral steps ---------- */

function mountSingular(root: HTMLElement) {
  const sig = [3, 1, 0.3];
  root.replaceChildren();
  const fig = htmlEl('figure', 'w-figure', root);
  const controls = htmlEl('div', 'w-controls', fig);
  sig.forEach((v, i) => slider(controls, `σ${'₁₂₃'[i]}`, 0, 3, 0.05, v, (x) => { sig[i] = x; draw(); }));

  const W = 640, H = 250, base = 200, top = 40;
  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'w-plot w-plot-wide', role: 'img' }, fig);
  const groups = [
    { title: t('G 的奇异值', 'Singular values of G'), color: GRAY, max: 3 },
    { title: t('Frobenius 步', 'Frobenius step'), color: COLORS.l2, max: 1 },
    { title: t('谱范数步', 'Spectral step'), color: COLORS.linf, max: 1 },
  ];
  svgEl('line', { x1: 10, y1: base, x2: W - 10, y2: base, stroke: GRAY, 'stroke-width': 1 }, svg);
  const bars = groups.map((grp, gi) => {
    const x0 = 20 + gi * 210;
    const title = svgEl('text', { x: x0 + 90, y: base + 32, 'text-anchor': 'middle', class: 'w-svg-small', fill: '#4b5260' }, svg);
    title.textContent = grp.title;
    return [0, 1, 2].map((i) => {
      const x = x0 + 18 + i * 54;
      const rect = svgEl('rect', { x, width: 38, fill: grp.color, rx: 2 }, svg);
      const val = svgEl('text', { x: x + 19, 'text-anchor': 'middle', class: 'w-svg-small', fill: '#4b5260' }, svg);
      return { rect, val, max: grp.max };
    });
  });
  const readout = htmlEl('div', 'w-readout', fig);
  htmlEl('figcaption', '', fig, t(
    '图 7（可交互）。半径为一时，两把尺子对同一个梯度 G 给出的步，按奇异值画出。Frobenius 步保留奇异值之间的比例，谱范数步把每个非零奇异值都换成 1。试试把 σ₃ 拉到很小：Frobenius 几乎不在这个方向上走，谱范数步仍然走满一个单位，直到它恰好为零。',
    'Figure 7 (interactive). The radius-one steps the two rulers take for the same gradient G, drawn by singular value. The Frobenius step keeps the ratios between singular values; the spectral step sets every nonzero singular value to 1. Try shrinking σ₃: the Frobenius step barely moves in that direction, while the spectral step still moves a full unit until σ₃ is exactly zero.'));

  function draw() {
    const fro = Math.hypot(...sig);
    const nuc = sig.reduce((a, b) => a + b, 0);
    const values = [sig, sig.map((s) => (fro > 0 ? s / fro : 0)), sig.map((s) => (s > 0 ? 1 : 0))];
    bars.forEach((grp, gi) => grp.forEach(({ rect, val, max }, i) => {
      const h = ((base - top) * values[gi][i]) / max;
      rect.setAttribute('y', String(base - h));
      rect.setAttribute('height', String(h));
      val.setAttribute('y', String(base - h - 8));
      val.textContent = f2(values[gi][i]);
    }));
    const rows: [string, string][] = [
      [t('Frobenius 的一阶下降 ‖G‖_F', 'Frobenius first-order decrease ‖G‖_F'), f2(fro)],
      [t('谱范数的一阶下降 Σσᵢ', 'Spectral first-order decrease Σσᵢ'), f2(nuc)],
    ];
    readout.replaceChildren(...rows.map(([k, v]) => {
      const div = htmlEl('div', 'w-stat');
      htmlEl('span', 'w-stat-k', div, k);
      htmlEl('span', 'w-stat-v', div, v);
      return div;
    }));
    svg.setAttribute('aria-label', t(
      `奇异值 ${sig.map(f2).join('、')}；Frobenius 步 ${values[1].map(f2).join('、')}；谱范数步 ${values[2].map(f2).join('、')}`,
      `Singular values ${sig.map(f2).join(', ')}; Frobenius step ${values[1].map(f2).join(', ')}; spectral step ${values[2].map(f2).join(', ')}`));
  }
  draw();
}

const registry: Record<string, (root: HTMLElement) => void> = { steepest: mountSteepest, singular: mountSingular };

export function mountWidgets() {
  document.querySelectorAll<HTMLElement>('.widget[data-widget]').forEach((root) => registry[root.dataset.widget!]?.(root));
}
