// Shared building blocks for interactive figures (sliders, segmented controls, SVG helpers).

export const SVG = 'http://www.w3.org/2000/svg';
export const zh = () => document.documentElement.lang.startsWith('zh');
export const t = (zhText: string, enText: string) => (zh() ? zhText : enText);
export const f2 = (x: number) => (Math.abs(x) < 0.005 ? '0.00' : x.toFixed(2));

export const GRAY = '#83909e';
export const GRID = '#e3e7ee';

let uid = 0;
export const nextId = () => `w${++uid}`;

export function svgEl<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, parent?: Element) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

export function htmlEl<K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, parent?: Element, text?: string) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  parent?.appendChild(node);
  return node;
}

export function segmented<T extends string>(parent: Element, label: string, options: [T, string][], value: T, onChange: (v: T) => void) {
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

export function slider(parent: Element, label: string, min: number, max: number, step: number, value: number, onInput: (v: number) => void) {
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

export function setStats(readout: HTMLElement, rows: [string, string][]) {
  readout.replaceChildren(...rows.map(([k, v]) => {
    const div = htmlEl('div', 'w-stat');
    htmlEl('span', 'w-stat-k', div, k);
    htmlEl('span', 'w-stat-v', div, v);
    return div;
  }));
}

export function arrowMarker(svg: SVGSVGElement, color: string) {
  const id = nextId();
  const defs = svg.querySelector('defs') ?? svgEl('defs', {}, svg);
  const m = svgEl('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
  svgEl('path', { d: 'M0,0 L10,5 L0,10 z', fill: color }, m);
  return `url(#${id})`;
}

