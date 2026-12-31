/** Animation kit. A widget is a pure function (state, step, t) -> markup, so it can be scrubbed, tested and re-run. */
export type State = Record<string, any>;
export type Control =
  | { k: string; type: 'range'; label: string; min: number; max: number; step?: number; v: number; f?: (v: number) => string }
  | { k: string; type: 'select'; label: string; v: string; opts: [string, string][] }
  | { k: string; type: 'text'; label: string; v: string; wide?: boolean }
  | { k: string; type: 'check'; label: string; v: boolean };
export interface Viz {
  title: string;
  controls?: Control[];
  /** number of steps; 1 means there is nothing to play */
  steps?: (s: State) => number;
  ms?: number;
  start?: number;
  draw: (s: State, step: number, t: number) => string;
  /** one line describing the current step */
  say?: (s: State, step: number) => string;
  /** films only: seconds of every scene. A film plays by itself while it is on screen, and t is not eased. */
  film?: (s: State) => number[];
  /** films only: the lecture slides it follows */
  src?: string;
  /** pointer position in SVG units, for draggable widgets */
  drag?: (s: State, x: number, y: number, first: boolean) => void;
}
export const esc = (x: unknown) => String(x).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
export const f = (x: number, d = 2) => (x === -Infinity ? '−∞' : x === Infinity ? '∞' : (Object.is(+x.toFixed(d), -0) ? (0).toFixed(d) : x.toFixed(d)).replace('-', '−'));
export const big = (x: number) => { const a = Math.abs(x); return a >= 1e15 ? x.toExponential(1).replace('e+', '×10^') : a >= 1e12 ? (x / 1e12).toFixed(1) + 'T' : a >= 1e9 ? (x / 1e9).toFixed(1) + 'B' : a >= 1e6 ? (x / 1e6).toFixed(1) + 'M' : a >= 1e4 ? (x / 1e3).toFixed(1) + 'K' : Math.round(x).toLocaleString('en-US'); };
export const bytes = (x: number) => (x >= 2 ** 40 ? (x / 2 ** 40).toFixed(2) + ' TiB' : x >= 2 ** 30 ? (x / 2 ** 30).toFixed(2) + ' GiB' : x >= 2 ** 20 ? (x / 2 ** 20).toFixed(1) + ' MiB' : (x / 1024).toFixed(1) + ' KiB');
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const clamp = (x: number, a = 0, b = 1) => Math.max(a, Math.min(b, x));
export const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
/** 0 before step k, t during it, 1 after */
export const at = (step: number, k: number, t: number) => (step > k ? 1 : step === k ? t : 0);
export const mix = (c: string, pct: number, base = 'var(--bg)') => `color-mix(in srgb, ${c} ${Math.round(clamp(pct) * 100)}%, ${base})`;
export const C = { q: 'var(--q)', k: 'var(--k)', v: 'var(--v)', a: 'var(--a)', ink: 'var(--ink)', mut: 'var(--mut)', line: 'var(--line)', bad: 'var(--bad)', ok: 'var(--ok)', bg: 'var(--bg)', soft: 'var(--soft)' };
export const CAT = [C.q, C.k, C.v, C.a, C.bad, 'var(--c6)', 'var(--c7)', 'var(--c8)'];

type A = Record<string, string | number | undefined>;
const at_ = (a: A) => Object.entries(a).filter(([, v]) => v !== undefined).map(([k, v]) => ` ${k}="${v}"`).join('');
export const svg = (w: number, h: number, body: string, label = '') => `<svg viewBox="0 0 ${w} ${h}" style="--w:${w}" role="img" aria-label="${esc(label)}">${body}</svg>`;
export const g = (a: A, b: string) => `<g${at_(a)}>${b}</g>`;
export const rect = (x: number, y: number, w: number, h: number, fill: string, a: A = {}) => `<rect x="${x}" y="${y}" width="${Math.max(0, w)}" height="${Math.max(0, h)}" fill="${fill}"${at_(a)}/>`;
export const line = (x1: number, y1: number, x2: number, y2: number, stroke: string = C.mut, a: A = {}) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}"${at_({ 'stroke-width': 1.5, ...a })}/>`;
export const circle = (x: number, y: number, r: number, fill: string, a: A = {}) => `<circle cx="${x}" cy="${y}" r="${Math.max(0, r)}" fill="${fill}"${at_(a)}/>`;
export const path = (d: string, stroke: string = C.ink, a: A = {}) => `<path d="${d}" fill="none" stroke="${stroke}"${at_({ 'stroke-width': 2, ...a })}/>`;
export const text = (x: number, y: number, s: unknown, a: A & { sz?: number; c?: string; m?: 1; b?: 1; an?: 'start' | 'middle' | 'end' } = {}) => { const { sz = 14, c = C.ink, m, b, an = 'middle', ...r } = a; return `<text x="${x}" y="${y}" font-size="${sz}" fill="${c}" text-anchor="${an}"${m ? ' class="m"' : ''}${b ? ' font-weight="650"' : ''}${at_(r)}>${esc(s)}</text>`; };
export const arrow = (x1: number, y1: number, x2: number, y2: number, c: string = C.mut, t = 1, w = 2) => { if (t <= 0) return ''; const x = lerp(x1, x2, t), y = lerp(y1, y2, t), an = Math.atan2(y2 - y1, x2 - x1), s = 4 + w * 2; return `<line x1="${x1}" y1="${y1}" x2="${x - Math.cos(an) * s * 0.7}" y2="${y - Math.sin(an) * s * 0.7}" stroke="${c}" stroke-width="${w}"/><path fill="${c}" d="M${x} ${y}L${x - s * Math.cos(an - 0.45)} ${y - s * Math.sin(an - 0.45)}L${x - s * Math.cos(an + 0.45)} ${y - s * Math.sin(an + 0.45)}Z"/>`; };
export const box = (x: number, y: number, w: number, h: number, label: string, c: string = C.ink, o: { fill?: number; sz?: number; op?: number; sub?: string } = {}) => g({ opacity: o.op ?? 1 }, rect(x, y, w, h, mix(c, o.fill ?? 0.12), { stroke: c, 'stroke-width': 1.5, rx: 4 }) + text(x + w / 2, y + h / 2 + 5 - (o.sub ? 8 : 0), label, { sz: o.sz ?? 14 }) + (o.sub ? text(x + w / 2, y + h / 2 + 14, o.sub, { sz: 12, c: C.mut, m: 1 }) : ''));
/** matrix of cells: v(i,j) -> {s: label, p: 0..1 strength, c: colour, op} */
export const grid = (x: number, y: number, rows: number, cols: number, cw: number, ch: number, v: (i: number, j: number) => { s?: string; p?: number; c?: string; op?: number; ring?: boolean }, sz = 12) => { let o = ''; for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) { const q = v(i, j), X = x + j * cw, Y = y + i * ch; o += g({ opacity: q.op ?? 1 }, rect(X, Y, cw - 1, ch - 1, mix(q.c ?? C.a, q.p ?? 0, C.soft), q.ring ? { stroke: C.ink, 'stroke-width': 2 } : {}) + (q.s !== undefined ? text(X + cw / 2, Y + ch / 2 + sz * 0.35, q.s, { sz, m: 1, c: (q.p ?? 0) > 0.6 ? C.bg : C.ink }) : '')); } return o; };
export const plot = (x: number, y: number, w: number, h: number, xr: [number, number], yr: [number, number], o: { xl?: string; yl?: string; xt?: [number, string][]; yt?: [number, string][] } = {}) => { const X = (v: number) => x + ((v - xr[0]) / (xr[1] - xr[0])) * w, Y = (v: number) => y + h - ((v - yr[0]) / (yr[1] - yr[0])) * h; const axes = (o.yt ?? []).map(([v, s]) => line(x, Y(v), x + w, Y(v), C.line) + text(x - 7, Y(v) + 4, s, { sz: 12, an: 'end', c: C.mut })).join('') + line(x, y + h, x + w, y + h, C.mut) + (o.xt ?? []).map(([v, s]) => text(X(v), y + h + 18, s, { sz: 12, c: C.mut })).join('') + (o.xl ? text(x + w / 2, y + h + 38, o.xl, { sz: 13, c: C.mut }) : '') + (o.yl ? text(x, y - 10, o.yl, { sz: 13, c: C.mut, an: 'start' }) : ''); const curve = (p: [number, number][], c: string, a: A = {}) => p.length ? path('M' + p.map(([a, b]) => `${X(a).toFixed(1)} ${Y(clamp(b, yr[0], yr[1])).toFixed(1)}`).join('L'), c, { 'stroke-width': 2.5, ...a }) : ''; return { X, Y, axes, curve, yr }; };

/* HTML pieces, for token rows that must wrap */
export const tok = (s: string, c: string = C.ink, o: { p?: number; cls?: string; sub?: string; op?: number } = {}) => `<span class="tok ${o.cls ?? ''}" style="border-color:${c};background:${mix(c, o.p ?? 0.1)};opacity:${o.op ?? 1}">${esc(s)}${o.sub ? `<small>${esc(o.sub)}</small>` : ''}</span>`;
export const toks = (b: string, label = '') => `<div class="toks">${label ? `<b>${esc(label)}</b>` : ''}${b}</div>`;
export const bars = (rows: { l: string; v: number; c?: string; s?: string; op?: number }[], max?: number) => { const m = max ?? Math.max(...rows.map((r) => r.v), 1e-12); return `<div class="bars">${rows.map((r) => `<div style="opacity:${r.op ?? 1}"><span>${esc(r.l)}</span><i><em style="width:${clamp(r.v / m) * 100}%;background:${r.c ?? C.a}"></em></i><b>${esc(r.s ?? f(r.v))}</b></div>`).join('')}</div>`; };
export const stats = (rows: [string, string][]) => `<dl class="stats">${rows.map(([a, b]) => `<div><dt>${esc(a)}</dt><dd>${esc(b)}</dd></div>`).join('')}</dl>`;
export const table = (h: string[], rows: (string | number)[][], hi = -1) => `<div class="scroll"><table><thead><tr>${h.map((x) => `<th>${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map((r, i) => `<tr${i === hi ? ' class="hi"' : ''}>${r.map((x) => `<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
export const nums = (s: string) => (s.match(/-?\d*\.?\d+/g) ?? []).map(Number);
export const defaults = (v: Viz): State => Object.fromEntries((v.controls ?? []).map((c) => [c.k, c.v]));
/** Panels of one size, side by side on wide screens and stacked on narrow ones. Each is drawn in its own 0..w, 0..h space. */
export const panels = (s: State, ps: string[], w = 300, h = 270, label = '') => svg(s.nw ? w : ps.length * w + (ps.length - 1) * 20, s.nw ? ps.length * h : h, ps.map((p, i) => g({ transform: s.nw ? `translate(0 ${i * h})` : `translate(${i * (w + 20)} 0)` }, p)).join(''), label);
export const calc = (rows: string[]) => `<div class="calc">${rows.map((r) => `<div>${esc(r)}</div>`).join('')}</div>`;
/** Square heat map over a range. v returns 0..1 and an optional colour. Rows run top (high y) to bottom. */
export const heat = (x: number, y: number, w: number, h: number, n: number, xr: [number, number], yr: [number, number], v: (a: number, b: number) => { p: number; c?: string }) => { const cw = w / n, ch = h / n; let o = ''; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const q = v(xr[0] + ((j + 0.5) / n) * (xr[1] - xr[0]), yr[1] - ((i + 0.5) / n) * (yr[1] - yr[0])); o += rect(+(x + j * cw).toFixed(1), +(y + i * ch).toFixed(1), +(cw + 0.4).toFixed(1), +(ch + 0.4).toFixed(1), mix(q.c ?? C.q, q.p)); } return o; };
/** Clip a line a + b x + c y = 0 to a box; returns the two end points in data units, or null. */
export const clipLine = (a: number, b: number, c: number, xr: [number, number], yr: [number, number]): [number, number, number, number] | null => { const p: [number, number][] = []; if (Math.abs(c) > 1e-9) for (const x of xr) { const y = -(a + b * x) / c; if (y >= yr[0] - 1e-9 && y <= yr[1] + 1e-9) p.push([x, y]); } if (Math.abs(b) > 1e-9) for (const y of yr) { const x = -(a + c * y) / b; if (x >= xr[0] - 1e-9 && x <= xr[1] + 1e-9) p.push([x, y]); } if (p.length < 2) return null; let best: [number, number, number, number] = [...p[0], ...p[1]], d = -1; for (const u of p) for (const v of p) { const e = (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2; if (e > d) { d = e; best = [...u, ...v]; } } return best; };
/** Points typed as "1 2, 3 4". Returns null unless every point has d finite numbers within the limit. */
export const pts = (s: string, d = 2, lim = 100): number[][] | null => { const r = String(s).split(',').filter((x) => x.trim()).map(nums); return r.length && r.every((p) => p.length === d && p.every((v) => Math.abs(v) <= lim)) ? r : null; };
/** Remember the last few results of an expensive pure function, so that playing an animation does not repeat a whole run for every frame. */
export const memo = <A extends unknown[], B>(fn: (...a: A) => B, size = 12) => { const c = new Map<string, B>(); return (...a: A): B => { const k = JSON.stringify(a); if (c.has(k)) return c.get(k)!; const v = fn(...a); if (c.size >= size) c.delete(c.keys().next().value!); c.set(k, v); return v; }; };
