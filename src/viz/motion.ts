/** Film kit: animations that move by themselves. A film is a Viz whose steps are scenes with a length in seconds; `t` runs evenly from 0 to 1 in a scene. */
import { C, circle, clamp, ease, esc, g, lerp, line, mix, path, rect, text, type Control, type State, type Viz } from './kit';
import type { Mat, Vec } from '../lib/math';
export type P = [number, number];
export type Scene = [sec: number, say: string | ((s: State) => string)];
/** Lecture slides a film follows, shown under it. */
export const film = (o: { title: string; src: string; controls?: Control[]; scenes: Scene[] | ((s: State) => Scene[]); draw: (s: State, k: number, t: number) => string }): Viz => {
  const sc = (s: State) => (typeof o.scenes === 'function' ? o.scenes(s) : o.scenes);
  return { title: o.title, controls: o.controls, src: o.src, steps: (s) => sc(s).length, film: (s) => sc(s).map((x) => x[0]), draw: o.draw, say: (s, k) => { const c = sc(s)[Math.min(k, sc(s).length - 1)][1]; return typeof c === 'function' ? c(s) : c; } };
};
/** Part of a scene: 0 before a, 1 after b, eased between them. */
export const seg = (t: number, a: number, b: number) => ease(clamp((t - a) / (b - a)));
/** The same without easing, for things that travel. */
export const lin = (t: number, a: number, b: number) => clamp((t - a) / (b - a));
/** in at a..b, out at c..d */
export const hump = (t: number, a: number, b: number, c: number, d: number) => seg(t, a, b) * (1 - seg(t, c, d));
/** progress of scene k: 0 before it, t during it, 1 after */
export const on = (k: number, i: number, t: number) => (k > i ? 1 : k === i ? t : 0);
export const n2 = (x: number) => +x.toFixed(1);
/** Drawing on wide screens; on a phone the camera shows 380 units and follows `fx`. */
export const stage = (s: State, w: number, h: number, body: string, fx: number, label: string, pw = 380) => { const m = s.nw ? pw : fx && s.cw < w * 0.8 ? Math.max(pw, s.cw * 1.25) : w, W = Math.min(w, m), x = w > W ? clamp(fx - W / 2, 0, w - W) : 0; return `<svg viewBox="${n2(x)} 0 ${W} ${h}" style="--w:${W}" role="img" aria-label="${esc(label)}">${body}</svg>`; };
/** Point at fraction u of a polyline. */
export const along = (p: P[], u: number): P => { const d = p.slice(1).map((q, i) => Math.hypot(q[0] - p[i][0], q[1] - p[i][1])), L = d.reduce((a, b) => a + b, 0); let r = clamp(u) * L; for (let i = 0; i < d.length; i++) { if (r <= d[i] || i === d.length - 1) { const f = d[i] ? clamp(r / d[i]) : 0; return [lerp(p[i][0], p[i + 1][0], f), lerp(p[i][1], p[i + 1][1], f)]; } r -= d[i]; } return p[0]; };
/** A light with a fading tail that travels along a polyline. Nothing is drawn at u = 0 and u = 1. */
export const comet = (p: P[], u: number, c: string = C.q, r = 4, tail = 0.16) => { if (u <= 0 || u >= 1) return ''; const m = 5; let o = ''; for (let i = 0; i < m; i++) { const a = along(p, u - (tail * (i + 1)) / m), b = along(p, u - (tail * i) / m); o += line(n2(a[0]), n2(a[1]), n2(b[0]), n2(b[1]), c, { 'stroke-width': n2(r * 1.3 * (1 - i / m)), 'stroke-linecap': 'round', opacity: n2(1 - i / m) * 0.7 }); } const q = along(p, u); return o + circle(n2(q[0]), n2(q[1]), r, c); };
/** Every connection between two layers. w[j][i] joins A[i] to B[j]. u is the position of the pulses, back = towards A. */
export const wires = (A: P[], B: P[], w: Mat, o: { u?: number; back?: boolean; op?: number; max?: number; c?: string; keep?: (j: number, i: number) => boolean; r?: number; amp?: (j: number, i: number) => number } = {}) => {
  const mx = o.max ?? Math.max(1e-9, ...w.flat().map(Math.abs)); let l = '', p = '';
  B.forEach((b, j) => A.forEach((a, i) => { if (o.keep && !o.keep(j, i)) return; const q = Math.min(1, Math.abs(w[j][i]) / mx), c = o.c ?? (w[j][i] >= 0 ? C.q : C.k); l += line(n2(a[0]), n2(a[1]), n2(b[0]), n2(b[1]), c, { 'stroke-width': n2(0.5 + 2.6 * q), opacity: +(0.13 + 0.45 * q).toFixed(2) }); const u = o.u ?? 0; if (u > 0 && u < 1) { const k = o.amp ? clamp(o.amp(j, i)) : q; if (k > 0.04) p += comet(o.back ? [b, a] : [a, b], u, o.back ? C.bad : c, (o.r ?? 3.4) * (0.35 + 0.65 * k), 0.13); } }));
  return g({ opacity: o.op ?? 1 }, l) + p;
};
/** Neuron whose fill shows its value (0..1, or signed when `sign`). */
export const cell = (p: P, r: number, v: number, o: { c?: string; s?: string; sz?: number; op?: number; sign?: boolean; ring?: string } = {}) => { const a = clamp(Math.abs(v)), c = o.sign && v < 0 ? C.k : (o.c ?? C.q); return g({ opacity: o.op ?? 1 }, circle(n2(p[0]), n2(p[1]), r, mix(c, 0.08 + 0.87 * a), { stroke: o.ring ?? c, 'stroke-width': o.ring ? 3 : 1.5 }) + (o.s !== undefined ? text(n2(p[0]), n2(p[1] + (o.sz ?? 12) * 0.35), o.s, { sz: o.sz ?? 12, m: 1, c: a > 0.55 ? C.bg : C.ink }) : '')); };
export const column = (x: number, cy: number, n: number, gap: number): P[] => Array.from({ length: n }, (_, i) => [x, cy + (i - (n - 1) / 2) * gap]);
export const rowOf = (cx: number, y: number, n: number, gap: number): P[] => Array.from({ length: n }, (_, i) => [cx + (i - (n - 1) / 2) * gap, y]);
/** A sheet in space: u runs along (ax, ay), v along (bx, by), both 0..1 from the corner (x, y). */
export interface Sheet { x: number; y: number; ax: number; ay: number; bx: number; by: number }
export const flat = (x: number, y: number, w: number, h = w): Sheet => ({ x, y, ax: w, ay: 0, bx: 0, by: h });
/** Seen from the side, like the layers in the slides. */
export const side = (x: number, y: number, s: number, h = s): Sheet => ({ x, y, ax: s * 0.42, ay: -s * 0.24, bx: 0, by: h });
export const floor = (x: number, y: number, s: number): Sheet => ({ x, y, ax: s * 0.86, ay: s * 0.2, bx: -s * 0.34, by: s * 0.42 });
export const morph = (a: Sheet, b: Sheet, t: number): Sheet => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), ax: lerp(a.ax, b.ax, t), ay: lerp(a.ay, b.ay, t), bx: lerp(a.bx, b.bx, t), by: lerp(a.by, b.by, t) });
export const pt = (s: Sheet, u: number, v: number): P => [s.x + u * s.ax + v * s.bx, s.y + u * s.ay + v * s.by];
const quad = (s: Sheet, u: number, v: number, w: number, h: number) => { const q = [pt(s, u, v), pt(s, u + w, v), pt(s, u + w, v + h), pt(s, u, v + h)]; return 'M' + q.map((p) => `${n2(p[0])} ${n2(p[1])}`).join('L') + 'Z'; };
export const patch = (s: Sheet, u: number, v: number, w: number, h: number, stroke: string, fill = 'none', a: Record<string, string | number> = {}) => `<path d="${quad(s, u, v, w, h)}" fill="${fill}" stroke="${stroke}"${Object.entries({ 'stroke-width': 2.5, 'stroke-linejoin': 'round', ...a }).map(([k, x]) => ` ${k}="${x}"`).join('')}/>`;
/** A matrix painted on a sheet. Cells of the same shade share one path, so a whole network of pictures stays fast. `upto` paints only the first cells. */
export const tex = (M: Mat, s: Sheet, o: { c?: string; max?: number; op?: number; upto?: number; edge?: string; neg?: string } = {}) => {
  const n = M.length, m = M[0].length, mx = o.max ?? Math.max(1e-9, ...M.flat().map(Math.abs)), L: Record<number, string> = {}, w = 1 / m, h = 1 / n, last = o.upto ?? n * m;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { if (i * m + j >= last) break; const q = Math.round((clamp(M[i][j] / mx, -1, 1)) * 7); if (q) L[q] = (L[q] ?? '') + quad(s, j * w, i * h, w, h); }
  return g({ opacity: o.op ?? 1 }, patch(s, 0, 0, 1, 1, o.edge ?? C.mut, C.soft, { 'stroke-width': 1 }) + Object.entries(L).map(([q, d]) => `<path d="${d}" fill="${mix(+q > 0 ? (o.c ?? C.ink) : (o.neg ?? C.k), Math.abs(+q) / 7, C.soft)}"/>`).join('') + patch(s, 0, 0, 1, 1, o.edge ?? C.mut, 'none', { 'stroke-width': 1 }));
};
/** Lines from the corners of a window on one sheet to a point: the pyramid of a kernel. */
export const beam = (s: Sheet, u: number, v: number, w: number, h: number, q: P, c: string, op = 1) => op <= 0 ? '' : g({ opacity: op }, [[u, v], [u + w, v], [u, v + h], [u + w, v + h]].map(([a, b]) => { const p = pt(s, a, b); return line(n2(p[0]), n2(p[1]), n2(q[0]), n2(q[1]), c, { 'stroke-width': 1.2 }); }).join('') + patch(s, u, v, w, h, c, mix(c, 0.25, 'transparent')));
/** A box in space, like the volumes on the slides: w wide, h high, d deep. */
export const block = (x: number, cy: number, w: number, h: number, d: number, c: string, o: { op?: number; fill?: number } = {}) => { const y = cy - h / 2, dx = d * 0.5, dy = -d * 0.32, f = o.fill ?? 0.3, a = { stroke: c, 'stroke-width': 1.2, 'stroke-linejoin': 'round' }, at = Object.entries(a).map(([k, v]) => ` ${k}="${v}"`).join(''); return g({ opacity: o.op ?? 1 }, rect(n2(x), n2(y), n2(w), n2(h), mix(c, f), a) + `<path d="M${n2(x)} ${n2(y)}l${n2(dx)} ${n2(dy)}h${n2(w)}l${n2(-dx)} ${n2(-dy)}Z" fill="${mix(c, f * 0.6)}"${at}/><path d="M${n2(x + w)} ${n2(y)}l${n2(dx)} ${n2(dy)}v${n2(h)}l${n2(-dx)} ${n2(-dy)}Z" fill="${mix(c, f * 1.5)}"${at}/>`); };
/** Text that fades and rises in. */
export const cap = (x: number, y: number, s: string, t = 1, o: { sz?: number; c?: string; b?: 1; m?: 1; an?: 'start' | 'middle' | 'end' } = {}) => (t <= 0 ? '' : text(n2(x), n2(y + 6 * (1 - t)), s, { ...o, opacity: +t.toFixed(2) }));
/** Vector as a strip of coloured cells with numbers. */
export const vec = (x: number, y: number, v: Vec, o: { w?: number; h?: number; c?: string; max?: number; op?: number; num?: boolean; row?: boolean; label?: string; k?: number } = {}) => { const w = o.w ?? 40, h = o.h ?? 20, mx = o.max ?? 1; return g({ opacity: +(o.op ?? 1).toFixed(2) }, v.map((q, i) => { if (o.k !== undefined && i >= o.k) return ''; const X = n2(o.row ? x + i * w : x), Y = n2(o.row ? y : y + i * h), a = clamp(Math.abs(q) / mx); return rect(X, Y, w - 1.5, h - 1.5, mix(q < 0 ? C.k : (o.c ?? C.q), 0.06 + 0.84 * a), { rx: 2 }) + (o.num === false ? '' : text(X + w / 2 - 0.75, Y + h / 2 + 3.6, q.toFixed(2).replace('-', '−'), { sz: Math.min(12, h * 0.62), m: 1, c: a > 0.6 ? C.bg : C.ink })); }).join('') + (o.label ? text(n2(o.row ? x + (v.length * w) / 2 : x + w / 2), n2(o.row ? y - 6 : y + v.length * h + 15), o.label, { sz: 13, c: C.mut }) : '')); };
/** A point in space seen from an angle. x, y, z in -1..1. */
export const cam3 = (yaw: number, pitch: number, cx: number, cy: number, R: number) => (x: number, y: number, z: number): [number, number, number] => { const a = x * Math.cos(yaw) - y * Math.sin(yaw), b = x * Math.sin(yaw) + y * Math.cos(yaw); return [cx + R * a, cy + R * (b * Math.sin(pitch) - z * Math.cos(pitch)), b * Math.cos(pitch) + z * Math.sin(pitch)]; };
/** Surface z = f(x, y), x and y in -1..1, painted from the back to the front. Low is blue, high is red, as in the lecture. */
export const surface = (F: Mat, pr: ReturnType<typeof cam3>, op = 1) => { const n = F.length - 1, q: [number, string][] = []; const Q = F.map((r, i) => r.map((z, j) => pr((2 * j) / n - 1, (2 * i) / n - 1, z))); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = [Q[i][j], Q[i][j + 1], Q[i + 1][j + 1], Q[i + 1][j]], z = (F[i][j] + F[i + 1][j + 1]) / 2, h = clamp((z + 0.6) / 1.2), c = h < 0.5 ? mix(C.q, 0.75 - h * 1.3) : mix(C.bad, (h - 0.5) * 1.3 + 0.1); q.push([a[0][2] + a[1][2] + a[2][2] + a[3][2], `<path d="M${a.map((p) => `${n2(p[0])} ${n2(p[1])}`).join('L')}Z" fill="${c}"/>`]); } return `<g opacity="${op}" stroke="var(--bg)" stroke-width=".5" stroke-linejoin="round">${q.sort((a, b) => a[0] - b[0]).map((x) => x[1]).join('')}</g>`; };
export const trail = (p: P[], c: string, w = 2.5) => (p.length > 1 ? path('M' + p.map((q) => `${n2(q[0])} ${n2(q[1])}`).join('L'), c, { 'stroke-width': w, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }) : '');
/** Value of a list at a fractional position. */
export const mid = (a: number[], u: number) => { const i = Math.min(a.length - 1, Math.floor(u)), j = Math.min(a.length - 1, i + 1); return lerp(a[i], a[j], u - i); };
export const pick = <T,>(a: T[], u: number) => a[Math.max(0, Math.min(a.length - 1, Math.floor(u)))];
