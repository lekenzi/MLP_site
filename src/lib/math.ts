/** Every number an animation shows comes from here. No drawing code in this file. tests/math.test.ts checks it. */
export type Vec = number[];
export type Mat = number[][];
export const sum = (a: Vec) => a.reduce((x, y) => x + y, 0);
export const dot = (a: Vec, b: Vec) => sum(a.map((x, i) => x * b[i]));
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
export const argmax = (a: Vec) => a.indexOf(Math.max(...a));
export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((r) => r[j]));
export const matvec = (A: Mat, x: Vec): Vec => A.map((r) => dot(r, x));
/** outer(u, v)[i][j] = u[i] * v[j] */
export const outer = (u: Vec, v: Vec): Mat => u.map((x) => v.map((y) => x * y));
export const softmax = (z: Vec): Vec => { const m = Math.max(...z), e = z.map((x) => Math.exp(x - m)), s = sum(e); return e.map((x) => x / s); };
export function rng(seed: number) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
export const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

export type Act = 'sigmoid' | 'tanh' | 'relu' | 'linear';
export const act: Record<Act, (a: number) => number> = { sigmoid: (a) => 1 / (1 + Math.exp(-a)), tanh: Math.tanh, relu: (a) => Math.max(0, a), linear: (a) => a };
/** g'(a). ReLU has no derivative at 0; like most libraries we use 0 there. */
export const dact: Record<Act, (a: number) => number> = { sigmoid: (a) => { const s = act.sigmoid(a); return s * (1 - s); }, tanh: (a) => 1 - Math.tanh(a) ** 2, relu: (a) => (a > 0 ? 1 : 0), linear: () => 1 };

/** Layer i of the notes is index i-1 here: a_i = W_i h_{i-1} + b_i, h_i = g(a_i). W_i has one row per neuron in layer i. */
export interface Net { W: Mat[]; b: Vec[]; g: Act }
export type Task = 'class' | 'real';
/** h[0] is the input, a[i] and h[i+1] belong to layer i+1. The last h is y-hat. */
export interface Pass { a: Vec[]; h: Vec[]; yhat: Vec }
export function forward(n: Net, x: Vec, task: Task = 'class'): Pass {
  const a: Vec[] = [], h: Vec[] = [x];
  n.W.forEach((W, i) => { const z = matvec(W, h[i]).map((v, k) => v + n.b[i][k]); a.push(z); h.push(i < n.W.length - 1 ? z.map(act[n.g]) : task === 'class' ? softmax(z) : z); });
  return { a, h, yhat: h[h.length - 1] };
}
/** class: cross-entropy, natural log, from the scores so it never takes log(0). real: half the squared error. */
export function loss(n: Net, x: Vec, y: Vec, task: Task = 'class') {
  const p = forward(n, x, task);
  if (task === 'real') return 0.5 * sum(p.yhat.map((v, i) => (v - y[i]) ** 2));
  const z = p.a[p.a.length - 1], m = Math.max(...z), lse = m + Math.log(sum(z.map((v) => Math.exp(v - m))));
  return -sum(z.map((v, i) => y[i] * (v - lse)));
}
/** d[i] = dL/da and dh[i] = dL/dh for layer i+1 (dh of the output layer is left empty: softmax and loss are taken together). */
export interface Grads { W: Mat[]; b: Vec[]; d: Vec[]; dh: Vec[]; pass: Pass }
/** skipSlope drops g'(a), a classic bug, so the gradient-check animation can catch it. */
export function backward(n: Net, x: Vec, y: Vec, task: Task = 'class', skipSlope = false): Grads {
  const pass = forward(n, x, task), L = n.W.length, d: Vec[] = Array(L), dh: Vec[] = Array(L).fill([]);
  d[L - 1] = pass.yhat.map((v, i) => v - y[i]);
  for (let i = L - 2; i >= 0; i--) { dh[i] = matvec(transpose(n.W[i + 1]), d[i + 1]); d[i] = dh[i].map((v, k) => v * (skipSlope ? 1 : dact[n.g](pass.a[i][k]))); }
  return { W: d.map((v, i) => outer(v, pass.h[i])), b: d.map((v) => [...v]), d, dh, pass };
}
export const update = (n: Net, gr: Pick<Grads, 'W' | 'b'>, eta: number): Net => ({ g: n.g, W: n.W.map((W, i) => W.map((r, j) => r.map((w, k) => w - eta * gr.W[i][j][k]))), b: n.b.map((b, i) => b.map((v, j) => v - eta * gr.b[i][j])) });
export const withWeight = (n: Net, i: number, j: number, k: number, w: number): Net => ({ ...n, W: n.W.map((W, p) => (p !== i ? W : W.map((r, q) => (q !== j ? r : r.map((v, s) => (s === k ? w : v)))))) });
/** Numerical slope of the loss for one weight. Centred by default. */
export function numGrad(n: Net, x: Vec, y: Vec, i: number, j: number, k: number, eps: number, centred = true, task: Task = 'class') {
  const w = n.W[i][j][k], up = loss(withWeight(n, i, j, k, w + eps), x, y, task), dn = centred ? loss(withWeight(n, i, j, k, w - eps), x, y, task) : loss(n, x, y, task);
  return (up - dn) / (centred ? 2 * eps : eps);
}
export const relErr = (a: number, b: number) => { const m = Math.max(Math.abs(a), Math.abs(b)); return m ? Math.abs(a - b) / m : 0; };
export const initNet = (sizes: number[], g: Act, seed: number, scale = 1): Net => { const r = rng(seed); return { g, W: sizes.slice(1).map((m, i) => range(m).map(() => range(sizes[i]).map(() => gauss(r) * scale))), b: sizes.slice(1).map((m) => range(m).map(() => 0)) }; };
/** One full-batch gradient-descent step on the average loss. */
export function trainStep(n: Net, X: Mat, Y: Mat, eta: number): Net {
  const G = X.map((x, i) => backward(n, x, Y[i])), N = X.length;
  return update(n, { W: n.W.map((W, l) => W.map((r, j) => r.map((_, k) => sum(G.map((q) => q.W[l][j][k])) / N))), b: n.b.map((b, l) => b.map((_, j) => sum(G.map((q) => q.b[l][j])) / N)) }, eta);
}
export const paramCount = (sizes: number[]) => sum(sizes.slice(1).map((m, i) => m * sizes[i] + m));
/** The network every example in chapter 4 uses: 2 inputs, two hidden layers of 2, 2 classes. */
export const EX = { x: [1, 2], y: [1, 0], net: { g: 'sigmoid' as Act, W: [[[0.5, -0.3], [0.8, 0.2]], [[0.4, 0.6], [-0.5, 0.9]], [[1, -1], [0.5, 0.7]]], b: [[0.1, -0.1], [0, 0.2], [0, 0]] } satisfies Net };
export type ScoreLoss = 'ce' | 'se';
/** Loss and its gradient with respect to raw scores z, for softmax followed by cross-entropy or half squared error. */
export function scoreGrad(z: Vec, y: Vec, kind: ScoreLoss = 'ce') {
  const p = softmax(z), e = p.map((v, i) => v - y[i]);
  if (kind === 'ce') { const m = Math.max(...z), l = m + Math.log(sum(z.map((v) => Math.exp(v - m)))); return { p, loss: -sum(z.map((v, i) => y[i] * (v - l))), g: e }; }
  const ep = dot(e, p); return { p, loss: 0.5 * dot(e, e), g: p.map((v, i) => v * (e[i] - ep)) };
}
/** Gradient descent on the scores themselves. Entry 0 is the starting point. */
export function descendScores(z: Vec, y: Vec, kind: ScoreLoss, eta: number, steps: number) { const out = [{ z, ...scoreGrad(z, y, kind) }]; for (let i = 0; i < steps; i++) { const c = out[i], n = c.z.map((v, k) => v - eta * c.g[k]); out.push({ z: n, ...scoreGrad(n, y, kind) }); } return out; }
