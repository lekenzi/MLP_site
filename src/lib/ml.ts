/** Small, real versions of the methods the animations show. No drawing code. tests/ml.test.ts checks them. */
import { dot, matvec, range, sum, transpose, type Mat, type Vec } from './math';
import { cov, eigSym, mul, norm, scale, solve } from './linalg';
import { rng, shuffle } from './rand';
export const mean = (v: Vec) => sum(v) / v.length;
export const add = (a: Vec, b: Vec, k = 1) => a.map((x, i) => x + k * b[i]);
export const dist2 = (a: Vec, b: Vec) => sum(a.map((x, i) => (x - b[i]) ** 2));
export const sig = (z: number) => 1 / (1 + Math.exp(-z));
export const normal = (x: number, m = 0, v = 1) => Math.exp(-((x - m) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v);
export const det2 = (S: Mat) => S[0][0] * S[1][1] - S[0][1] * S[1][0];
export const inv2 = (S: Mat): Mat => { const d = det2(S); return [[S[1][1] / d, -S[0][1] / d], [-S[1][0] / d, S[0][0] / d]]; };
export const quad2 = (S: Mat, d: Vec) => dot(d, matvec(S, d));
export const normal2 = (x: Vec, m: Vec, S: Mat) => Math.exp(-0.5 * quad2(inv2(S), add(x, m, -1))) / (2 * Math.PI * Math.sqrt(det2(S)));
export const argmin = (v: Vec) => v.indexOf(Math.min(...v));

/* ---- data ---- */
/** Gaussian blobs around the given centres. */
export function blobs(centres: Mat, n: number, sd: number | Vec, seed: number): { X: Mat; y: Vec } { const r = rng(seed), X: Mat = [], y: Vec = []; range(n).forEach((i) => { const c = i % centres.length, s = typeof sd === 'number' ? sd : sd[c]; X.push(centres[c].map((m) => m + s * r.n())); y.push(c); }); return { X, y }; }
export function rings(n: number, seed: number, r0 = 0.7, r1 = 1.9, sd = 0.12): { X: Mat; y: Vec } { const r = rng(seed), X: Mat = [], y: Vec = []; range(n).forEach((i) => { const c = i % 2, a = r.u() * 2 * Math.PI, q = (c ? r1 : r0) + sd * r.n(); X.push([q * Math.cos(a), q * Math.sin(a)]); y.push(c); }); return { X, y }; }
export function moons(n: number, seed: number, sd = 0.15): { X: Mat; y: Vec } { const r = rng(seed), X: Mat = [], y: Vec = []; range(n).forEach((i) => { const c = i % 2, a = Math.PI * r.u(); X.push(c ? [1 - Math.cos(a) - 0.5 + sd * r.n(), 0.5 - Math.sin(a) - 0.15 + sd * r.n()] : [Math.cos(a) - 0.5 + sd * r.n(), Math.sin(a) - 0.15 + sd * r.n()]); y.push(c); }); return { X, y }; }

/* ---- kernels ---- */
export type Kern = (a: Vec, b: Vec) => number;
export const linK: Kern = dot;
export const polyK = (p: number): Kern => (a, b) => (dot(a, b) + 1) ** p;
export const rbf = (s: number): Kern => (a, b) => Math.exp(-dist2(a, b) / (2 * s * s));
export const gram = (X: Mat, k: Kern): Mat => X.map((a) => X.map((b) => k(a, b)));
/** K - 1K - K1 + 1K1, with 1 the n x n matrix of entries 1/n. */
export const centreK = (K: Mat): Mat => { const r = K.map(mean), a = mean(r); return K.map((q, i) => q.map((v, j) => v - r[i] - r[j] + a)); };
/** Coordinates of every training point on the first m kernel principal components. */
export const kpca = (X: Mat, k: Kern, m = 2) => { const e = eigSym(centreK(gram(X, k))); return { values: e.values, Z: X.map((_, i) => range(m).map((j) => e.vectors[j][i] * Math.sqrt(Math.max(0, e.values[j])))) }; };

/* ---- clustering ---- */
export const nearest = (x: Vec, M: Mat) => argmin(M.map((m) => dist2(x, m)));
export const inertia = (X: Mat, z: Vec, M: Mat) => sum(X.map((x, i) => dist2(x, M[z[i]])));
/** Every round of Lloyd's algorithm: M is where the means stand before the points choose again, z the choice, N the new means. */
export function lloyd(X: Mat, M0: Mat, max = 30) { const log: { M: Mat; z: Vec; N: Mat; J: number; moved: number }[] = []; let M = M0, old: Vec = []; for (let t = 0; t < max; t++) { const z = X.map((x) => nearest(x, M)), moved = z.filter((v, i) => v !== old[i]).length; const N = M.map((m, k) => { const q = X.filter((_, i) => z[i] === k); return q.length ? transpose(q).map(mean) : m; }); log.push({ M, z, N, J: inertia(X, z, M), moved }); if (!moved) break; old = z; M = N; } return log; }
/** k-means++: each new mean is drawn with probability proportional to the squared distance to the nearest mean. */
export function plusplus(X: Mat, k: number, seed: number) { const r = rng(seed), pick = [r.int(X.length)], log: { d: Vec; u: number; i: number }[] = []; while (pick.length < k) { const d = X.map((x) => Math.min(...pick.map((p) => dist2(x, X[p])))), S = sum(d); let u = r.u(), c = 0, i = 0; for (; i < d.length; i++) { c += d[i] / S; if (c >= u) break; } i = Math.min(i, d.length - 1); log.push({ d, u, i }); pick.push(i); } return { pick, log }; }
export interface Mix { p: Vec; m: Vec; v: Vec }
export const mixPdf = (g: Mix, x: number) => sum(g.p.map((p, k) => p * normal(x, g.m[k], g.v[k])));
export const resp = (g: Mix, x: number) => { const a = g.p.map((p, k) => p * normal(x, g.m[k], g.v[k])), s = sum(a) || 1; return a.map((q) => q / s); };
/** EM for a one-dimensional mixture. Entry t holds the parameters before round t, the responsibilities and the log-likelihood. */
export function em1(X: Vec, g0: Mix, rounds: number, floor = 0.02) { const log: { g: Mix; R: Mat; L: number }[] = []; let g = g0; for (let t = 0; t <= rounds; t++) { const R = X.map((x) => resp(g, x)); log.push({ g, R, L: sum(X.map((x) => Math.log(mixPdf(g, x)))) }); const n = g.p.map((_, k) => sum(R.map((r) => r[k]))); const m = g.p.map((_, k) => sum(X.map((x, i) => R[i][k] * x)) / n[k]); g = { p: n.map((v) => v / X.length), m, v: g.p.map((_, k) => Math.max(floor, sum(X.map((x, i) => R[i][k] * (x - m[k]) ** 2)) / n[k])) }; } return log; }

/* ---- regression ---- */
/** Least squares with an optional ridge term lam * |w|^2. X has one row per example. */
export const lsq = (X: Mat, y: Vec, lam = 0): Vec => { const T = transpose(X), A = mul(T, X); return solve(A.map((r, i) => r.map((v, j) => v + (i === j ? lam : 0))), matvec(T, y)); };
export const poly = (x: number, d: number) => range(d + 1).map((k) => x ** k);
export const sse = (X: Mat, y: Vec, w: Vec) => sum(X.map((x, i) => (dot(x, w) - y[i]) ** 2));
export const mse = (X: Mat, y: Vec, w: Vec) => sse(X, y, w) / y.length;
/** Gradient of the mean squared error divided by two. */
export const gradLS = (X: Mat, y: Vec, w: Vec): Vec => { const e = X.map((x, i) => dot(x, w) - y[i]); return transpose(X).map((c) => dot(c, e) / y.length); };
export const descend = (g: (w: Vec) => Vec, w0: Vec, eta: number | ((t: number) => number), n: number, cap = 1e6): Mat => { const o = [w0]; for (let t = 0; t < n; t++) { const e = typeof eta === 'number' ? eta : eta(t), d = g(o[t]); o.push(o[t].map((v, i) => Math.max(-cap, Math.min(cap, v - e * d[i])))); } return o; };
export const soft = (a: number, l: number) => (a > l ? a - l : a < -l ? a + l : 0);
/** Lasso by coordinate descent: 1/2 |Xw - y|^2 + lam |w|_1. */
export function lasso(X: Mat, y: Vec, lam: number, rounds = 300): Vec { const C = transpose(X), w = C.map(() => 0); for (let t = 0; t < rounds; t++) C.forEach((c, j) => { const r = X.map((x, i) => y[i] - dot(x, w) + x[j] * w[j]); w[j] = soft(dot(c, r), lam) / dot(c, c); }); return w; }

/* ---- classification ---- */
export const knn = (X: Mat, y: Vec, q: Vec, k: number) => { const o = X.map((x, i) => ({ i, d: Math.sqrt(dist2(x, q)) })).sort((a, b) => a.d - b.d || a.i - b.i).slice(0, k); return { near: o, one: sum(o.map((v) => y[v.i])) / k }; };
export const entropy = (p: number) => (p <= 0 || p >= 1 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p));
export const gini = (p: number) => 2 * p * (1 - p);
export interface Node { n: number; p: number; j?: number; c?: number; gain?: number; l?: Node; r?: Node; depth: number; box: number[] }
/** Best split of labels 0/1 by information gain, tried at midpoints between neighbouring values. */
export function bestSplit(X: Mat, y: Vec, imp: (p: number) => number = entropy) { const I = imp(mean(y)); let best = { j: 0, c: 0, gain: -1 }; for (const j of range(X[0].length)) { const v = [...new Set(X.map((x) => x[j]))].sort((a, b) => a - b); for (let i = 1; i < v.length; i++) { const c = (v[i - 1] + v[i]) / 2, L = y.filter((_, q) => X[q][j] <= c), R = y.filter((_, q) => X[q][j] > c), g = I - (L.length * imp(mean(L)) + R.length * imp(mean(R))) / y.length; if (g > best.gain + 1e-12) best = { j, c, gain: g }; } } return best; }
export function tree(X: Mat, y: Vec, max: number, box: number[], depth = 0, min = 1): Node { const p = mean(y), o: Node = { n: y.length, p, depth, box }; if (depth >= max || p === 0 || p === 1 || y.length < 2 * min) return o; const s = bestSplit(X, y); if (s.gain <= 1e-9) return o; const a = y.map((_, i) => i).filter((i) => X[i][s.j] <= s.c), b = y.map((_, i) => i).filter((i) => X[i][s.j] > s.c), B = [...box], D = [...box]; B[s.j * 2 + 1] = s.c; D[s.j * 2] = s.c; return { ...o, ...s, l: tree(a.map((i) => X[i]), a.map((i) => y[i]), max, B, depth + 1, min), r: tree(b.map((i) => X[i]), b.map((i) => y[i]), max, D, depth + 1, min) }; }
export const treeP = (t: Node, x: Vec): number => (t.l ? treeP(x[t.j!] <= t.c! ? t.l : t.r!, x) : t.p);
export const nodes = (t: Node): Node[] => { const q = [t], o: Node[] = []; while (q.length) { const n = q.shift()!; o.push(n); if (n.l) q.push(n.l, n.r!); } return o; };
/** Class means, covariances, shared covariance and prior of class 1. */
export function gda(X: Mat, y: Vec) { const G = [0, 1].map((c) => X.filter((_, i) => y[i] === c)), m = G.map((g) => transpose(g).map(mean)), S = G.map((g, c) => cov(g.map((x) => add(x, m[c], -1)))); const n = X.length; return { m, S, P: S[0].map((r, i) => r.map((v, j) => (G[0].length * v + G[1].length * S[1][i][j]) / n)), p: G[1].length / n }; }
/** Perceptron with labels -1 and 1 and no bias: only the mistakes are listed. */
export function perceptron(X: Mat, y: Vec, w0: Vec, max = 200) { const log: { i: number; before: Vec; after: Vec }[] = []; let w = w0, clean = 0; for (let t = 0; clean < X.length && log.length < max; t++) { const i = t % X.length; if (y[i] * dot(w, X[i]) <= 0) { const v = add(w, X[i], y[i]); log.push({ i, before: w, after: v }); w = v; clean = 0; } else clean++; } return { log, w, done: clean >= X.length }; }
/** Logistic regression by gradient descent on the mean negative log-likelihood, labels 0/1, bias first. */
export const logitGrad = (X: Mat, y: Vec, lam = 0) => (w: Vec): Vec => { const e = X.map((x, i) => sig(w[0] + dot(x, w.slice(1))) - y[i]); return [mean(e), ...X[0].map((_, j) => mean(e.map((v, i) => v * X[i][j])) + lam * w[j + 1])]; };
export const logLoss = (X: Mat, y: Vec, w: Vec) => mean(X.map((x, i) => { const z = w[0] + dot(x, w.slice(1)); return Math.log(1 + Math.exp(-Math.abs(z))) + (z > 0 ? (1 - y[i]) * z : -y[i] * z); }));
/** Soft-margin SVM by sequential minimal optimisation on the dual, labels -1 and 1. */
export function svm(X: Mat, y: Vec, Cc: number, k: Kern = linK, rounds = 400) {
  const n = X.length, K = gram(X, k), a = Array(n).fill(0) as Vec; const g = (i: number) => sum(range(n).map((j) => a[j] * y[j] * K[i][j])), F = range(n).map((i) => -y[i]);
  for (let t = 0; t < rounds * n; t++) { let i = -1, j = -1, lo = Infinity, hi = -Infinity; for (let q = 0; q < n; q++) { const up = (y[q] > 0 && a[q] < Cc - 1e-12) || (y[q] < 0 && a[q] > 1e-12), dn = (y[q] > 0 && a[q] > 1e-12) || (y[q] < 0 && a[q] < Cc - 1e-12); if (up && F[q] < lo) { lo = F[q]; i = q; } if (dn && F[q] > hi) { hi = F[q]; j = q; } } if (i < 0 || j < 0 || hi - lo < 1e-7) break; const eta = Math.max(1e-12, K[i][i] + K[j][j] - 2 * K[i][j]); let d = (hi - lo) / eta; d = Math.min(d, y[i] > 0 ? Cc - a[i] : a[i], y[j] > 0 ? a[j] : Cc - a[j]); a[i] += y[i] * d; a[j] -= y[j] * d; for (let q = 0; q < n; q++) F[q] += d * (K[q][i] - K[q][j]); }
  const free = range(n).filter((i) => a[i] > 1e-7 && a[i] < Cc - 1e-7); let b: number; if (free.length) b = mean(free.map((i) => y[i] - g(i))); else { const up = range(n).filter((i) => (y[i] > 0 ? a[i] < Cc - 1e-7 : a[i] > 1e-7)).map((i) => F[i]), dn = range(n).filter((i) => (y[i] > 0 ? a[i] > 1e-7 : a[i] < Cc - 1e-7)).map((i) => F[i]); b = -(Math.min(...up) + Math.max(...dn)) / 2; }
  const score = (x: Vec) => b + sum(a.map((v, i) => (v ? v * y[i] * k(X[i], x) : 0))); return { a, b, score, w: X[0].map((_, d) => sum(a.map((v, i) => v * y[i] * X[i][d]))), sv: range(n).filter((i) => a[i] > 1e-7) };
}

/* ---- ensembles ---- */
export interface Stump { j: number; c: number; s: number }
export const stumpH = (h: Stump, x: Vec) => (x[h.j] > h.c ? h.s : -h.s);
/** AdaBoost with one-split trees. Labels are -1 and 1. D holds the weights before each round. */
export function adaboost(X: Mat, y: Vec, T: number) { let D = X.map(() => 1 / X.length); const log: { D: Vec; h: Stump; err: number; a: number; miss: number[]; next: Vec }[] = []; for (let t = 0; t < T; t++) { let best = { h: { j: 0, c: 0, s: 1 }, e: 2 }; for (const j of range(X[0].length)) { const v = [...new Set(X.map((x) => x[j]))].sort((a, b) => a - b); for (let i = 1; i < v.length; i++) for (const s of [1, -1]) { const h = { j, c: (v[i - 1] + v[i]) / 2, s }, e = sum(X.map((x, q) => (stumpH(h, x) !== y[q] ? D[q] : 0))); if (e < best.e - 1e-12) best = { h, e }; } } const e = Math.max(1e-9, best.e), a = 0.5 * Math.log((1 - e) / e), miss = range(X.length).filter((i) => stumpH(best.h, X[i]) !== y[i]); const N = D.map((d, i) => d * Math.exp(-a * y[i] * stumpH(best.h, X[i]))), Z = sum(N), next = N.map((v) => v / Z); log.push({ D, h: best.h, err: best.e, a, miss, next }); D = next; if (best.e < 1e-9) break; } return log; }
export const boostScore = (log: { h: Stump; a: number }[], x: Vec, t = log.length) => sum(log.slice(0, t).map((q) => q.a * stumpH(q.h, x)));
export interface RNode { v: number; c?: number; l?: RNode; r?: RNode }
/** One-dimensional regression tree. */
export function rtree(x: Vec, y: Vec, depth: number): RNode { const m = mean(y); if (!depth || x.length < 2) return { v: m }; const o = [...new Set(x)].sort((a, b) => a - b); let b = { e: Infinity, c: 0 }; for (let i = 1; i < o.length; i++) { const c = (o[i - 1] + o[i]) / 2, L = y.filter((_, q) => x[q] <= c), R = y.filter((_, q) => x[q] > c), ml = mean(L), mr = mean(R), e = sum(L.map((v) => (v - ml) ** 2)) + sum(R.map((v) => (v - mr) ** 2)); if (e < b.e - 1e-12) b = { e, c }; } if (b.e === Infinity) return { v: m }; const s = (f: (v: number) => boolean) => rtree(x.filter(f), y.filter((_, i) => f(x[i])), depth - 1); return { v: m, c: b.c, l: s((v) => v <= b.c), r: s((v) => v > b.c) }; }
export const rpred = (t: RNode, x: number): number => (t.l ? rpred(x <= t.c! ? t.l : t.r!, x) : t.v);
export function gboost(x: Vec, y: Vec, T: number, lr: number, depth = 1) { const base = mean(y); let F = y.map(() => base); const log: { F: Vec; r: Vec; t: RNode }[] = []; for (let i = 0; i < T; i++) { const r = y.map((v, q) => v - F[q]), t = rtree(x, r, depth); log.push({ F, r, t }); F = F.map((v, q) => v + lr * rpred(t, x[q])); } return { base, log, pred: (q: number, n = T) => base + lr * sum(log.slice(0, n).map((l) => rpred(l.t, q))) }; }
export const bootstrap = (n: number, seed: number) => { const r = rng(seed); return range(n).map(() => r.int(n)); };

/* ---- scores ---- */
export const confusion = (p: Vec, y: Vec, th: number) => { const c = { tp: 0, fp: 0, tn: 0, fn: 0 }; p.forEach((v, i) => { const h = v >= th; c[h ? (y[i] ? 'tp' : 'fp') : y[i] ? 'fn' : 'tn']++; }); return c; };
/** ROC points from the strictest threshold to the loosest. */
export const roc = (p: Vec, y: Vec): [number, number][] => { const P = sum(y), N = y.length - P; return [Infinity, ...[...new Set(p)].sort((a, b) => b - a)].map((t) => { const c = confusion(p, y, t); return [c.fp / N, c.tp / P]; }); };
export const auc = (r: [number, number][]) => sum(r.slice(1).map((q, i) => ((q[0] - r[i][0]) * (q[1] + r[i][1])) / 2));
export const folds = (n: number, k: number, seed = 0) => { const o = seed ? shuffle(range(n), rng(seed).u) : range(n); return range(k).map((i) => o.slice(Math.round((i * n) / k), Math.round(((i + 1) * n) / k))); };
export { cov, dot, eigSym, matvec, mul, norm, range, scale, solve, sum, transpose };
