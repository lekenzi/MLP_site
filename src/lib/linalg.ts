/** Small dense linear algebra. No drawing code. */
import { dot, matvec, range, sum, transpose, type Mat, type Vec } from './math';
import { rng } from './rand';
export const mul = (A: Mat, B: Mat): Mat => { const T = transpose(B); return A.map((r) => T.map((c) => dot(r, c))); };
export const norm = (v: Vec) => Math.sqrt(dot(v, v));
export const scale = (v: Vec, s: number) => v.map((x) => x * s);
export const eye = (n: number): Mat => range(n).map((i) => range(n).map((j) => +(i === j)));
/** Eigenvalues (largest first) and orthonormal eigenvectors (rows of `vectors`) of a symmetric matrix, by Jacobi rotations. */
export function eigSym(S: Mat): { values: Vec; vectors: Mat } {
  const n = S.length, A = S.map((r) => [...r]), V = eye(n);
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2; if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { if (Math.abs(A[p][q]) < 1e-15) continue; const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c; for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; } }
  }
  const o = range(n).sort((a, b) => A[b][b] - A[a][a]); return { values: o.map((i) => A[i][i]), vectors: o.map((i) => range(n).map((k) => V[k][i])) };
}
/** A = sum of s[i] u[i] v[i]^T, from the eigenvectors of A^T A. */
export function svd(A: Mat): { u: Mat; s: Vec; v: Mat } { const e = eigSym(mul(transpose(A), A)), s = e.values.map((x) => Math.sqrt(Math.max(0, x))), top = s[0] || 1; return { v: e.vectors, s, u: e.vectors.map((v, i) => (s[i] > 1e-9 * top ? scale(matvec(A, v), 1 / s[i]) : A.map(() => 0))) }; }
export const lowRank = (d: { u: Mat; s: Vec; v: Mat }, k: number): Mat => d.u[0].map((_, i) => d.v[0].map((_, j) => sum(range(Math.min(k, d.s.length)).map((r) => d.s[r] * d.u[r][i] * d.v[r][j]))));
export const frob = (A: Mat) => Math.sqrt(sum(A.map((r) => dot(r, r))));
export const sub = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((v, j) => v - B[i][j]));
/** Real eigenvalues of a 2x2 matrix, larger size first, with unit eigenvectors; null if they are complex. */
export function eig2(M: Mat): { values: Vec; vectors: Mat } | null { const [[a, b], [c, d]] = M, t = a + d, D = t * t / 4 - (a * d - b * c); if (D < -1e-12) return null; const r = Math.sqrt(Math.max(0, D)), l = [t / 2 + r, t / 2 - r].sort((x, y) => Math.abs(y) - Math.abs(x)); const vec = (x: number): Vec => { const v = Math.abs(b) > 1e-12 ? [b, x - a] : Math.abs(c) > 1e-12 ? [x - d, c] : Math.abs(x - a) <= Math.abs(x - d) ? [1, 0] : [0, 1]; return scale(v, 1 / norm(v)); }; return { values: l, vectors: l.map(vec) }; }
export const powers = (M: Mat, v: Vec, n: number) => { const o = [v]; for (let i = 0; i < n; i++) o.push(matvec(M, o[i])); return o; };
export const centre = (X: Mat): Mat => { const m = X[0].map((_, j) => sum(X.map((r) => r[j])) / X.length); return X.map((r) => r.map((v, j) => v - m[j])); };
export const cov = (X: Mat): Mat => mul(transpose(X), X).map((r) => r.map((v) => v / X.length));
/** Average squared length kept along a unit direction, and average squared distance to it. X must be centred. */
export const along = (X: Mat, u: Vec) => { const kept = sum(X.map((x) => dot(x, u) ** 2)) / X.length; return { kept, lost: sum(X.map((x) => dot(x, x))) / X.length - kept }; };
/** Two-dimensional cloud, long axis at `deg`, with standard deviations a and b. */
export function cloud(deg: number, a: number, b: number, n = 40, seed = 2): Mat { const r = rng(seed), t = (deg * Math.PI) / 180; return centre(range(n).map(() => { const p = a * r.n(), q = b * r.n(); return [p * Math.cos(t) - q * Math.sin(t), p * Math.sin(t) + q * Math.cos(t)]; })); }
/** Solve A x = b by Gaussian elimination with pivoting. */
export function solve(A: Mat, b: Vec): Vec { const n = b.length, M = A.map((r, i) => [...r, b[i]]); for (let i = 0; i < n; i++) { let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r; [M[i], M[p]] = [M[p], M[i]]; for (let r = i + 1; r < n; r++) { const f = M[r][i] / M[i][i]; for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c]; } } const x = Array(n).fill(0); for (let i = n - 1; i >= 0; i--) x[i] = (M[i][n] - sum(range(n - i - 1).map((k) => M[i][i + 1 + k] * x[i + 1 + k]))) / M[i][i]; return x; }
/** Small test pictures, values 0 to 1. */
export const IMG: Record<string, Mat> = (() => { const n = 28, mk = (f: (x: number, y: number) => number) => range(n).map((i) => range(n).map((j) => Math.max(0, Math.min(1, f((j + 0.5) / n, (i + 0.5) / n))))), r = rng(4), d = (x: number, y: number, a: number, b: number) => Math.hypot(x - a, y - b);
  return { face: mk((x, y) => (d(x, y, 0.5, 0.5) < 0.44 ? (d(x, y, 0.34, 0.38) < 0.07 || d(x, y, 0.66, 0.38) < 0.07 ? 0.05 : d(x, y, 0.5, 0.52) < 0.24 && d(x, y, 0.5, 0.52) > 0.17 && y > 0.6 ? 0.1 : 0.85 - 0.25 * y) : 0.2)), plaid: mk((x, y) => 0.5 + 0.25 * Math.sign(Math.sin(18 * x)) + 0.25 * Math.sign(Math.sin(18 * y))), disc: mk((x, y) => (d(x, y, 0.5, 0.5) < 0.35 ? 0.9 : 0.1)), noise: mk(() => r.u()) }; })();
