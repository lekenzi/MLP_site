import { C, circle, clamp, f, line, memo, rect, text, type State, type Viz } from '../kit';
import { film, n2, seg, type Scene } from '../motion';
import { dots, duo, ellipse, field, pct, read, sq } from '../parts';
import { add, det2, gda, inv2, quad2, range, sig, sum } from '../../lib/ml';
import { rng } from '../../lib/rand';
/* ---- naive Bayes: evidence adds up in log odds ---- */
const WORDS = ['free', 'winner', 'meeting', 'invoice', 'thanks'], SPAM = [30, 18, 2, 12, 5], HAM = [6, 1, 30, 14, 36], NS = 40, NH = 60;
const nb = (s: State, k: number, t: number) => {
  const on = WORDS.map((_, i) => !!s['w' + i]), a = s.lap, ps = SPAM.map((c) => (c + a) / (NS + 2 * a)), ph = HAM.map((c) => (c + a) / (NH + 2 * a)), prior = Math.log(NS / NH), L = on.map((v, i) => Math.log((v ? ps[i] : 1 - ps[i]) / (v ? ph[i] : 1 - ph[i]))); const H = (v: number) => 195 + clamp(v, -6, 6) * 28; let o = '', z = 0;
  o += text(30, 22, 'spam-free side', { sz: 13, c: C.mut, an: 'start' }) + text(360, 22, 'spam side', { sz: 13, c: C.mut, an: 'end' }) + line(195, 30, 195, 330, C.mut); const step = (i: number) => (k > i ? 1 : k === i ? seg(t, 0.1, 0.8) : 0);
  [prior, ...L].forEach((v, i) => { const u = step(i), y = 44 + i * 47; if (u > 0) { const a0 = H(z), a1 = H(z + v * u); o += rect(n2(Math.min(a0, a1)), y, n2(Math.abs(a1 - a0)), 26, v >= 0 ? C.bad : C.v, { opacity: 0.75, rx: 3 }) + line(n2(a1), y, n2(a1), y + 47, C.ink, { 'stroke-dasharray': '3 3', 'stroke-width': 1 }); z += v * u; } o += text(v >= 0 ? 185 : 205, y + 18, '', {}) + text(v >= 0 ? 8 : 382, y + 40, i ? `${WORDS[i - 1]}: ${on[i - 1] ? 'yes' : 'no'}` : 'prior', { sz: 13, an: v >= 0 ? 'start' : 'end', opacity: i <= k ? 1 : 0.35 }); });
  o += circle(n2(H(z)), 348, 8, C.ink) + line(27, 348, 363, 348, C.line) + [-6, -3, 0, 3, 6].map((v) => text(H(v), 374, String(v).replace('-', '−'), { sz: 12, c: C.mut })).join(''); const c = Math.min(5, k); return duo(s, o, read(20, 24, [[c ? `P(${WORDS[c - 1]} = ${on[c - 1] ? 'yes' : 'no'} | spam)` : 'share of spam', c ? f(on[c - 1] ? ps[c - 1] : 1 - ps[c - 1], 3) : pct(NS / (NS + NH)), C.bad], [c ? 'same for good mail' : 'share of good mail', c ? f(on[c - 1] ? ph[c - 1] : 1 - ph[c - 1], 3) : pct(NH / (NS + NH)), C.v], ['log odds so far', f(z)], ['chance of spam', pct(sig(z), 1), C.a]], 0, 56), 'Each word pushes the log odds towards spam or away from it', 240);
};
const total = (s: State) => { const a = s.lap; return Math.log(NS / NH) + sum(WORDS.map((_, i) => { const p = (SPAM[i] + a) / (NS + 2 * a), q = (HAM[i] + a) / (NH + 2 * a); return s['w' + i] ? Math.log(p / q) : Math.log((1 - p) / (1 - q)); })); };
/* ---- Gaussian discriminant analysis ---- */
const DG = memo((d: string) => { const r = rng(17), X = range(70).map((i) => { const c = i % 2, u = r.n(), v = r.n(); return d === 'same' || !c ? [(c ? 1.1 : -1) + 0.75 * u, (c ? 0.7 : -0.5) + 0.5 * u + 0.5 * v] : [0.9 + 0.35 * u, 0.6 + 0.95 * v]; }), y = range(70).map((i) => i % 2), g = gda(X, y); return { X, y, g }; });
const R: [number, number] = [-3.4, 3.4];
const gd = (s: State, k: number, t: number) => {
  const { X, y, g } = DG(s.d), sh = s.m === 'lda', S = sh ? [g.P, g.P] : g.S, P0 = sq(R), lr = Math.log(s.pr / (1 - s.pr)), z = (x: number[]) => lr + Math.log(det2(S[0]) / det2(S[1])) / 2 - quad2(inv2(S[1]), add(x, g.m[1], -1)) / 2 + quad2(inv2(S[0]), add(x, g.m[0], -1)) / 2, u = k > 2 ? 1 : k === 2 ? seg(t, 0.1, 0.7) : 0, m = seg(t, 0.05, 0.4), e = k === 0 ? 0 : k === 1 ? seg(t, 0.4, 0.9) : 1; let o = '';
  if (u) o += field(P0, R, R, 44, (a, b) => { const q = z([a, b]); return [0.42 * u * Math.abs(sig(q) - 0.5) + 0.06 * u, +(q > 0)]; }); o += P0.axes + dots(P0, X, y, 5, (i) => ({ op: k === 0 ? seg(t, i / 100, i / 100 + 0.2) : 0.75 }));
  if (k >= 1) [0, 1].forEach((c) => { const mu = g.m[c], q = k === 1 ? mu.map((v, j) => X[c][j] + (v - X[c][j]) * m) : mu; if (e) [1, 2].forEach((r) => (o += ellipse(P0, mu, S[c], r * e, c ? C.q : C.k, { 'stroke-width': 2.2 }))); o += circle(n2(P0.X(q[0])), n2(P0.Y(q[1])), 8, C.bg, { stroke: c ? C.q : C.k, 'stroke-width': 4 }); });
  let b = read(20, 24, [['share of class 1 (circles)', pct(s.pr), C.q]]); if (k >= 1) b += read(20, 80, [['mean of squares', `(${f(g.m[0][0])}, ${f(g.m[0][1])})`, C.k], ['mean of circles', `(${f(g.m[1][0])}, ${f(g.m[1][1])})`, C.q]], 0, 52);
  if (k === 3) { const a = 2 * Math.PI * t, x = [2.2 * Math.cos(a), 1.8 * Math.sin(a)], p = sig(z(x)); o += circle(n2(P0.X(x[0])), n2(P0.Y(x[1])), 9, C.a, { stroke: C.bg, 'stroke-width': 2 }); b += read(20, 190, [['P(circle | this spot)', pct(p, 1), C.a]]); }
  return duo(s, o, b, 'Two Gaussians are fitted and Bayes’ rule draws the border between them', 230);
};
export default {
  'bayes-words': film({ title: 'Every word is a push', src: 'Word counts from 100 made-up emails, 40 spam and 60 good.', controls: [...WORDS.map((w, i) => ({ k: 'w' + i, type: 'check' as const, label: `contains “${w}”`, v: i === 0 || i === 3 })), { k: 'lap', type: 'range', label: 'Smoothing count', min: 0, max: 10, v: 1 }], scenes: (s) => [[2.5, 'Before reading a word: spam is less common than good mail, so the marker starts a little to the left.'], ...WORDS.map((w, i): Scene => [2.6, `“${w}” is ${s['w' + i] ? 'in' : 'not in'} the email. Its push is the log of how much more often that happens in spam than in good mail.`]), [3, `Add all the pushes: ${f(total(s))}. ${total(s) > 0 ? 'Right of 0, so call it spam.' : 'Not right of 0, so let it through.'}`]], draw: nb }),
} satisfies Record<string, Viz>;
