import { C, circle, f, line, memo, mix, text, type State } from '../kit';
import { film, lin, n2, seg, trail, type P } from '../motion';
import { range } from '../../lib/math';
import { gini, moons, nodes, tree, treeP, type Node } from '../../lib/ml';
import { chart, dots, duo, field, pct, read, sq, ticks } from '../parts';
type R2 = [number, number];
const D = moons(70, 5, 0.32), V = moons(300, 77, 0.32), R: R2 = [-2.3, 2.3], FULL = tree(D.X, D.y, 20, [-2.3, 2.3, -2.3, 2.3]), N = 70;
const leaves = (t: Node): number => (t.l ? leaves(t.l) + leaves(t.r!) : 1), risk = (t: Node): number => (t.l ? risk(t.l) + risk(t.r!) : (t.n / N) * gini(t.p));
const strip = (t: Node): Node => ({ ...t, l: undefined, r: undefined, j: undefined, c: undefined });
/** weakest-link pruning: collapse the split whose removal costs least impurity per leaf saved */
export const PATH = (() => { const o: { a: number; t: Node }[] = [{ a: 0, t: FULL }]; let t = FULL, a = 0; while (t.l) { let best = Infinity; const see = (n: Node) => { if (!n.l) return; best = Math.min(best, ((n.n / N) * gini(n.p) - risk(n)) / (leaves(n) - 1)); see(n.l); see(n.r!); }; see(t); const cut = (n: Node): Node => (!n.l ? n : ((n.n / N) * gini(n.p) - risk(n)) / (leaves(n) - 1) <= best + 1e-12 ? strip(n) : { ...n, l: cut(n.l), r: cut(n.r!) }); t = cut(t); a = Math.max(a, best); o.push({ a, t }); } return o; })();
const acc = (t: Node, X: number[][], y: number[]) => X.filter((x, i) => +(treeP(t, x) > 0.5) === y[i]).length / y.length, SC = PATH.map((p) => ({ a: p.a, n: leaves(p.t), tr: acc(p.t, D.X, D.y), va: acc(p.t, V.X, V.y) }));
export const treeAt = (al: number) => { let i = 0; PATH.forEach((p, j) => { if (p.a <= al + 1e-12) i = j; }); return i; };
const MX = 0.08, prune = (s: State, k: number, t: number) => {
  const al = k === 0 ? 0 : k === 1 ? s.a * lin(t, 0, 0.9) : s.a, i = treeAt(al), T = PATH[i].t, A = sq(R, R, {}), G = nodes(T); let o = field(A, R, R, 36, (x, y) => { const p = treeP(T, [x, y]); return [0.12 + 0.3 * Math.abs(p - 0.5) * 2, p > 0.5 ? 1 : 0]; }) + A.axes; G.filter((n) => n.l).forEach((n) => { const b = n.box, u = k === 0 ? seg(t, Math.min(0.8, n.depth * 0.1), Math.min(0.8, n.depth * 0.1) + 0.2) : 1; o += n.j === 0 ? line(n2(A.X(n.c!)), n2(A.Y(b[3])), n2(A.X(n.c!)), n2(A.Y(b[3]) + (A.Y(b[2]) - A.Y(b[3])) * u), C.ink) : line(n2(A.X(b[0])), n2(A.Y(n.c!)), n2(A.X(b[0]) + (A.X(b[1]) - A.X(b[0])) * u), n2(A.Y(n.c!)), C.ink); }); o += dots(A, D.X, D.y, 4.8);
  const K = chart([0, MX], [0.45, 1.02], { xt: ticks(0, 0.04, 0.08), yt: [[0.5, '50%'], [1, '100%']], xl: 'ccp_alpha', yl: 'accuracy' }, 150, 30), st = (q: 'tr' | 'va', c: string) => { const p: P[] = []; SC.forEach((v, j) => { if (v.a > al) return; const e = Math.min(al, SC[j + 1]?.a ?? MX, MX); p.push([K.X(v.a), K.Y(v[q])], [K.X(e), K.Y(v[q])]); }); return trail(p, c, 3) + circle(n2(K.X(al)), n2(K.Y(SC[i][q])), n2(k === 2 ? 5 + 3 * Math.abs(Math.sin(t * 6)) : 5), c); }; return duo(s, o, K.axes + (k ? st('tr', C.q) + st('va', C.bad) : '') + read(42, 240, [['leaves', String(SC[i].n)], ['training', pct(SC[i].tr), C.q], ['new data', pct(SC[i].va), C.bad]], 100, 0), 'A decision tree is pruned back while the penalty grows', 280);
};
export default {
  'prune-path': film({ title: 'Grow the tree fully, then cut it back', src: 'Seventy made-up training points, 300 new ones for checking.', controls: [{ k: 'a', type: 'range', label: 'ccp_alpha', min: 0, max: 0.08, step: 0.002, v: 0.016, f: (v) => f(v, 3) }], scenes: (s) => { const e = SC[treeAt(s.a)]; return [[3.5, `Without limits the tree has ${SC[0].n} leaves and makes no training mistake. Some boxes hold a single odd point.`], [6, 'Raise the price per leaf. Again and again the split that helps least for its leaves is removed.'], [4, `At ${f(s.a, 3)} there ${e.n === 1 ? 'is 1 leaf' : `are ${e.n} leaves`}: ${pct(e.tr)} on the training points, ${pct(e.va)} on new ones, against ${pct(SC[0].va)} for the full tree.`]]; }, draw: prune }),
};
