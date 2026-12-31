import test from 'node:test';
import assert from 'node:assert/strict';
import { EX, act, backward, dact, forward, initNet, loss, numGrad, paramCount, relErr, scoreGrad, softmax, sum, trainStep, update, gauss, rng, type Act, type Task } from '../src/lib/math.ts';
const near = (a: number, b: number, e = 1e-9) => assert.ok(Math.abs(a - b) < e, `${a} vs ${b}`);
const ACTS: Act[] = ['sigmoid', 'tanh', 'relu', 'linear'];

test('activation slopes match finite differences', () => { for (const g of ACTS) for (const a of [-3, -0.7, 0.4, 2.5]) near(dact[g](a), (act[g](a + 1e-6) - act[g](a - 1e-6)) / 2e-6, 1e-7); });
test('softmax sums to 1, ignores shifts and survives huge scores', () => { near(sum(softmax([2, 1, -3])), 1); softmax([2, 1, -3]).forEach((p, i) => near(p, softmax([102, 101, 97])[i])); assert.deepEqual(softmax([2000, 0]), [1, 0]); });
test('backprop matches numerical gradients for every weight, bias, activation and loss', () => {
  for (const g of ACTS) for (const task of ['class', 'real'] as Task[]) for (const seed of [1, 2, 3]) {
    const n = initNet([3, 4, 5, 2], g, seed, 0.7), r = rng(seed + 9), x = [gauss(r), gauss(r), gauss(r)], y = task === 'class' ? [0, 1] : [0.3, -1.2], G = backward(n, x, y, task);
    n.W.forEach((W, i) => W.forEach((row, j) => { row.forEach((_, k) => near(G.W[i][j][k], numGrad(n, x, y, i, j, k, 1e-5, true, task), 1e-6));
      const e = 1e-5, at = (v: number) => loss({ ...n, b: n.b.map((b, p) => (p === i ? b.map((z, q) => (q === j ? z + v : z)) : b)) }, x, y, task); near(G.b[i][j], (at(e) - at(-e)) / (2 * e), 1e-6); }));
  }
});
test('dL/dh matches moving a hidden value directly', () => {
  const { net, x, y } = EX, G = backward(net, x, y), h2 = G.pass.h[2], L = (h: number[]) => loss({ ...net, W: [net.W[2]], b: [net.b[2]] }, h, y);
  h2.forEach((_, i) => { const p = [...h2], m = [...h2]; p[i] += 1e-5; m[i] -= 1e-5; near(G.dh[1][i], (L(p) - L(m)) / 2e-5, 1e-8); });
});
test('output gradients sum to zero for softmax with cross-entropy', () => near(sum(backward(EX.net, EX.x, EX.y).d[2]), 0));
test('loss is minus log of the probability of the true class', () => near(loss(EX.net, EX.x, EX.y), -Math.log(forward(EX.net, EX.x).yhat[0])));
test('a small step downhill lowers the loss', () => { const G = backward(EX.net, EX.x, EX.y); assert.ok(loss(update(EX.net, G, 0.5), EX.x, EX.y) < loss(EX.net, EX.x, EX.y)); });
test('the gradient check catches a missing slope', () => { const G = backward(EX.net, EX.x, EX.y, 'class', true); assert.ok(relErr(G.W[0][0][0], numGrad(EX.net, EX.x, EX.y, 0, 0, 0, 1e-5)) > 0.1); });
test('forward differences are first order, centred differences second order', () => {
  const T = backward(EX.net, EX.x, EX.y).W[1][0][0], E = (e: number, c: boolean) => Math.abs(numGrad(EX.net, EX.x, EX.y, 1, 0, 0, e, c) - T);
  assert.ok(Math.abs(E(0.1, false) / E(0.01, false) - 10) < 1.5); assert.ok(Math.abs(E(0.1, true) / E(0.01, true) - 100) < 5);
});
test('parameter counts', () => { assert.equal(paramCount([2, 2, 2, 2]), 18); assert.equal(paramCount([784, 100, 100, 10]), 89610); });
test('training solves XOR', () => { const X = [[0, 0], [0, 1], [1, 0], [1, 1]], Y = [[1, 0], [0, 1], [0, 1], [1, 0]]; let n = initNet([2, 4, 2], 'tanh', 3); for (let i = 0; i < 1500; i++) n = trainStep(n, X, Y, 0.5); X.forEach((x, i) => assert.ok(loss(n, x, Y[i]) < 0.05)); });
test('score gradients match finite differences for both losses', () => { for (const k of ['ce', 'se'] as const) { const z = [2, -1, 0.5], y = [0, 1, 0]; scoreGrad(z, y, k).g.forEach((g, i) => { const m = (e: number) => scoreGrad(z.map((v, j) => (j === i ? v + e : v)), y, k).loss; near(g, (m(1e-5) - m(-1e-5)) / 2e-5, 1e-8); }); } });
test('squared error stalls on a confident mistake, cross-entropy does not', () => { const z = [10, 0], y = [0, 1]; assert.ok(Math.abs(scoreGrad(z, y, 'ce').g[1]) > 0.99); assert.ok(Math.abs(scoreGrad(z, y, 'se').g[1]) < 1e-3); });
