import test from 'node:test';
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
registerHooks({ resolve(s, c, n) { try { return n(s, c); } catch (e) { if (s.startsWith('.')) return n(s + '.ts', c); throw e; } } });
const { drills, read } = await import('../src/lib/drills.ts');
const { rng } = await import('../src/lib/rand.ts');
for (const [id, d] of Object.entries(drills)) test(id, () => { const r = rng(1); for (let i = 0; i < 400; i++) { const m = d.make(r); assert.ok(Number.isFinite(m.a), m.q); assert.doesNotMatch(m.q + m.w, /NaN|undefined|Infinity/); const typed = read(String(+m.a.toPrecision(4)).replace('-', '−')); assert.ok(typed !== null && Math.abs(typed - m.a) <= Math.max(0.005 * Math.abs(m.a), 0.0051), `${m.q} ${m.a} ${typed}`); } });
test('typed answers', () => { assert.equal(read('3/8'), 0.375); assert.equal(read('−2'), -2); assert.equal(read('25%'), 0.25); assert.equal(read('0,5'), 0.5); assert.equal(read('abc'), null); assert.equal(read('1/0'), null); });
test('spot checks', () => { const r = rng(7); for (let i = 0; i < 200; i++) { const m = drills.eig.make(r), n = [...m.q.matchAll(/−?\d+/g)].map((x) => +x[0].replace('−', '-')).slice(-4), [a, b, c, d] = n; assert.ok(Math.abs((a - m.a) * (d - m.a) - b * c) < 1e-2, m.q); } });
