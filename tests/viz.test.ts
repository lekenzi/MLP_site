import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
registerHooks({ resolve: (s, c, n) => (/^\.{1,2}\//.test(s) && !s.endsWith('.ts') ? n(s + '.ts', c) : n(s, c)) });
const dir = new URL('../src/viz/packs/', import.meta.url), names = new Set<string>();
const { defaults } = await import('../src/viz/kit.ts');
for (const file of readdirSync(dir).filter((x) => x.endsWith('.ts'))) {
  const pack = (await import(new URL(file, dir).href)).default;
  for (const [name, z] of Object.entries<any>(pack)) {
    names.add(name);
    // VIZ=pca (or VIZ=pca,svm) draws only those packs, so the parts can run side by side; without it everything is drawn
    if (process.env.VIZ && !process.env.VIZ.split(',').includes(name.split('-')[0])) continue;
    test(name, () => {
      const base = defaults(z), cases = [base];
      for (const c of z.controls ?? []) {
        if (c.type === 'range') cases.push({ ...base, [c.k]: c.min }, { ...base, [c.k]: c.max });
        if (c.type === 'select') cases.push(...c.opts.map((o: string[]) => ({ ...base, [c.k]: o[0] })));
        if (c.type === 'check') cases.push({ ...base, [c.k]: !c.v });
      }
      cases.push(...cases.map((c) => ({ ...c, nw: true })));
      for (const s of cases) for (let i = 0; i < Math.max(1, z.steps?.(s) ?? 1); i++) for (const t of z.film ? [0, 0.13, 0.31, 0.5, 0.68, 0.87, 1] : [0, 0.5, 1]) {
        const out = z.draw(structuredClone(s), i, t) + (z.say?.(s, i) ?? '');
        if (/NaN|undefined|Infinity|\[object/.test(out)) assert.fail(`${name} step ${i} t ${t} ${JSON.stringify(s)}: ${out.match(/.{40}(NaN|undefined|Infinity|\[object).{20}/)?.[0]}`);
      }
    });
  }
}
test('every animation used in a page exists, and every one is used', () => {
  const used = new Set<string>(); const base = new URL('../src/content/', import.meta.url);
  for (const d of ['chapters']) for (const f of readdirSync(new URL(d + '/', base))) for (const m of readFileSync(new URL(`${d}/${f}`, base), 'utf8').matchAll(/::viz\{name=([\w-]+)\}/g)) used.add(m[1]);
  assert.deepEqual([...used].filter((x) => !names.has(x)), []); assert.deepEqual([...names].filter((x) => !used.has(x)), []);
});
