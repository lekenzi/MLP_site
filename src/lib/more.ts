import { md } from './md';
/** One file per chapter in content/more: "## Going deeper", "## Where it is used" and "## Worked problems". Every case names a source, every problem has a solution. */
export const PARTS = [['deeper', 'Going deeper'], ['uses', 'Where it is used'], ['problems', 'Worked problems']] as const;
export type More = { ch: number; html: Record<string, string>; cases: string[]; problems: number };
export function parts(s: string, p = '') {
  const out: Record<string, string> = {};
  for (const [id, title] of PARTS) {
    const a = s.split(new RegExp(`^## ${title}\\n`, 'm'));
    if (a.length !== 2) throw new Error(`${p}: needs one "${title}"`);
    out[id] = a[1].split(/^## /m)[0].trim();
  }
  const cases = [...out.uses.matchAll(/^:::used\[(.+)\]\n([\s\S]*?)^:::$/gm)], q = out.problems.match(/^### /gm)?.length ?? 0, a = out.problems.match(/^:::answer/gm)?.length ?? 0;
  if (cases.length < 2) throw new Error(`${p}: ${cases.length} cases`);
  for (const c of cases) for (const need of ['**Why this method.**', '**Limits.**', '**Source']) if (!c[2].includes(need)) throw new Error(`${p}: "${c[1]}" lacks ${need}`);
  for (const c of cases) if (!/\]\(https:\/\//.test(c[2])) throw new Error(`${p}: "${c[1]}" has no link`);
  if (q < 3 || q !== a) throw new Error(`${p}: ${q} problems, ${a} solutions`);
  return { out, cases: cases.map((c) => c[1]), problems: q };
}
export async function more(): Promise<More[]> {
  const f = import.meta.glob<string>('../content/more/*.md', { query: '?raw', import: 'default', eager: true });
  return Promise.all(Object.entries(f).sort().map(async ([p, s]) => {
    const { out, cases, problems } = parts(s, p), html: Record<string, string> = {};
    for (const k of Object.keys(out)) html[k] = await md(out[k]);
    return { ch: +p.match(/(\d+)\.md$/)![1], html, cases, problems };
  }));
}
