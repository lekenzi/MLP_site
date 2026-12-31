import { md } from './md';
/** Practice problems, one file per chapter. Each problem starts with ### and ends with an :::answer box. */
export async function exam() {
  const f = import.meta.glob<string>('../content/exam/*.md', { query: '?raw', import: 'default', eager: true });
  return Promise.all(Object.entries(f).sort().map(async ([p, s]) => { const n = s.match(/^### /gm)?.length ?? 0, a = s.match(/^:::answer/gm)?.length ?? 0; if (!n || n !== a) throw new Error(`${p}: ${n} problems, ${a} answers`); return { ch: +p.match(/(\d+)\.md$/)![1], n, html: await md(s) }; }));
}
