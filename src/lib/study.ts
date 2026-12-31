import { md } from './md';
const files = (r: Record<string, string>) => Object.entries(r).sort().map(([f, s]) => ({ ch: +f.match(/(\d+)\.md$/)![1], s, f }));
const inline = async (s: string) => (await md(s)).replace(/^<p>|<\/p>\s*$/g, '');
export async function cards() {
  const out: { ch: number; front: string; back: string }[] = [];
  for (const { ch, s, f } of files(import.meta.glob<string>('../content/cards/*.md', { query: '?raw', import: 'default', eager: true })))
    for (const l of s.trim().split('\n')) { const p = l.split(' :: '); if (p.length !== 2) throw new Error(`${f}: bad card: ${l}`); out.push({ ch, front: await inline(p[0]), back: await inline(p[1]) }); }
  return out;
}
export async function quiz() {
  const out: { ch: number; q: string; opts: { h: string; ok: boolean }[]; why: string }[] = [];
  for (const { ch, s, f } of files(import.meta.glob<string>('../content/quiz/*.md', { query: '?raw', import: 'default', eager: true })))
    for (const part of s.split(/^## /m).slice(1)) {
      const opts = [...part.matchAll(/^- \[(x| )\] (.*)$/gm)], why = part.match(/^@why (.*)$/m)?.[1];
      if (opts.length !== 4 || opts.filter((o) => o[1] === 'x').length !== 1 || !why) throw new Error(`${f}: bad question: ${part.slice(0, 60)}`);
      out.push({ ch, q: await inline(part.split('\n')[0]), opts: await Promise.all(opts.map(async (o) => ({ h: await inline(o[2]), ok: o[1] === 'x' }))), why: await inline(why) });
    }
  return out;
}
