import site from '../site.mjs';
const KEY = site.key; let done: number[] = [];
try { done = JSON.parse(localStorage.getItem(KEY) ?? '[]'); } catch {}
const paint = () => document.querySelectorAll<HTMLElement>('a[data-ch]').forEach((a) => a.classList.toggle('ticked', done.includes(+a.dataset.ch!)));
const box = document.getElementById('done') as HTMLInputElement | null;
if (box) { const n = +box.dataset.n!; box.checked = done.includes(n); box.onchange = () => { done = box.checked ? [...new Set([...done, n])] : done.filter((x) => x !== n); try { localStorage.setItem(KEY, JSON.stringify(done)); } catch {} paint(); }; }
paint();
const reveal = () => { const d = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1))); if (d instanceof HTMLDetailsElement) d.open = true; };
addEventListener("hashchange", reveal); reveal(); export {};
