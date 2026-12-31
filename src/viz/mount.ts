import { defaults, ease, esc, type State, type Viz } from './kit';
const packs = import.meta.glob<{ default: Record<string, Viz> }>('./packs/*.ts');
/** 'pca-spin' lives in packs/pca.ts */
const load = (name: string) => { const p = packs[`./packs/${name.split('-')[0]}.ts`]; return p ? p().then((m) => m.default) : Promise.resolve({} as Record<string, Viz>); };
const still = matchMedia('(prefers-reduced-motion: reduce)');
let uid = 0;

const formOf = (z: Viz, id: string) => z.controls ? `<form class="ctl">${z.controls.map((c) => {
    const i = `${id}-${c.k}`;
    if (c.type === 'range') return `<label for="${i}">${esc(c.label)} <output>${esc(c.f ? c.f(c.v) : c.v)}</output><input id="${i}" name="${c.k}" type="range" min="${c.min}" max="${c.max}" step="${c.step ?? 1}" value="${c.v}"></label>`;
    if (c.type === 'select') return `<label for="${i}">${esc(c.label)}<select id="${i}" name="${c.k}">${c.opts.map(([v, l]) => `<option value="${esc(v)}"${v === c.v ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select></label>`;
    if (c.type === 'check') return `<label class="chk" for="${i}"><input id="${i}" name="${c.k}" type="checkbox"${c.v ? ' checked' : ''}> ${esc(c.label)}</label>`;
    return `<label class="${c.wide ? 'wide' : ''}" for="${i}">${esc(c.label)}<input id="${i}" name="${c.k}" type="text" value="${esc(c.v)}" autocomplete="off" spellcheck="false"></label>`;
  }).join('')}</form>` : '';
/** Keep the form and the state together. */
function wire(el: HTMLElement, z: Viz, s: State, id: string, then: () => void) {
  el.querySelector('form')?.addEventListener('submit', (e) => e.preventDefault());
  el.querySelector('form')?.addEventListener('input', (e) => { const i = e.target as HTMLInputElement, c = z.controls!.find((c) => c.k === i.name)!; s[c.k] = c.type === 'range' ? +i.value : c.type === 'check' ? i.checked : i.value; if (c.type === 'range') el.querySelector(`#${id}-${c.k}`)!.closest('label')!.querySelector('output')!.textContent = String(c.f ? c.f(s[c.k]) : s[c.k]); then(); });
}

/** A film: starts when it comes into view, stops when it leaves, repeats. The slider moves through time, Back and Next through scenes. */
function mountFilm(el: HTMLElement, z: Viz) {
  const s = defaults(z), id = 'v' + ++uid; let T = 0, want = !still.matches, seen = false, last = 0, hold = 0, speed = 1, raf = 0, slow = 0;
  el.classList.add('film');
  el.innerHTML = `<h4>${esc(z.title)}</h4>${formOf(z, id)}<div class="stage" tabindex="0" role="group" aria-label="${esc(z.title)}"></div><p class="say"></p><div class="bar"><button type="button" data-a="play"></button><button type="button" data-a="back" aria-label="Previous scene">Back</button><button type="button" data-a="next" aria-label="Next scene">Next</button><button type="button" data-a="speed" aria-label="Speed">1×</button><input type="range" min="0" step="0.01" value="0" aria-label="Time"><output></output></div>${z.src ? `<p class="from">${esc(z.src)}</p>` : ''}`;
  const stage = el.querySelector<HTMLElement>('.stage')!, say = el.querySelector<HTMLElement>('.say')!, bar = el.querySelector('.bar')!, time = bar.querySelector('input')!, out = bar.querySelector('output')!, btn = bar.querySelector<HTMLElement>('[data-a=play]')!;
  const len = () => z.film!(s), total = () => len().reduce((a, b) => a + b, 0);
  const place = () => { const L = len(); let k = 0, t = T; while (k < L.length - 1 && t >= L[k]) t -= L[k++]; return { k, t: Math.min(1, t / L[k]), n: L.length, L }; };
  const draw = () => {
    s.cw = stage.clientWidth || 999; s.nw = s.cw < 460; const { k, t, n } = place(), a = performance.now();
    try { stage.innerHTML = z.draw(s, k, t); } catch (e) { console.error(z.title, e); stage.innerHTML = '<p>That input can’t be drawn. Change it.</p>'; }
    slow = performance.now() - a; const w = z.say?.(s, k) ?? ''; if (say.textContent !== w) say.textContent = w;
    time.max = String(total()); time.value = String(T); time.setAttribute('aria-valuetext', `Scene ${k + 1} of ${n}`); out.textContent = `${k + 1} / ${n}`; const l = want ? 'Pause' : 'Play'; if (btn.textContent !== l) btn.textContent = l;
  };
  const tick = (now: number) => { raf = 0; if (!el.isConnected || !want || !seen) return; const d = Math.min(0.1, (now - last) / 1000); if (slow < 9 || now - last > 30) { last = now; const m = total(); if (T >= m) { hold += d; if (hold > 1.6) { T = 0; hold = 0; draw(); } } else { T = Math.min(m, T + d * speed); draw(); } } raf = requestAnimationFrame(tick); };
  const run = () => { if (!raf && want && seen) { last = performance.now(); raf = requestAnimationFrame(tick); } };
  const set = (x: number) => { T = Math.max(0, Math.min(total(), x)); hold = 0; draw(); };
  bar.addEventListener('click', (e) => { const a = (e.target as HTMLElement).dataset.a; if (!a) return; if (a === 'play') { want = !want; if (want && T >= total() - 0.02) T = 0; draw(); run(); } else if (a === 'speed') { speed = speed === 1 ? 2 : speed === 2 ? 0.5 : 1; (e.target as HTMLElement).textContent = speed === 0.5 ? '½×' : speed + '×'; } else { const { k, L } = place(), at = (i: number) => L.slice(0, i).reduce((x, y) => x + y, 0) + 1e-6; set(a === 'next' ? at(Math.min(L.length - 1, k + 1)) : at(T - at(k) > 0.8 ? k : Math.max(0, k - 1))); } });
  time.addEventListener('input', () => { want = false; set(+time.value); });
  wire(el, z, s, id, () => { T = Math.min(T, total()); draw(); });
  draw();
  new IntersectionObserver((es) => { seen = es.at(-1)!.isIntersecting; run(); }, { threshold: 0.25 }).observe(stage);
  new ResizeObserver(() => { if (stage.clientWidth && s.cw !== stage.clientWidth) draw(); }).observe(stage);
}

export function mount(el: HTMLElement, z: Viz) {
  if (z.film) return mountFilm(el, z);
  const s = defaults(z), id = 'v' + ++uid;
  let step = z.start ?? 0, t = 1, playing = false, raf = 0, last = 0;
  const n = () => Math.max(1, z.steps?.(s) ?? 1), many = !!z.steps;
  el.innerHTML = `<h4>${esc(z.title)}</h4>${formOf(z, id)}<div class="stage" tabindex="0" role="group" aria-label="${esc(z.title)}"></div><p class="say"${many ? ' aria-live="polite"' : ''}></p>${many ? `<div class="bar"><button data-a="play">Play</button><button data-a="back">Back</button><button data-a="next">Next</button><button data-a="reset">Reset</button><input type="range" min="0" value="0" aria-label="Step"><output></output></div>` : ''}`;
  const stage = el.querySelector<HTMLElement>('.stage')!, say = el.querySelector<HTMLElement>('.say')!, bar = el.querySelector('.bar');
  const draw = () => {
    s.nw = stage.clientWidth > 0 && stage.clientWidth < 460;
    step = Math.min(step, n() - 1);
    try { stage.innerHTML = z.draw(s, step, ease(t)); } catch (e) { console.error(z.title, e); stage.innerHTML = '<p>That input can’t be drawn. Change it, or press Reset.</p>'; }
    const line = z.say?.(s, step) ?? ''; if (say.textContent !== line) say.textContent = line; say.hidden = !line;
    if (bar) { const r = bar.querySelector('input')!; r.max = String(n() - 1); r.value = String(step); bar.querySelector('output')!.textContent = `${step + 1} / ${n()}`; bar.querySelector('[data-a=play]')!.textContent = playing ? 'Pause' : 'Play'; }
  };
  const tick = (now: number) => {
    if (!el.isConnected) return; t = Math.min(1, t + (now - last) / ((z.ms ?? 900) * 0.62)); last = now; hold = t < 1 ? 0 : hold + 1; draw();
    if (t < 1) raf = requestAnimationFrame(tick);
    else if (playing) { if (step < n() - 1) wait = window.setTimeout(() => go(step + 1), (z.ms ?? 900) * (still.matches ? 1 : 0.38)); else { playing = false; draw(); } }
  };
  let wait = 0, hold = 0;
  const go = (k: number, anim = true) => { clearTimeout(wait); cancelAnimationFrame(raf); step = Math.max(0, Math.min(n() - 1, k)); t = anim && !still.matches ? 0 : 1; last = performance.now(); draw(); raf = requestAnimationFrame(tick); };
  const pause = () => { playing = false; clearTimeout(wait); };
  bar?.addEventListener('click', (e) => { const a = (e.target as HTMLElement).dataset.a; if (!a) return; if (a === 'play') { if (playing) { pause(); draw(); } else { playing = true; go(step >= n() - 1 ? 0 : step + 1); } } else { pause(); if (a === 'reset') { Object.assign(s, defaults(z)); el.querySelector('form')?.reset(); outs(); go(z.start ?? 0, false); } else go(step + (a === 'next' ? 1 : -1), a === 'next'); } });
  bar?.querySelector('input')!.addEventListener('input', (e) => { pause(); go(+(e.target as HTMLInputElement).value, false); });
  const outs = () => z.controls?.forEach((c) => { if (c.type === 'range') el.querySelector(`#${id}-${c.k}`)!.closest('label')!.querySelector('output')!.textContent = String(c.f ? c.f(s[c.k]) : s[c.k]); });
  const form = el.querySelector('form');
  form?.addEventListener('submit', (e) => e.preventDefault());
  form?.addEventListener('input', (e) => { const i = e.target as HTMLInputElement, c = z.controls!.find((c) => c.k === i.name)!; s[c.k] = c.type === 'range' ? +i.value : c.type === 'check' ? i.checked : i.value; outs(); pause(); t = 1; draw(); });
  if (z.drag) { let on = false; const mv = (e: PointerEvent, first: boolean) => { const v = stage.querySelector('svg'); if (!v) return; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(v.getScreenCTM()!.inverse()); z.drag!(s, p.x, p.y, first); draw(); }; stage.classList.add('drag'); stage.addEventListener('pointerdown', (e) => { on = true; stage.setPointerCapture(e.pointerId); mv(e, true); }); stage.addEventListener('pointermove', (e) => on && mv(e, false)); for (const x of ['pointerup', 'pointercancel']) stage.addEventListener(x, () => (on = false)); }
  draw();
  new ResizeObserver(() => { if (s.nw !== (stage.clientWidth > 0 && stage.clientWidth < 460)) draw(); }).observe(stage);
}
const io = new IntersectionObserver((es) => es.forEach((e) => { if (!e.isIntersecting) return; io.unobserve(e.target); const el = e.target as HTMLElement, name = el.dataset.viz!; load(name).then((p: Record<string, Viz>) => { if (!p[name]) throw new Error('No animation ' + name); mount(el, p[name]); }).catch((err) => { console.error(err); el.innerHTML = '<p class="viz-wait">This animation failed to load. Reload the page to try again.</p>'; }); }), { rootMargin: '600px' });
document.querySelectorAll('.viz').forEach((e) => io.observe(e));
