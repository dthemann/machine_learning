/* Plain-language layer of the course.
   - formulas are typeset with KaTeX (vendor/katex); inline maths is written as \( ... \) in the unit texts
   - formula cards (.fx): the formula, how to read it aloud, every symbol explained, a worked example
   - glossary: dotted words open a plain definition; glossary.js holds the entries
   - two reference pages: #notation (how to read the formulas) and #glossary */
(function () {
'use strict';
const C = window.C, $ = C.$;

/* KaTeX typesets the formulas. The copy in vendor/katex is used when it is there, so the course works without a network.
   A hosted copy of the course that leaves the folder out gets the same version from a CDN instead. */
const KATEX_LOCAL = 'vendor/katex/', KATEX_CDN = 'https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/';
const within = (promise, ms) => Promise.race([promise, new Promise(done => setTimeout(done, ms))]);      // a request that hangs must not keep the unit from showing
async function loadKatex() {
  await within(Promise.allSettled([C.loadScript(KATEX_LOCAL + 'katex.min.js'), C.loadCSS(KATEX_LOCAL + 'katex.css')]), 12000);
  if (!window.katex) await within(Promise.allSettled([C.loadScript(KATEX_CDN + 'katex.min.js'), C.loadCSS(KATEX_CDN + 'katex.min.css')]), 10000);
  if (!window.katex) console.warn('KaTeX could not be loaded: formulas are shown in their raw form.');
}
let ready;
C.explainReady = () => ready || (ready = Promise.all([loadKatex(), C.loadScript('glossary.js')]).then(buildGlossary));

/* ---------- typesetting ---------- */
// \T{key}{...} marks a part of a formula; the card links it to the row of the symbol table with the same key
const KATEX = { throwOnError: false, trust: true, strict: 'ignore' };
const tex = (el, src, display) => {
  el.dataset.tex = src;
  if (!window.katex) { el.textContent = src.replace(/\\T\{\w+\}/g, '').replace(/\\(?:nobreak|allowbreak|displaystyle)\b ?/g, ''); el.classList.add('rawtex'); return; }      // no typesetter: show the source
  window.katex.render(src, el, { ...KATEX, displayMode: !!display, macros: { '\\T': '\\htmlData{t=#1}{#2}' } });
};
C.tex = tex;

function inlineMaths(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, { acceptNode: n => n.nodeValue.includes('\\(') && !n.parentElement.closest('pre, code, script, style, textarea, .katex, .eq') ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
  const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const parts = node.nodeValue.split(/\\\((.+?)\\\)/s); if (parts.length < 3) continue;
    const frag = document.createDocumentFragment();
    parts.forEach((part, i) => { if (i % 2) { const span = $('span', { class: 'im' }); tex(span, part, false); frag.append(span); } else if (part) frag.append(part); });
    node.replaceWith(frag);
  }
}

/* ---------- formula cards ---------- */
function cards(root, prefix) {
  let no = 0;
  for (const fx of root.querySelectorAll('.fx')) {
    const title = fx.querySelector(':scope > h4'); fx.id = 'fx' + (++no);
    if (title) title.prepend($('span', { class: 'tag', text: `FORMULA ${prefix}${no}` }));
    for (const eq of fx.querySelectorAll('.eq')) tex(eq, eq.textContent.trim(), true);
    const rows = []; let hover = null, sticky = null, colour = 0;
    const paint = () => { for (const r of rows) for (const el of r.els) el.classList.toggle('on', r.key === hover || r.key === sticky); };
    for (const dt of fx.querySelectorAll('dl > dt')) {
      const dd = dt.nextElementSibling, key = dt.dataset.t;
      if (!dt.hasAttribute('data-text')) tex(dt, '\\displaystyle ' + dt.textContent.trim(), false);
      if (!key) continue;
      const parts = [...fx.querySelectorAll(`.eq [data-t="${key}"]`)], c = `var(--m${colour++ % 8 + 1})`, els = [dt, dd, ...parts];
      dt.style.color = c; for (const p of parts) p.style.color = c;
      rows.push({ key, els }); dt.tabIndex = 0; dt.setAttribute('role', 'button');
      for (const el of els) {
        el.addEventListener('pointerenter', () => { hover = key; paint(); });
        el.addEventListener('pointerleave', () => { if (hover === key) hover = null; paint(); });
        el.addEventListener('click', () => { sticky = sticky === key ? null : key; paint(); });
      }
      dt.addEventListener('focus', () => { hover = key; paint(); }); dt.addEventListener('blur', () => { if (hover === key) hover = null; paint(); });
      dt.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sticky = sticky === key ? null : key; paint(); } });
    }
    if (rows.length && !fx.querySelector('.fxh')) fx.querySelector('dl').before($('p', { class: 'fxh' }, 'Every part explained', $('span', { text: 'Point at a row or at a coloured part to see where it sits in the formula.' })));
  }
}

/* A formula line that is wider than its card wraps after an = or + at the outer level (app.css allows that). A line that is only a
   little too long, or that contains one piece too wide to wrap, is scaled down instead, to about half at most; beyond that it scrolls.
   All lines of one card get the same size. */
function eqScale(eq) {
  const html = eq.querySelector('.katex-html'); if (!html || !eq.clientWidth) return 1;
  const cs = getComputedStyle(eq), avail = eq.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - 2, indent = parseFloat(getComputedStyle(html).paddingLeft) || 0;
  const w = [...html.querySelectorAll(':scope > .katex-base')].map(b => b.getBoundingClientRect().width), total = w.reduce((x, y) => x + y, 0);
  const need = total <= avail * 1.18 ? total : Math.max(w[0] || 0, ...w.slice(1).map(x => x + indent));
  return need > avail ? Math.max(0.52, avail / need) : 1;
}
function fitCard(box) {
  const eqs = [...box.querySelectorAll('.eq')]; for (const eq of eqs) eq.style.fontSize = '';
  const k = Math.min(1, ...eqs.map(eqScale));
  if (k < 1) for (const eq of eqs) eq.style.fontSize = (parseFloat(getComputedStyle(eq).fontSize) * k).toFixed(2) + 'px';
}
let fitTimer;
C.fitFormulas = () => { for (const box of document.querySelectorAll('.fx, .demo')) fitCard(box); };
const fitSoon = () => { clearTimeout(fitTimer); fitTimer = setTimeout(C.fitFormulas, 120); };
window.addEventListener('resize', fitSoon);
if (document.fonts && document.fonts.addEventListener) document.fonts.addEventListener('loadingdone', fitSoon);      // widths change when the maths fonts arrive

/* ---------- glossary ---------- */
let G = [], byTerm = new Map(), matcher = null, groupOf = [];
const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
function buildGlossary() {
  G = (C.GLOSS || []).map(([term, def, unit, pattern, basic, only], i) => {
    const pat = pattern || reEsc(term).replace(/[ -]/g, '[ -]') + '(?:s|es)?';
    return { i, term, def, unit, pat, basic: !!basic, only: only || null };      // only: units in which the word is underlined (for words with a second everyday meaning)
  });
  byTerm = new Map(G.map(g => [g.term.toLowerCase(), g]));
  // one capturing group per entry, longest pattern first, so the group that matched names the entry (patterns must not capture)
  groupOf = [...G].sort((a, b) => b.pat.length - a.pat.length);
  matcher = G.length ? new RegExp('(?<![\\p{L}\\p{N}-])(?:' + groupOf.map(g => '(' + g.pat + ')').join('|') + ')(?![\\p{L}\\p{N}])', 'giu') : null;
}
const SKIP = '.lab, .code, .quiz, .fx, .katex, .kw, .gl, .lede, .goals, .read, .fxh, .tag, .gloss, a, code, pre, h1, h2, h3, h4, dt, th, button, summary, textarea, select';
function linkGlossary(root, unit) {
  if (!matcher) return;
  const section = new Map(); let s = 0; for (const child of root.children) { if (child.tagName === 'H3') s++; section.set(child, s); }
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, { acceptNode: n => n.nodeValue.trim().length > 2 && n.parentElement.closest('p, li, td, dd, figcaption') && !n.parentElement.closest(SKIP) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
  const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
  const seenUnit = new Set(), seenSection = new Map();
  for (const node of nodes) {
    let top = node.parentElement; while (top.parentElement && top.parentElement !== root) top = top.parentElement;
    const sec = section.get(top) || 0; if (!seenSection.has(sec)) seenSection.set(sec, new Set());
    const seen = seenSection.get(sec), text = node.nodeValue; let last = 0, frag = null;
    matcher.lastIndex = 0;
    for (let m; (m = matcher.exec(text));) {
      const g = groupOf[m.findIndex((x, k) => k > 0 && x !== undefined) - 1]; if (!g) continue;
      if (seen.has(g.i) || (g.basic && seenUnit.has(g.i)) || (g.only && !g.only.includes(unit))) continue;
      seen.add(g.i); seenUnit.add(g.i);
      frag = frag || document.createDocumentFragment();
      if (m.index > last) frag.append(text.slice(last, m.index));
      frag.append($('span', { class: 'gl', tabindex: 0, role: 'button', 'data-g': g.i, 'aria-description': g.def.replace(/<[^>]+>/g, ''), text: m[0] }));
      last = m.index + m[0].length;
    }
    if (frag) { if (last < text.length) frag.append(text.slice(last)); node.replaceWith(frag); }
  }
}
const pop = $('div', { class: 'gpop', role: 'tooltip', hidden: true }); document.body.append(pop);
if (C.store.get('nogl', false)) document.documentElement.classList.add('nogl');
let popFor = null, hideTimer = 0;
function showPop(el) {
  const g = G[+el.dataset.g]; if (!g || document.documentElement.classList.contains('nogl')) return; clearTimeout(hideTimer); popFor = el;
  pop.replaceChildren($('b', { text: g.term }), $('span', { html: g.def }), g.unit ? $('a', { href: '#unit-' + g.unit, text: `Explained in unit ${+g.unit}` }) : '', $('a', { href: '#glossary', text: 'Glossary' }));
  pop.hidden = false; inlineMaths(pop);
  const r = el.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight, vw = document.documentElement.clientWidth;
  pop.style.left = Math.max(8, Math.min(r.left, vw - w - 8)) + window.scrollX + 'px';
  pop.style.top = (r.bottom + h + 12 > window.innerHeight && r.top - h - 8 > 0 ? r.top - h - 6 : r.bottom + 6) + window.scrollY + 'px';
}
const hidePop = () => { pop.hidden = true; popFor = null; };
const later = () => { clearTimeout(hideTimer); hideTimer = setTimeout(hidePop, 220); };
document.addEventListener('pointerover', e => { const el = e.target.closest && e.target.closest('.gl'); if (el && e.pointerType !== 'touch') showPop(el); else if (e.target.closest && e.target.closest('.gpop')) clearTimeout(hideTimer); });
document.addEventListener('pointerout', e => { if (e.pointerType !== 'touch' && e.target.closest && e.target.closest('.gl, .gpop')) later(); });
document.addEventListener('focusin', e => { const el = e.target.closest && e.target.closest('.gl'); if (el) showPop(el); });
document.addEventListener('focusout', e => { if (e.target.closest && e.target.closest('.gl')) later(); });
document.addEventListener('click', e => { const el = e.target.closest('.gl'); if (el) { if (popFor === el && !pop.hidden && e.detail) hidePop(); else showPop(el); } else if (!e.target.closest('.gpop')) hidePop(); else if (e.target.closest('a')) hidePop(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') hidePop(); else if ((e.key === 'Enter' || e.key === ' ') && e.target.classList && e.target.classList.contains('gl')) { e.preventDefault(); showPop(e.target); } });
window.addEventListener('hashchange', hidePop);

/* ---------- applied to every unit text ---------- */
C.explain = (root, prefix, unit) => {
  for (const kw of root.querySelectorAll('.kw[data-terms]')) {
    const dl = $('dl');
    for (const name of kw.dataset.terms.split('|')) { const g = byTerm.get(name.trim().toLowerCase()); if (g) dl.append($('dt', { text: g.term }), $('dd', { html: g.def })); else { console.error('Glossary entry missing: ' + name); dl.append($('dt', { text: name }), $('dd', { class: 'err', text: 'glossary entry missing' })); } }
    kw.replaceChildren($('p', { class: 'kwh', text: 'Words you will meet in this unit' }), dl);
  }
  for (const st of root.querySelectorAll('.start:not([data-nohelp])')) {
    const off = () => document.documentElement.classList.contains('nogl'), btn = $('button', { type: 'button', class: 'btn sm', text: off() ? 'Show word hints' : 'Hide word hints', onclick() { document.documentElement.classList.toggle('nogl'); C.store.set('nogl', off()); btn.textContent = off() ? 'Show word hints' : 'Hide word hints'; } });
    st.append($('p', { class: 'help' }, 'Stuck on a symbol? Read ', $('a', { href: '#notation', text: 'how to read the formulas' }), '. Stuck on a word? Point at any dotted word, or open the ', $('a', { href: '#glossary', text: 'glossary' }), '. ', btn));
  }
  for (const p of root.querySelectorAll('.plain')) p.prepend($('span', { class: 'pl', text: p.dataset.label || 'In plain words' }));
  cards(root, prefix); inlineMaths(root); linkGlossary(root, unit);
  if (!window.katex && root.querySelector('.rawtex')) root.prepend($('div', { class: 'err', text: 'The formula typesetter could not be loaded, so formulas appear in their raw form. Check the connection and reload the page.' }));
  setTimeout(C.fitFormulas, 0); setTimeout(C.fitFormulas, 400);      // the text is attached to the page right after this call
};

/* ---------- small demos on the reference pages ---------- */
C.demos = {
  sum(el) {      // the sum sign: move the upper limit and watch the terms being added
    const xs = [4, 7, 1, 8, 5]; let n = 3;
    const ctl = $('div', { class: 'dctl' }), row = $('div', { class: 'boxes' }), out = $('div', { class: 'eq' });
    el.append($('p', { class: 'kwh', text: 'Try it: move the upper limit of the sum' }), ctl, row, out);
    const draw = () => {
      row.replaceChildren(...xs.map((x, i) => { const box = $('div', { class: 'bx' + (i < n ? ' in' : '') }); tex(box, `x_{${i + 1}} = ${x}`, false); return box; }));
      const part = xs.slice(0, n), total = part.reduce((a, v) => a + v, 0);
      tex(out, `\\sum_{i=1}^{${n}} x_i = ${part.join(' + ')} = ${total} \\qquad\\quad \\frac{1}{${n}} \\sum_{i=1}^{${n}} x_i = ${+(total / n).toFixed(2)}`, true);
    };
    C.slider(ctl, { label: 'Upper limit n', min: 1, max: xs.length, step: 1, value: n, on: v => { n = v; draw(); fitCard(el); } }); draw();
  }
};

/* ---------- reference pages ---------- */
const pageHead = (eyebrow, title, lede) => $('header', { class: 'uh' }, $('div', { class: 'wrap' }, $('div', { class: 'eyebrow', text: eyebrow }), $('h1', { text: title }), $('p', { class: 'lede', text: lede })));
C.page = async (name, el) => {
  await C.explainReady();
  if (name === 'glossary') {
    const input = $('input', { type: 'search', placeholder: 'Type to filter, for example “overfit”', 'aria-label': 'Filter the glossary' }), list = $('dl', { class: 'gloss' }), count = $('p', { class: 'help' });
    const sorted = [...G].sort((a, b) => a.term.localeCompare(b.term, 'en', { sensitivity: 'base' }));
    const draw = () => {
      const q = input.value.trim().toLowerCase(), hits = sorted.filter(g => !q || g.term.toLowerCase().includes(q) || g.def.toLowerCase().includes(q));
      list.replaceChildren(...hits.flatMap(g => [$('dt', { text: g.term }), $('dd', null, $('span', { html: g.def }), g.unit ? $('a', { href: '#unit-' + g.unit, text: `Unit ${+g.unit}` }) : '')]));
      count.textContent = q ? `${hits.length} of ${sorted.length} entries` : `${sorted.length} entries. Each one is also shown where the word appears in a unit: point at a dotted word.`;
      inlineMaths(list);
    };
    input.addEventListener('input', draw);
    el.replaceChildren(pageHead('Reference', 'Glossary', 'Every technical word of the course in one or two plain sentences, with the unit that explains it in full.'), $('div', { class: 'wrap ub' }, $('div', { class: 'gsearch' }, input), count, list));
    draw(); return;
  }
  let html; try { html = await C.loadText(`pages/${name}.html`); } catch (e) { el.replaceChildren($('div', { class: 'wrap load', text: `This page could not be loaded (${e.message}).` })); return; }
  const body = $('div', { class: 'wrap ub', html }), lede = body.querySelector(':scope > .lede'), h1 = body.querySelector(':scope > h1');
  const head = pageHead('Reference', h1 ? h1.textContent : name, lede ? lede.textContent : ''); if (h1) h1.remove(); if (lede) lede.remove();
  C.explain(body, 'N.');
  const idx = body.querySelector('[data-formulas]');
  if (idx) C.data('formulas').then(F => {
    for (const u of C.UNITS) { const fs = F.filter(f => f.unit === u.id); if (!fs.length) continue;
      idx.append($('div', { class: 'fidx' }, $('b', { text: `Unit ${+u.id} · ${u.t}` }), $('ul', null, fs.map(f => $('li', null, $('a', { href: '#unit-' + u.id, onclick() { C.jump = 'fx' + f.no; }, text: f.title }))))));
    }
  }).catch(() => { idx.append($('p', { class: 'help', text: 'The list of formulas could not be loaded.' })); });
  el.replaceChildren(head, body);
  for (const lab of body.querySelectorAll('[data-demo]')) { const fn = C.demos && C.demos[lab.dataset.demo]; if (fn) try { fn(lab); } catch (e) { console.error(e); } }
};
})();
