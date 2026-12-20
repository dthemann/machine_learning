/* Course framework: helpers for controls, plots and decision maps, the unit loader, quiz and progress. */
(function () {
'use strict';
const C = window.C = { defs: {}, cache: {} };
const $ = C.$ = (tag, a, ...kids) => { const e = document.createElement(tag); if (a) for (const k in a) { const v = a[k]; if (v == null || v === false) continue; if (k === 'class') e.className = v; else if (k === 'html') e.innerHTML = v; else if (k === 'text') e.textContent = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v === true ? '' : v); } for (const k of kids.flat()) if (k != null) e.append(k); return e; };
const S = C.S = (tag, a, parent) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); if (a) for (const k in a) if (a[k] != null) e.setAttribute(k, a[k]); if (parent) parent.append(e); return e; };
C.esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
C.f = (v, d = 2) => v == null || isNaN(v) ? '–' : Number(v).toFixed(d);
C.pct = (v, d = 1) => v == null || isNaN(v) ? '–' : (100 * v).toFixed(d) + '%';
C.big = v => Math.round(v).toLocaleString('en-US');

/* ---------- colours (resolved from the CSS tokens so canvases follow the theme) ---------- */
const probe = $('i', { style: 'display:none' }); document.documentElement.append(probe);
let colCache = {};
C.col = v => { if (!v || v[0] !== '-') return v; if (!(v in colCache)) { probe.style.color = `var(${v})`; colCache[v] = getComputedStyle(probe).color; } return colCache[v]; };
C.rgb = v => { const c = C.col(v); if (c[0] === '#') return [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)); return (c.match(/[\d.]+/g) || [0, 0, 0]).slice(0, 3).map(Number); };
C.dark = () => C.rgb('--pan').reduce((a, b) => a + b, 0) < 380;
C.cv = c => c && c[0] === '-' ? `var(${c})` : c;
C.CLS = ['--c1', '--c2', '--c3', '--c5', '--c6', '--c7', '--c8', '--c4'];
const RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
const mixRamp = (r, t) => { t = Math.max(0, Math.min(1, t)); const p = t * (r.length - 1), i = Math.min(Math.floor(p), r.length - 2), f = p - i, a = C.rgb(r[i]), b = C.rgb(r[i + 1]); return a.map((v, k) => Math.round(v + (b[k] - v) * f)); };
C.seqRGB = t => mixRamp(C.dark() ? [...RAMP].reverse() : RAMP, t);             // one hue, low -> high
C.seq = t => `rgb(${C.seqRGB(t).join(',')})`;
C.divRGB = t => mixRamp(C.dark() ? ['#eb6263', '#383838', '#338ced'] : ['#dc3c3d', '#efefef', '#257de0'], (t + 1) / 2); // -1 red .. 0 grey .. +1 blue
C.div = t => `rgb(${C.divRGB(t).join(',')})`;

/* ---------- data ---------- */
const getJSON = u => fetch(u).then(r => { if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.json(); });
C.data = name => C.cache[name] || (C.cache[name] = getJSON(`data/${name}.json`));
const store = C.store = { get(k, d) { try { const v = localStorage.getItem('mlc1.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem('mlc1.' + k, JSON.stringify(v)); } catch (e) { /* storage unavailable: progress simply is not remembered */ } } };

/* ---------- controls ---------- */
let uid = 0;
C.slider = (parent, o) => {
  const id = 'c' + (++uid), out = $('output', { for: id }), inp = $('input', { type: 'range', id, min: o.min, max: o.max, step: o.step || 1, value: o.log ? Math.log10(o.value) : o.value });
  const val = () => o.log ? Math.pow(10, +inp.value) : +inp.value, fmt = o.fmt || (v => String(+v.toPrecision(3))), show = () => { out.textContent = fmt(val()); };
  inp.addEventListener('input', () => { show(); o.on && o.on(val()); });
  parent.append($('div', { class: 'ctlg' }, $('div', { class: 'row' }, $('label', { for: id, text: o.label }), out), inp, o.hint ? $('span', { class: 'hint', text: o.hint }) : null)); show();
  return { get value() { return val(); }, set(v) { inp.value = o.log ? Math.log10(v) : v; show(); }, inp };
};
C.seg = (parent, o) => {
  let cur = o.value; const box = $('div', { class: 'seg', role: 'group', 'aria-label': o.label || 'Options' });
  const sync = () => btns.forEach((b, i) => b.setAttribute('aria-pressed', String(o.options[i][0] === cur)));
  const btns = o.options.map(([v, l]) => $('button', { type: 'button', text: l, onclick() { cur = v; sync(); o.on && o.on(cur); } }));
  box.append(...btns); sync(); parent.append($('div', { class: 'ctlg' }, o.label ? $('div', { class: 'row' }, $('span', { text: o.label })) : null, box, o.hint ? $('span', { class: 'hint', text: o.hint }) : null));
  return { get value() { return cur; }, set(v) { cur = v; sync(); } };
};
C.check = (parent, o) => { const id = 'c' + (++uid), inp = $('input', { type: 'checkbox', id }); inp.checked = !!o.value; inp.addEventListener('change', () => o.on && o.on(inp.checked)); parent.append($('label', { class: 'chk', for: id }, inp, $('span', { text: o.label }))); return { get value() { return inp.checked; }, set(v) { inp.checked = v; } }; };
C.button = (parent, o) => { const b = $('button', { type: 'button', class: 'btn' + (o.pri ? ' pri' : ''), text: o.label, onclick: o.on }); parent.append(b); return b; };
C.stats = (parent, items) => { const box = $('div', { class: 'stats' }), m = {}; for (const [key, label] of items) { const b = $('b', { text: '–' }), sm = $('small'), t = $('div', { class: 'stat' }, $('span', { text: label }), b, sm); m[key] = { t, b, sm }; box.append(t); } parent.append(box); return { set(key, v, sub, tone) { const e = m[key]; e.b.textContent = v; e.sm.textContent = sub || ''; e.t.className = 'stat' + (tone ? ' ' + tone : ''); } }; };
C.msg = parent => { const p = $('p', { class: 'msg' }); parent.append(p); return h => { p.innerHTML = h; }; };
C.legend = (parent, items) => { const l = $('div', { class: 'leg' }); for (const it of items) { const i = $('i', { class: it.shape || '' }); if (['ln', 'da', 'ho'].includes(it.shape)) i.style.borderColor = C.cv(it.c); else i.style.background = C.cv(it.c); l.append($('span', null, i, document.createTextNode(it.label))); } const cap = parent.querySelector(':scope > figcaption'); cap ? parent.insertBefore(l, parent.firstChild) : parent.append(l); return l; };

/* ---------- plots (SVG, data coordinates) ---------- */
const nice = (a, b, n = 6) => { const span = b - a || 1, s0 = Math.pow(10, Math.floor(Math.log10(span / n))), e = span / n / s0, step = s0 * (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1), t = []; for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) t.push(+v.toPrecision(12)); return t; };
const logTicks = (a, b) => { const t = []; for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) for (const m of (Math.log10(b / a) < 2.2 ? [1, 2, 5] : [1])) { const v = m * Math.pow(10, e); if (v >= a * 0.999 && v <= b * 1.001) t.push(+v.toPrecision(6)); } return t; };
const tickFmt = v => { const a = Math.abs(v); if (a >= 1e6) return +(v / 1e6).toPrecision(4) + 'M'; if (a >= 1e4) return +(v / 1e3).toPrecision(4) + 'K'; if (a && a < 1e-3) return v.toExponential(0).replace('e-', 'e−'); return String(+v.toPrecision(6)).replace('-', '−'); };
C.plot = (parent, o = {}) => {
  const W = o.w || 660, H = o.h || 400, m = Object.assign({ l: 56, r: 16, t: 12, b: 46 }, o.m), pw = W - m.l - m.r, ph = H - m.t - m.b;
  const root = $('div', { class: 'plot' }), pin = $('div', { class: 'pin' }), tip = $('div', { class: 'tip', hidden: true });
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label || 'Chart', tabindex: 0 });
  if (o.minw) pin.style.minWidth = o.minw + 'px'; pin.style.maxWidth = Math.round(W * 1.18) + 'px';
  pin.append(svg, tip); root.append(pin);
  const cap = parent.querySelector(':scope > figcaption'); cap ? parent.insertBefore(root, cap) : parent.append(root);
  const gGrid = S('g', { class: 'gr' }, svg), gMarks = S('g', null, svg), gAx = S('g', { class: 'ax' }, svg), gOver = S('g', null, svg);
  const cpid = 'cp' + (++uid); S('rect', { x: m.l, y: m.t - 1, width: pw, height: ph + 2 }, S('clipPath', { id: cpid }, S('defs', null, svg)));
  const p = { W, H, m, pw, ph, svg, root, pin, ser: [], pts: [], o };
  const mk = (d, log, r0, r1) => { const tr = v => log ? Math.log10(Math.max(v, 1e-300)) : v, a = tr(d[0]), b = tr(d[1]), f = v => r0 + (tr(v) - a) / (b - a) * (r1 - r0); f.inv = px => { const t = a + (px - r0) / (r1 - r0) * (b - a); return log ? Math.pow(10, t) : t; }; return f; };
  const txt = (g, x, y, s, a) => { const t = S('text', Object.assign({ x, y }, a), g); t.textContent = s; return t; };
  p.domain = (xd, yd) => {
    if (xd) o.x = xd; if (yd) o.y = yd;
    const X = p.X = mk(o.cats ? [-0.5, o.cats.length - 0.5] : o.x, o.xlog, m.l, m.l + pw), Y = p.Y = mk(o.y, o.ylog, m.t + ph, m.t);
    gGrid.replaceChildren(); gAx.replaceChildren();
    const yt = Array.isArray(o.yt) ? o.yt : o.ylog ? logTicks(o.y[0], o.y[1]) : nice(o.y[0], o.y[1], o.yt || 5), yf = o.yf || tickFmt;
    if (o.yaxis !== false) for (const v of yt) { const y = Y(v); if (y < m.t - 1 || y > m.t + ph + 1) continue; if (o.grid !== false) S('line', { x1: m.l, x2: m.l + pw, y1: y, y2: y }, gGrid); txt(gAx, m.l - 8, y + 4, yf(v), { 'text-anchor': 'end' }); }
    if (o.cats) o.cats.forEach((c, i) => txt(gAx, X(i), m.t + ph + 18, c, { 'text-anchor': 'middle' }));
    else if (o.xaxis !== false) { const xt = Array.isArray(o.xt) ? o.xt : o.xlog ? logTicks(o.x[0], o.x[1]) : nice(o.x[0], o.x[1], o.xt || 7), xf = o.xf || tickFmt; for (const v of xt) { const x = X(v); if (x < m.l - 1 || x > m.l + pw + 1) continue; if (o.xgrid) S('line', { x1: x, x2: x, y1: m.t, y2: m.t + ph }, gGrid); S('line', { x1: x, x2: x, y1: m.t + ph, y2: m.t + ph + 4 }, gAx); txt(gAx, x, m.t + ph + 18, xf(v), { 'text-anchor': 'middle' }); } }
    if (o.xaxis !== false) S('line', { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph }, gAx);
    if (o.xl) txt(gAx, m.l + pw / 2, H - 6, o.xl, { 'text-anchor': 'middle', class: 'ttl' });
    if (o.yl) txt(gAx, 13, m.t + ph / 2, o.yl, { 'text-anchor': 'middle', class: 'ttl', transform: `rotate(-90 13 ${m.t + ph / 2})` });
    return p;
  };
  const sty = (e, st) => { for (const k in st) if (st[k] != null) e.style[k] = st[k]; return e; };
  let dirty = false; const touch = () => { if (!dirty) { dirty = true; queueMicrotask(() => { dirty = false; dt.hidden = o.table === false || !(p.ser.length || p.pts.length); if (dt.open) fillTable(); }); } };
  p.clear = () => { gMarks.replaceChildren(); gOver.replaceChildren(); p.ser = []; p.pts = []; tip.hidden = true; kb = -1; touch(); return p; };
  p.line = (xs, ys, s = {}) => { let d = '', pen = false; for (let i = 0; i < xs.length; i++) { const y = ys[i]; if (y == null || isNaN(y)) { pen = false; continue; } d += (pen ? 'L' : 'M') + p.X(xs[i]).toFixed(1) + ' ' + p.Y(y).toFixed(1); pen = true; } const e = S('path', { d, fill: 'none', 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'clip-path': `url(#${cpid})` }, gMarks); sty(e, { stroke: C.cv(s.c || '--c1'), strokeWidth: (s.w || 2) + 'px', strokeDasharray: s.dash ? (s.dash === true ? '5 4' : s.dash) : null, opacity: s.op }); if (s.label) { p.ser.push({ label: s.label, c: s.c || '--c1', xs, ys, f: s.f }); touch(); } return e; };
  p.dots = (xs, ys, s = {}) => { const r = s.r || 4, fn = v => typeof v === 'function'; for (let i = 0; i < xs.length; i++) { if (ys[i] == null || isNaN(ys[i])) continue; const c = fn(s.c) ? s.c(i) : (s.c || '--c1'), hol = fn(s.hollow) ? s.hollow(i) : s.hollow, e = S('circle', { cx: p.X(xs[i]).toFixed(1), cy: p.Y(ys[i]).toFixed(1), r: fn(s.r) ? s.r(i) : r }, gMarks); sty(e, hol ? { fill: 'var(--pan)', stroke: C.cv(c), strokeWidth: '2px' } : { fill: C.cv(c), stroke: 'var(--pan)', strokeWidth: (s.ring ?? 1.5) + 'px' }); if (s.op != null) e.style.opacity = fn(s.op) ? s.op(i) : s.op; if (s.tip) p.pts.push({ px: p.X(xs[i]), py: p.Y(ys[i]), x: xs[i], y: ys[i], tip: s.tip, i, e }); } if (s.tip) touch(); return p; };
  p.band = (xs, lo, hi, s = {}) => { let d = ''; xs.forEach((x, i) => { d += (i ? 'L' : 'M') + p.X(x).toFixed(1) + ' ' + p.Y(hi[i]).toFixed(1); }); for (let i = xs.length - 1; i >= 0; i--) d += 'L' + p.X(xs[i]).toFixed(1) + ' ' + p.Y(lo[i]).toFixed(1); return sty(S('path', { d: d + 'Z', stroke: 'none', 'clip-path': `url(#${cpid})` }, gMarks), { fill: C.cv(s.c || '--c1'), opacity: s.op ?? 0.13 }); };
  // vertical bars from a baseline, rounded at the data end; xs are data x positions (or category indices)
  p.bars = (xs, ys, s = {}) => { const bw = Math.min(s.w || 24, 24), base = s.base ?? 0; xs.forEach((x, i) => { const cx = p.X(x) + (s.dx || 0), y0 = p.Y(base), y1 = p.Y(ys[i]), top = Math.min(y0, y1), h = Math.abs(y1 - y0), r = Math.min(4, h, bw / 2), up = y1 <= y0, c = typeof s.c === 'function' ? s.c(i) : (s.c || '--c1'); const d = up ? `M${cx - bw / 2} ${y0}V${top + r}q0 ${-r} ${r} ${-r}h${bw - 2 * r}q${r} 0 ${r} ${r}V${y0}Z` : `M${cx - bw / 2} ${y0}V${top + h - r}q0 ${r} ${r} ${r}h${bw - 2 * r}q${r} 0 ${r} ${-r}V${y0}Z`; const e = sty(S('path', { d }, gMarks), { fill: C.cv(c), opacity: s.op }); if (s.tip) p.pts.push({ px: cx, py: (y0 + y1) / 2, x, y: ys[i], tip: s.tip, i, e, bar: true }); }); if (s.label) p.ser.push({ label: s.label, c: s.c || '--c1', xs, ys }); touch(); return p; };
  p.vline = (x, s = {}) => { const e = sty(S('line', { x1: p.X(x), x2: p.X(x), y1: m.t, y2: m.t + ph }, gMarks), { stroke: C.cv(s.c || '--ink'), strokeWidth: (s.w || 1.5) + 'px', strokeDasharray: s.dash ? '5 4' : null, opacity: s.op }); if (s.label) p.text(x, null, s.label, { py: m.t + 11, dx: s.left ? -5 : 5, anchor: s.left ? 'end' : 'start', cls: 'lb' }); return e; };
  p.hline = (y, s = {}) => { const e = sty(S('line', { x1: m.l, x2: m.l + pw, y1: p.Y(y), y2: p.Y(y) }, gMarks), { stroke: C.cv(s.c || '--ink'), strokeWidth: (s.w || 1.5) + 'px', strokeDasharray: s.dash ? '5 4' : null, opacity: s.op }); if (s.label) p.text(null, y, s.label, { px: m.l + pw - 4, dy: -5, anchor: 'end', cls: 'lb' }); return e; };
  p.seg = (x0, y0, x1, y1, s = {}) => sty(S('line', { x1: p.X(x0), y1: p.Y(y0), x2: p.X(x1), y2: p.Y(y1) }, gMarks), { stroke: C.cv(s.c || '--ink'), strokeWidth: (s.w || 1.5) + 'px', strokeDasharray: s.dash ? '5 4' : null, opacity: s.op, strokeLinecap: 'round' });
  p.rect = (x0, y0, x1, y1, s = {}) => sty(S('rect', { x: Math.min(p.X(x0), p.X(x1)), y: Math.min(p.Y(y0), p.Y(y1)), width: Math.abs(p.X(x1) - p.X(x0)), height: Math.abs(p.Y(y1) - p.Y(y0)), rx: s.rx || 0 }, gMarks), { fill: s.fill === 'none' ? 'none' : C.cv(s.c || '--c1'), opacity: s.op ?? 0.15, stroke: s.stroke ? C.cv(s.stroke) : 'none', strokeWidth: s.stroke ? (s.w || 1.5) + 'px' : null });
  p.poly = (pts, s = {}) => sty(S('path', { d: pts.map((q, i) => (i ? 'L' : 'M') + p.X(q[0]).toFixed(1) + ' ' + p.Y(q[1]).toFixed(1)).join('') + (s.close ? 'Z' : '') }, gMarks), { fill: s.fill ? C.cv(s.fill) : 'none', fillOpacity: s.fop ?? 0.15, stroke: C.cv(s.c || '--ink'), strokeWidth: (s.w || 1.5) + 'px', strokeDasharray: s.dash ? '5 4' : null, opacity: s.op, strokeLinejoin: 'round' });
  p.text = (x, y, str, s = {}) => { const t = S('text', { x: (s.px ?? p.X(x)) + (s.dx || 0), y: (s.py ?? p.Y(y)) + (s.dy || 0), 'text-anchor': s.anchor || 'start', class: s.cls || 'lb' }, gMarks); t.textContent = str; if (s.bg !== false) sty(t, { paintOrder: 'stroke', stroke: 'var(--pan)', strokeWidth: '3.5px', strokeLinejoin: 'round' }); return t; };
  // covariance ellipse at k standard deviations
  p.ellipse = (mu, cov, k = 2, s = {}) => { const a = cov[0][0], b = cov[0][1], d = cov[1][1], tr = a + d, det = a * d - b * b, l1 = tr / 2 + Math.sqrt(Math.max(tr * tr / 4 - det, 0)), l2 = tr / 2 - Math.sqrt(Math.max(tr * tr / 4 - det, 0)), th = Math.abs(b) < 1e-12 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b), pts = []; for (let i = 0; i <= 64; i++) { const t = i / 64 * 2 * Math.PI, u = k * Math.sqrt(l1) * Math.cos(t), v = k * Math.sqrt(Math.max(l2, 0)) * Math.sin(t); pts.push([mu[0] + u * Math.cos(th) - v * Math.sin(th), mu[1] + u * Math.sin(th) + v * Math.cos(th)]); } return p.poly(pts, Object.assign({ close: true }, s)); };
  p.marker = (x, y, s = {}) => { const g = S('g', null, gMarks), px = p.X(x), py = p.Y(y); sty(S('circle', { cx: px, cy: py, r: s.r || 7 }, g), { fill: C.cv(s.c || '--hi'), stroke: 'var(--ink)', strokeWidth: '2px' }); return g; };
  /* hover + keyboard: nearest point, or crosshair over every labelled line */
  let kb = -1; const hl = S('circle', { r: 8, fill: 'none', visibility: 'hidden' }, svg); sty(hl, { stroke: 'var(--ink)', strokeWidth: '2px', pointerEvents: 'none' }); const ch = S('line', { y1: m.t, y2: m.t + ph, visibility: 'hidden' }, svg); sty(ch, { stroke: 'var(--mute)', strokeWidth: '1px', pointerEvents: 'none' });
  const showTip = (vx, vy, html) => { const r = svg.getBoundingClientRect(); tip.innerHTML = html; tip.hidden = false; tip.style.left = Math.min(Math.max(vx * r.width / W, 60), Math.max(r.width - 60, 60)) + 'px'; tip.style.top = Math.max(vy * r.height / H, 40) + 'px'; };
  const hide = () => { tip.hidden = true; hl.setAttribute('visibility', 'hidden'); ch.setAttribute('visibility', 'hidden'); };
  const atPoint = q => { if (!q) return hide(); hl.setAttribute('cx', q.px); hl.setAttribute('cy', q.py); hl.setAttribute('visibility', q.bar ? 'hidden' : 'visible'); showTip(q.px, q.py, q.tip(q.i)); };
  const atX = (s0, i) => { const x = s0.xs[i]; ch.setAttribute('x1', p.X(x)); ch.setAttribute('x2', p.X(x)); ch.setAttribute('visibility', 'visible'); const xf = o.xf || tickFmt; let h = `<span>${C.esc(o.xl ? o.xl.split(/[,(]/)[0].trim() : 'x')} <b>${xf(+(+x).toPrecision(4))}</b></span>`; for (const s of p.ser) { let j = i; if (s.xs !== s0.xs) { j = 0; for (let k = 1; k < s.xs.length; k++) if (Math.abs(s.xs[k] - x) < Math.abs(s.xs[j] - x)) j = k; } const v = s.ys[j]; if (v == null || isNaN(v)) continue; h += `<br><i style="border-color:${C.col(s.c)}"></i><b>${(s.f || o.tf || (z => String(+z.toPrecision(4))))(v)}</b> ${C.esc(s.label)}`; } showTip(p.X(x), m.t + 30, h); };
  const loc = ev => { const r = svg.getBoundingClientRect(); return [(ev.clientX - r.left) * W / r.width, (ev.clientY - r.top) * H / r.height]; };
  svg.addEventListener('pointermove', ev => { const [vx, vy] = loc(ev); if (p.onmove && p.onmove(p.X.inv(vx), p.Y.inv(vy), ev) === true) return; if (p.pts.length) { let b = null, bd = 900; for (const q of p.pts) { const d = (q.px - vx) ** 2 + (q.py - vy) ** 2; if (d < bd) { bd = d; b = q; } } atPoint(b); } else if (p.ser.length && o.hover !== false) { const s0 = p.ser[0]; let i = 0; for (let k = 1; k < s0.xs.length; k++) if (Math.abs(p.X(s0.xs[k]) - vx) < Math.abs(p.X(s0.xs[i]) - vx)) i = k; atX(s0, i); } });
  svg.addEventListener('pointerleave', hide); svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', ev => { const d = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0; if (!d) return; const n = p.pts.length || (p.ser[0] && p.ser[0].xs.length) || 0; if (!n) return; ev.preventDefault(); kb = (kb + d + n) % n; p.pts.length ? atPoint(p.pts[kb]) : atX(p.ser[0], kb); });
  // pointer interaction in data coordinates: cb(x, y, 'down'|'move'|'up')
  p.drag = cb => { let on = false; svg.style.cursor = 'crosshair'; svg.style.touchAction = 'none'; svg.addEventListener('pointerdown', ev => { on = true; svg.setPointerCapture(ev.pointerId); const [vx, vy] = loc(ev); cb(p.X.inv(vx), p.Y.inv(vy), 'down'); }); svg.addEventListener('pointermove', ev => { if (!on) return; const [vx, vy] = loc(ev); cb(p.X.inv(vx), p.Y.inv(vy), 'move'); }); const up = ev => { if (on) { on = false; const [vx, vy] = loc(ev); cb(p.X.inv(vx), p.Y.inv(vy), 'up'); } }; svg.addEventListener('pointerup', up); svg.addEventListener('pointercancel', up); return p; };
  /* table twin of the chart */
  const dt = $('details', { class: 'dt', hidden: true }, $('summary', { text: 'Data table' }), $('div')); root.append(dt);
  const fillTable = () => { const box = dt.lastChild, tb = $('table'), num = v => v == null || isNaN(v) ? '' : String(+(+v).toPrecision(5)); if (p.ser.length) { const s0 = p.ser[0], same = p.ser.every(s => s.xs.length === s0.xs.length); tb.append($('tr', null, $('th', { text: o.xl || 'x' }), ...(same ? p.ser : [s0]).map(s => $('th', { text: s.label })))); const step = Math.ceil(s0.xs.length / 300); for (let i = 0; i < s0.xs.length; i += step) tb.append($('tr', null, $('td', { text: o.cats ? o.cats[s0.xs[i]] : num(s0.xs[i]) }), ...(same ? p.ser : [s0]).map(s => $('td', { text: num(s.ys[i]) })))); } else { tb.append($('tr', null, $('th', { text: o.xl || 'x' }), $('th', { text: o.yl || 'y' }), $('th', { text: 'point' }))); const step = Math.ceil(p.pts.length / 300); for (let i = 0; i < p.pts.length; i += step) { const q = p.pts[i]; tb.append($('tr', null, $('td', { text: num(q.x) }), $('td', { text: num(q.y) }), $('td', { html: q.tip(q.i).replace(/<br>/g, ' · ') }))); } } box.replaceChildren(tb); };
  dt.addEventListener('toggle', () => { if (dt.open) fillTable(); });
  return p.domain();
};

/* decision map: a canvas under the plot area, coloured by class probabilities */
C.field = (p, o = {}) => {
  const res = o.res || 5, gw = Math.round(p.pw / res), gh = Math.round(p.ph / res), cv = $('canvas', { width: gw, height: gh });
  cv.style.cssText = `left:${p.m.l / p.W * 100}%;top:${p.m.t / p.H * 100}%;width:${p.pw / p.W * 100}%;height:${p.ph / p.H * 100}%`;
  p.pin.insertBefore(cv, p.svg); const ctx = cv.getContext('2d');
  return {
    canvas: cv, gw, gh,
    // fn(x, y) -> array of class probabilities, or (with opt.rgba) any value mapped by opt.rgba(v) -> [r,g,b,a 0..1]
    draw(fn, opt = {}) {
      const cols = (opt.colors || C.CLS).map(C.rgb), img = ctx.createImageData(gw, gh), d = img.data, a0 = opt.a0 ?? 0.07, a1 = opt.a1 ?? 0.42; let q = 0;
      for (let gy = 0; gy < gh; gy++) { const y = p.Y.inv(p.m.t + (gy + 0.5) * p.ph / gh); for (let gx = 0; gx < gw; gx++, q += 4) { const v = fn(p.X.inv(p.m.l + (gx + 0.5) * p.pw / gw), y); let r = 0, g = 0, b = 0, a; if (opt.rgba) { [r, g, b, a] = opt.rgba(v); } else { const K = v.length; let mx = 0; for (let k = 0; k < K; k++) { r += v[k] * cols[k][0]; g += v[k] * cols[k][1]; b += v[k] * cols[k][2]; if (v[k] > mx) mx = v[k]; } a = a0 + (a1 - a0) * (mx - 1 / K) / (1 - 1 / K); } d[q] = r; d[q + 1] = g; d[q + 2] = b; d[q + 3] = a * 255; } }
      ctx.putImageData(img, 0, 0);
    }
  };
};

/* heatmap of a small grid; rows = ys (first row at the top), cols = xs */
C.heat = (parent, o) => {
  const nx = o.xs.length, ny = o.ys.length, W = o.w || 520, m = { l: o.left || 62, r: 10, t: 8, b: 44 }, cw = (W - m.l - m.r) / nx, chh = o.ch || Math.min(cw, 34), H = m.t + m.b + chh * ny;
  const root = $('div', { class: 'plot' }), pin = $('div', { class: 'pin' }), tip = $('div', { class: 'tip', hidden: true }), svg = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label || 'Heatmap' });
  pin.style.minWidth = '360px'; pin.append(svg, tip); root.append(pin); const cap = parent.querySelector(':scope > figcaption'); cap ? parent.insertBefore(root, cap) : parent.append(root);
  const g = S('g', null, svg), ax = S('g', { class: 'ax' }, svg), fmt = o.fmt || (v => C.f(v, 3));
  const tx = (x, y, s, a) => { const t = S('text', Object.assign({ x, y }, a), ax); t.textContent = s; };
  o.xs.forEach((v, i) => { if (!o.xskip || i % o.xskip === 0) tx(m.l + cw * (i + 0.5), H - m.b + 16, v, { 'text-anchor': 'middle' }); }); o.ys.forEach((v, i) => { if (!o.yskip || i % o.yskip === 0) tx(m.l - 8, m.t + chh * (i + 0.5) + 4, v, { 'text-anchor': 'end' }); });
  if (o.xl) tx(m.l + (W - m.l - m.r) / 2, H - 6, o.xl, { 'text-anchor': 'middle', class: 'ttl' }); if (o.yl) tx(13, m.t + chh * ny / 2, o.yl, { 'text-anchor': 'middle', class: 'ttl', transform: `rotate(-90 13 ${m.t + chh * ny / 2})` });
  const h = { root, svg, cellXY: (ix, iy) => [m.l + cw * (ix + 0.5), m.t + chh * (iy + 0.5)], overlay: S('g', null, svg) };
  h.draw = (z, sel) => {
    g.replaceChildren(); h.overlay.replaceChildren(); const flat = z.flat().filter(v => v != null && !isNaN(v)), lo = o.lo ?? Math.min(...flat), hi = o.hi ?? Math.max(...flat);
    for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) { const v = z[iy][ix]; if (v == null || isNaN(v)) { if (o.blank) S('rect', { x: m.l + cw * ix + 1, y: m.t + chh * iy + 1, width: cw - 2, height: chh - 2, rx: 2 }, g).style.fill = o.blank; continue; } const t = (v - lo) / (hi - lo || 1), r = S('rect', { x: m.l + cw * ix + 1, y: m.t + chh * iy + 1, width: cw - 2, height: chh - 2, rx: 2 }, g); r.style.fill = o.color ? o.color(v) : C.seq(t); if (o.on) r.style.cursor = 'pointer';
      r.addEventListener('pointermove', () => { const b = svg.getBoundingClientRect(); tip.innerHTML = (o.tip ? o.tip(ix, iy, v) : `<b>${fmt(v)}</b>`); tip.hidden = false; tip.style.left = Math.min(Math.max((m.l + cw * (ix + 0.5)) * b.width / W, 70), b.width - 70) + 'px'; tip.style.top = Math.max((m.t + chh * iy) * b.height / H, 36) + 'px'; });
      r.addEventListener('pointerleave', () => { tip.hidden = true; }); if (o.on) r.addEventListener('click', () => o.on(ix, iy));
      if (sel && sel[0] === ix && sel[1] === iy) { const s = S('rect', { x: m.l + cw * ix + 1, y: m.t + chh * iy + 1, width: cw - 2, height: chh - 2, rx: 2, fill: 'none' }, g); s.style.stroke = 'var(--ink)'; s.style.strokeWidth = '2.5px'; s.style.pointerEvents = 'none'; }
      if (o.labels) { const lb = S('text', { x: m.l + cw * (ix + 0.5), y: m.t + chh * (iy + 0.5) + 4, 'text-anchor': 'middle' }, g); lb.textContent = fmt(v); lb.style.fill = (C.dark() ? t < 0.5 : t > 0.5) ? '#fff' : '#0b0b0b'; lb.style.pointerEvents = 'none'; lb.style.fontSize = '11px'; } }
    return h;
  };
  if (o.z) h.draw(o.z, o.sel);
  return h;
};

/* horizontal bars with labels on the left; items: [{label, v, lo, hi, c, tick, text}]. A value beyond o.domain is drawn to the edge and labelled
   with its true value; tick draws a short grey mark (a reference value) on the row; o.marks = [{v, label}] draws dashed vertical guide lines. */
C.hbars = (parent, o) => {
  const n = o.items.length, W = o.w || 560, rowH = o.rowH || 26, m = { l: o.left || 150, r: 54, t: 6, b: o.xl ? 40 : 22 }, H = m.t + m.b + rowH * n, vs = o.items.flatMap(it => [it.v, it.lo, it.hi]).filter(v => v != null), lo0 = Math.min(0, ...vs), hi0 = Math.max(0, ...vs) || 1, lo = o.domain ? o.domain[0] : lo0 < 0 ? lo0 - (hi0 - lo0) * 0.11 : 0, hi = o.domain ? o.domain[1] : hi0 * 1.02;
  const root = $('div', { class: 'plot' }), pin = $('div', { class: 'pin' }), svg = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label || 'Bar chart' }); pin.style.minWidth = '340px'; pin.append(svg); root.append(pin);
  const cap = parent.querySelector(':scope > figcaption'); cap ? parent.insertBefore(root, cap) : parent.append(root);
  const X = v => m.l + (v - lo) / (hi - lo) * (W - m.l - m.r), gr = S('g', { class: 'gr' }, svg), ax = S('g', { class: 'ax' }, svg), fmt = o.fmt || (v => String(+v.toPrecision(3)));
  for (const v of nice(lo, hi, 5)) { S('line', { x1: X(v), x2: X(v), y1: m.t, y2: m.t + rowH * n }, gr); const t = S('text', { x: X(v), y: m.t + rowH * n + 15, 'text-anchor': 'middle' }, ax); t.textContent = (o.tf || tickFmt)(v); }
  if (o.xl) { const t = S('text', { x: (m.l + W - m.r) / 2, y: H - 5, 'text-anchor': 'middle', class: 'ttl' }, ax); t.textContent = o.xl; }
  for (const mk of o.marks || []) { const e = S('line', { x1: X(mk.v), x2: X(mk.v), y1: m.t - 2, y2: m.t + rowH * n }, svg); e.style.stroke = C.cv(mk.c || '--mute'); e.style.strokeWidth = '1px'; e.style.strokeDasharray = '4 3'; if (mk.label) { const t = S('text', { x: X(mk.v) + 3, y: m.t + rowH * n + 15, 'text-anchor': 'start', class: 'lb' }, svg); t.textContent = mk.label; t.style.fontSize = '11px'; } }
  o.items.forEach((it, i) => { const y = m.t + rowH * i + rowH / 2, bw = Math.min(rowH - 8, 18), x0 = X(0), x1 = X(Math.min(Math.max(it.v, lo), hi)), r = Math.min(4, Math.abs(x1 - x0)), right = it.v >= 0; const lab = S('text', { x: m.l - 10, y: y + 4, 'text-anchor': 'end', class: 'lb' }, svg); lab.textContent = it.label;
    const d = right ? `M${x0} ${y - bw / 2}H${x1 - r}q${r} 0 ${r} ${r}v${bw - 2 * r}q0 ${r} ${-r} ${r}H${x0}Z` : `M${x0} ${y - bw / 2}H${x1 + r}q${-r} 0 ${-r} ${r}v${bw - 2 * r}q0 ${r} ${r} ${r}H${x0}Z`; S('path', { d }, svg).style.fill = C.cv(it.c || o.c || '--c1');
    if (it.lo != null) { const e = S('line', { x1: X(it.lo), x2: X(it.hi), y1: y, y2: y }, svg); e.style.stroke = 'var(--ink)'; e.style.strokeWidth = '1.5px'; }
    if (it.tick != null) { const tk = S('line', { x1: X(it.tick), x2: X(it.tick), y1: y - bw / 2 - 3, y2: y + bw / 2 + 3 }, svg); tk.style.stroke = C.cv(it.tc || '--ink'); tk.style.strokeWidth = '2.5px'; tk.style.strokeLinecap = 'round'; }
    const val = S('text', { x: Math.min((right ? Math.max(it.hi != null ? X(Math.max(it.hi, it.v)) : x1, it.tick != null ? X(it.tick) : 0) + 6 : (it.lo != null ? X(Math.min(it.lo, it.v)) : x1) - 6), W - 4), y: y + 4, 'text-anchor': right && x1 + 40 < W ? 'start' : right ? 'end' : 'end', class: 'lb' }, svg); val.textContent = it.text != null ? it.text : fmt(it.v); val.style.paintOrder = 'stroke'; val.style.stroke = 'var(--pan)'; val.style.strokeWidth = '3.5px'; val.style.strokeLinejoin = 'round'; });
  const z = S('line', { x1: X(0), x2: X(0), y1: m.t, y2: m.t + rowH * n }, svg); z.style.stroke = 'var(--axis)';
  return root;
};

/* 8x8 digit image (values 0..16) drawn in the ink colour */
C.digit = (px, size = 44, max = 16) => { const cv = $('canvas', { width: 8, height: 8, style: `width:${size}px;height:${size}px;image-rendering:pixelated;border-radius:3px;background:var(--soft)` }), ctx = cv.getContext('2d'), img = ctx.createImageData(8, 8), [r, g, b] = C.rgb('--ink'); for (let i = 0; i < 64; i++) { img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b; img.data[4 * i + 3] = Math.max(0, Math.min(1, px[i] / max)) * 255; } ctx.putImageData(img, 0, 0); return cv; };

/* 8x8 digit images: decode one image stored as 64 base-17 characters; draw values on a canvas ('ink' = intensities 0..scale, 'div' = signed: orange positive, blue negative) */
C.dec17 = s => Array.from(s, ch => parseInt(ch, 17));
C.img8 = (vals, size, mode = 'ink', scale = 16) => { const cv = $('canvas', { width: 8, height: 8, style: `width:${size}px;height:${size}px;image-rendering:pixelated;border-radius:4px;background:var(--soft)` }), ctx = cv.getContext('2d'), im = ctx.createImageData(8, 8), ink = C.rgb('--ink'), neg = C.rgb('--c1'), pos = C.rgb('--c2'); for (let i = 0; i < 64; i++) { const v = vals[i], c = mode === 'ink' ? ink : v < 0 ? neg : pos; im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = Math.max(0, Math.min(1, (mode === 'ink' ? v : Math.abs(v)) / scale)) * 255; } ctx.putImageData(im, 0, 0); return cv; };
/* confusion matrix widget for binary problems */
C.cm = (parent, names = ['negative', 'positive']) => { const box = $('div', { class: 'cm' }), cell = (d) => { const b = $('b'), s = $('span'); const c = $('div', { class: 'c' + (d ? ' d' : '') }, b, s); return { c, b, s }; }, tn = cell(1), fp = cell(0), fn = cell(0), tp = cell(1); box.append($('div', { class: 'h' }), $('div', { class: 'h', text: 'predicted ' + names[0] }), $('div', { class: 'h', text: 'predicted ' + names[1] }), $('div', { class: 'h', text: 'actual ' + names[0] }), tn.c, fp.c, $('div', { class: 'h', text: 'actual ' + names[1] }), fn.c, tp.c); parent.append(box); return m => { tn.b.textContent = m.tn; tn.s.textContent = 'true negatives'; fp.b.textContent = m.fp; fp.s.textContent = 'false positives'; fn.b.textContent = m.fn; fn.s.textContent = 'false negatives'; tp.b.textContent = m.tp; tp.s.textContent = 'true positives'; }; };

/* ---------- course structure ---------- */
C.PARTS = ['Foundations', 'Model families', 'Tuning and trust', 'Structure and time', 'Networks', 'In practice'];
C.UNITS = [
  ['01', 0, 40, 'The learning problem and the workflow', 'What a model is, why we hold data back, and what a baseline is for', 'Palmer penguins'],
  ['02', 0, 55, 'Preparing data without leaking', 'Scaling, encoding, missing values, new features, and the pipeline that keeps test data out of training', 'California housing · bank marketing'],
  ['03', 0, 55, 'Linear regression and regression metrics', 'Least squares, residuals, and what MAE, RMSE and R² each reward', 'Diabetes progression'],
  ['04', 0, 50, 'Regularisation and bias–variance', 'Ridge, lasso, and the one trade-off behind every tuning decision', 'Bike sharing · diabetes'],
  ['05', 0, 60, 'Logistic regression and classification metrics', 'Probabilities, thresholds, the confusion matrix, ROC and precision–recall', 'Breast-cancer diagnostics'],
  ['06', 0, 45, 'Validation: how sure is the score?', 'Cross-validation, learning curves, and the uncertainty of an estimate', 'ESOL solubility · bank marketing'],
  ['07', 1, 45, 'k-nearest neighbours', 'Prediction by similarity, and why distance fails in high dimensions', 'Palmer penguins'],
  ['08', 1, 45, 'Naive Bayes and discriminant analysis', 'Classifiers that model how each class generates its data', 'Palmer penguins · SMS spam'],
  ['09', 1, 50, 'Support vector machines', 'Margins, support vectors and kernels', 'Breast-cancer diagnostics'],
  ['10', 1, 50, 'Decision trees', 'Recursive splits, impurity and pruning', 'Palmer penguins · telco churn'],
  ['11', 1, 50, 'Random forests', 'Many decorrelated trees, out-of-bag error and honest importances', 'Palmer penguins · ESOL solubility'],
  ['12', 1, 60, 'Gradient boosting', 'Trees that correct each other, one small step at a time, and stacking different models', 'Bike sharing · California housing'],
  ['13', 2, 55, 'Hyperparameter tuning strategies', 'Grid, random, Bayesian and early-stopping searches, and testing whether the winner is really better', 'California housing'],
  ['14', 2, 60, 'Imbalance, thresholds and calibration', 'Rare positives, error costs, probabilities you can trust, and prediction sets with a guarantee', 'Bank marketing'],
  ['15', 2, 50, 'Interpreting models', 'Permutation importance, partial dependence and SHAP', 'California housing · telco churn'],
  ['16', 3, 65, 'Clustering and anomaly detection', 'k-means, hierarchies, DBSCAN, mixtures, judging clusters without labels, and finding the points that fit no group', 'Palmer penguins · California housing · breast cancer'],
  ['17', 3, 50, 'Dimensionality reduction', 'PCA, t-SNE and UMAP: what each preserves and what it distorts', 'Handwritten digits · breast cancer'],
  ['18', 3, 55, 'Time-series forecasting', 'Splits that respect time, baselines, lag features and backtesting', 'Bike sharing · airline passengers'],
  ['19', 4, 60, 'Neural networks: training and tuning', 'Backpropagation, optimisers, learning rates and regularisation', 'Handwritten digits · bike sharing'],
  ['20', 4, 60, 'Fine-tuning and judging generated output', 'Transfer learning, freezing, LoRA, and metrics when there is no single right answer', 'SMS spam · rated sentence pairs'],
  ['21', 5, 60, 'Models in production', 'Drift, monitoring, delayed outcomes and retraining', 'Bank marketing, in date order'],
  ['22', 5, 50, 'Fairness', 'Errors per group, criteria that conflict, and what each fix costs', 'Loan applications (simulated)'],
  ['23', 5, 45, 'Capstone: a churn campaign from question to monitoring plan', 'One case through every step of the course', 'Telco churn']
].map(([id, part, min, t, s, data]) => ({ id, part, min, t, s, data }));
C.READY = 23;   // units written so far; raised as the course is completed
C.unit = (id, def) => { C.defs[id] = def; };
C.done = () => store.get('done', []);
C.setDone = (id, v) => { const d = new Set(C.done()); v ? d.add(id) : d.delete(id); store.set('done', [...d]); bar(); };

/* ---------- code blocks ---------- */
const KW = 'import|from|as|def|return|for|in|if|else|elif|with|lambda|True|False|None|and|or|not|class|while|is|try|except';
const hl = src => C.esc(src).replace(new RegExp(`(#.*$)|("[^"\\n]*"|'[^'\\n]*')|\\b(${KW})\\b|\\b(\\d+\\.?\\d*(?:e-?\\d+)?)\\b`, 'gm'), (m, c, s, k, n) => c ? `<span class="c">${c}</span>` : s ? `<span class="s">${s}</span>` : k ? `<span class="k">${k}</span>` : `<span class="n">${n}</span>`);
const codeBlock = (cell, n) => {
  const pre = $('pre', { html: hl(cell.src) }), copy = $('button', { type: 'button', class: 'btn', text: 'Copy', onclick() { navigator.clipboard.writeText(cell.src).then(() => { copy.textContent = 'Copied'; setTimeout(() => { copy.textContent = 'Copy'; }, 1400); }).catch(() => { copy.textContent = 'Select and copy'; }); } });
  const box = $('div', { class: 'code' }, $('header', null, $('span', { text: cell.title }), $('small', { text: 'PYTHON' }), copy));
  if (cell.id === 'setup') box.append($('details', null, $('summary', { text: 'Show the imports and data loading used by the snippets below' }), pre)); else box.append(pre);
  if (cell.out) box.append($('pre', { class: 'o' }, $('span', { class: 'ol', text: 'OUTPUT' }), document.createTextNode(cell.out)));
  return box;
};

/* ---------- quiz ---------- */
const quiz = (el, id, qs) => {
  const ans = store.get('quiz.' + id, []), box = $('div', { class: 'quiz' }, $('h3', { text: 'Check yourself' })), score = $('p', { class: 'qs' }); box.append(score);
  const upd = () => { const n = qs.filter((q, i) => ans[i] != null).length, ok = qs.filter((q, i) => ans[i] === q.a).length; score.textContent = n ? `${ok} of ${n} answered correctly, ${qs.length - n} to go.` : `${qs.length} questions. Each explains itself once you answer.`; if (n === qs.length && !C.done().includes(id)) { C.setDone(id, true); const cb = document.getElementById('donecb'); if (cb) cb.checked = true; } };
  qs.forEach((q, qi) => {
    const why = $('p', { class: 'why', hidden: true }), os = $('div', { class: 'os' });
    const show = () => { [...os.children].forEach((b, i) => { b.disabled = true; if (i === q.a) b.classList.add('ok'); else if (i === ans[qi]) b.classList.add('no'); }); why.innerHTML = (ans[qi] === q.a ? '<b>Correct.</b> ' : '<b>Not quite.</b> ') + q.why; why.hidden = false; };
    q.o.forEach((t, i) => os.append($('button', { type: 'button', html: t, onclick() { ans[qi] = i; store.set('quiz.' + id, ans); show(); upd(); } })));
    box.append($('div', { class: 'q' }, $('p', { class: 'qq', html: `${qi + 1}. ${q.q}` }), os, why)); if (ans[qi] != null) show();
  });
  box.append($('p', null, $('button', { type: 'button', class: 'btn', text: 'Reset answers', onclick() { store.set('quiz.' + id, []); C.rerender(); } })));
  upd(); el.replaceWith(box);
};

/* ---------- router and unit loader ---------- */
const home = document.getElementById('home'), unitEl = document.getElementById('unit'), barEl = document.getElementById('bar');
const scripts = {}; const loadScript = src => scripts[src] || (scripts[src] = new Promise((res, rej) => { const s = $('script', { src }); s.onload = res; s.onerror = () => rej(new Error('could not load ' + src)); document.head.append(s); }));
const textOf = {}; const loadText = u => textOf[u] || (textOf[u] = fetch(u).then(r => { if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.text(); }));
const loadCSS = href => scripts[href] || (scripts[href] = new Promise((res, rej) => { const l = $('link', { rel: 'stylesheet', href }); l.onload = res; l.onerror = () => rej(new Error('could not load ' + href)); document.head.append(l); }));
C.loadScript = loadScript; C.loadText = loadText; C.loadCSS = loadCSS;
let current = null;
function bar() {
  const u = current && C.UNITS.find(x => x.id === current), i = u ? C.UNITS.indexOf(u) : -1, d = C.done().length, n = C.UNITS.length;
  const nv = (j, sym, lab) => $('a', { class: 'nv', href: j >= 0 && j < n ? '#unit-' + C.UNITS[j].id : '#top', 'aria-label': lab, 'aria-disabled': String(!(j >= 0 && j < n)), text: sym });
  barEl.replaceChildren($('div', { class: 'wrap' }, $('a', { class: 'brand', href: '#top', text: 'Machine Learning Course' }), u ? $('span', { class: 'here', text: `Part ${'I II III IV V VI'.split(' ')[u.part]} · Unit ${+u.id} of ${n}` }) : null, $('span', { class: 'sp' }),
    $('a', { class: 'lk', href: '#notation', text: 'Formulas', 'aria-current': current === 'notation' ? 'page' : null }), $('a', { class: 'lk', href: '#glossary', text: 'Glossary', 'aria-current': current === 'glossary' ? 'page' : null }),
    $('span', { class: 'prog' }, $('span', { class: 'pb' }, $('i', { style: `width:${d / n * 100}%` })), `${d}/${n} done`), u ? nv(i - 1, '←', 'Previous unit') : null, u ? nv(i + 1, '→', 'Next unit') : null, u ? $('a', { class: 'nv', href: '#index', 'aria-label': 'All units', text: '☰' }) : null));
}
const fail = (el, what, e) => { console.error(what, e); el.append($('div', { class: 'err', text: `${what} could not start (${e.message}). Reload the page to try again.` })); };
async function showUnit(id, keep) {
  const u = C.UNITS.find(x => x.id === id), i = C.UNITS.indexOf(u), sy = window.scrollY; current = id; bar();
  home.hidden = true; unitEl.hidden = false; if (!keep) { unitEl.replaceChildren($('div', { class: 'wrap load', text: `Loading unit ${+id}…` })); window.scrollTo(0, 0); }
  if (+id > C.READY) { unitEl.replaceChildren($('div', { class: 'wrap load' }, `Unit ${+id}, “${u.t}”, is still being written. Units 1 to ${C.READY} are ready. `, $('a', { href: '#index', text: 'Back to all units' }))); return; }
  let html, code;
  try { [html, code] = await Promise.all([loadText(`units/u${id}.html`), getJSON(`code/u${id}.json`).catch(() => ({ cells: [] })), loadScript(`units/u${id}.js`), C.explainReady()]); }
  catch (e) { unitEl.replaceChildren($('div', { class: 'wrap load' }, `Unit ${+id} could not be loaded (${e.message}). Check the connection and reload.`)); return; }
  if (current !== id) return;
  const def = C.defs[id] || {}, body = $('div', { class: 'wrap ub', html });
  C.explain(body, +id + '.', id);        // formula cards, inline maths, glossary pop-ups (explain.js)
  const lede = body.querySelector(':scope > .lede'), goals = body.querySelector(':scope > .goals');
  const head = $('header', { class: 'uh' }, $('div', { class: 'wrap g' }, $('div', null, $('div', { class: 'eyebrow' }, $('span', { class: 'no', text: 'UNIT ' + id }), `Part ${'I II III IV V VI'.split(' ')[u.part]} · ${C.PARTS[u.part]}`), $('h1', { text: u.t }), lede, $('div', { class: 'meta' }, $('span', { text: `about ${u.min} min` }), ...u.data.split(' · ').map(d => $('span', { text: 'data: ' + d })))), $('div', null, $('p', { class: 'gt', text: 'After this unit you can' }), goals)));
  unitEl.replaceChildren(head, body);
  let labNo = 0;
  for (const el of body.querySelectorAll('.lab[data-lab]')) {
    const h4 = el.querySelector('h4'), sub = el.querySelector('.sub'), tr = el.querySelector('.try'), ctl = $('div', { class: 'ctl' }), out = $('div', { class: 'out' });
    h4.prepend($('span', { class: 'tag', text: `LAB ${+id}.${++labNo}` })); el.replaceChildren($('header', null, h4, sub), $('div', { class: 'lb' + (el.hasAttribute('data-wide') ? ' wide' : '') }, ctl, out), tr || '');
    const fn = def.labs && def.labs[el.dataset.lab]; if (!fn) { fail(out, 'This lab', new Error('not defined')); continue; }
    try { Promise.resolve(fn({ ctl, out, root: el })).catch(e => fail(out, 'This lab', e)); } catch (e) { fail(out, 'This lab', e); }
  }
  for (const el of body.querySelectorAll('figure[data-fig]')) { el.classList.add('fig'); const fn = def.figs && def.figs[el.dataset.fig]; if (!fn) { fail(el, 'This figure', new Error('not defined')); continue; } try { Promise.resolve(fn(el)).catch(e => fail(el, 'This figure', e)); } catch (e) { fail(el, 'This figure', e); } }
  for (const el of body.querySelectorAll('[data-code]')) { const cell = code.cells.find(c => c.id === el.dataset.code); el.replaceWith(cell ? codeBlock(cell) : $('div', { class: 'err', text: 'Code example missing: ' + el.dataset.code })); }
  for (const t of body.querySelectorAll('table.t')) if (!t.parentElement.classList.contains('scroll')) { const d = $('div', { class: 'scroll' }); t.replaceWith(d); d.append(t); }      // wide tables scroll inside their own box on narrow screens
  const qz = body.querySelector('[data-quiz]'); if (qz && def.quiz) quiz(qz, id, def.quiz);
  const cb = $('input', { type: 'checkbox', id: 'donecb' }); cb.checked = C.done().includes(id); cb.addEventListener('change', () => C.setDone(id, cb.checked));
  const link = (j, lab) => j >= 0 && j < C.UNITS.length ? $('a', { href: '#unit-' + C.UNITS[j].id }, $('small', { text: lab }), `${+C.UNITS[j].id}. ${C.UNITS[j].t}`) : $('a', { href: '#index' }, $('small', { text: lab }), 'All units');
  body.append($('label', { class: 'done chk', for: 'donecb' }, cb, $('span', { text: 'Mark this unit as complete' })), $('nav', { class: 'unav', 'aria-label': 'Units' }, link(i - 1, '← Previous'), link(i + 1, 'Next →')));
  if (keep) window.scrollTo(0, sy);
  else if (C.jump) { const t = body.querySelector('#' + C.jump); if (t) t.scrollIntoView(); }
  C.jump = null;
}
function route(keep) {
  const h = location.hash.slice(1), m = /^unit-(\d\d)$/.exec(h);
  if (m && C.UNITS.some(u => u.id === m[1])) return showUnit(m[1], keep === true);
  if (h === 'notation' || h === 'glossary') { const sy = window.scrollY; current = h; bar(); home.hidden = true; unitEl.hidden = false; if (keep !== true) { unitEl.replaceChildren($('div', { class: 'wrap load', text: 'Loading…' })); window.scrollTo(0, 0); } return C.page(h, unitEl).then(() => { if (keep === true) window.scrollTo(0, sy); }); }
  current = null; bar(); unitEl.hidden = true; unitEl.replaceChildren(); home.hidden = false; if (C.home) C.home();
  const t = h && document.getElementById(h); if (t && keep !== true) t.scrollIntoView(); else if (keep !== true) window.scrollTo(0, 0);
}
C.rerender = () => route(true);
window.addEventListener('hashchange', () => route());
const retheme = () => { colCache = {}; C.rerender(); };
new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', retheme);
C.start = () => route();
})();
