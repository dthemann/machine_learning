(function () {
// node-link diagram of an ML.tree root; names = class names, feat = feature labels
const drawTree = (box, root, feat) => {
  let leaves = 0, maxd = 0; const nodes = [];
  (function walk(t, d) { t._d = d; maxd = Math.max(maxd, d); if (t.L) { walk(t.L, d + 1); walk(t.R, d + 1); t._x = (t.L._x + t.R._x) / 2; } else t._x = leaves++; nodes.push(t); })(root, 0);
  const W = 660, dy = maxd > 5 ? 34 : 50, H = 50 + maxd * dy + 22, sx = x => 40 + (leaves > 1 ? x / (leaves - 1) : 0.5) * (W - 80), sy = d => 32 + d * dy, S = C.S;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Decision tree with ${leaves} leaves`, style: 'display:block;width:100%;max-width:780px;height:auto' });
  for (const t of nodes) if (t.L) for (const ch of [t.L, t.R]) { const e = S('line', { x1: sx(t._x), y1: sy(t._d), x2: sx(ch._x), y2: sy(ch._d) }, svg); e.style.stroke = 'var(--axis)'; e.style.strokeWidth = '1.5px'; }
  const small = leaves > 14;
  for (const t of nodes) {
    const k = ML.argmax(t.value), r = small ? 5 : 8, c = S(t.L ? 'rect' : 'circle', t.L ? { x: sx(t._x) - r, y: sy(t._d) - r, width: 2 * r, height: 2 * r, rx: 2 } : { cx: sx(t._x), cy: sy(t._d), r }, svg);
    c.style.fill = C.cv(C.CLS[k]); c.style.stroke = 'var(--pan)'; c.style.strokeWidth = '1.5px'; c.style.opacity = 0.45 + 0.55 * t.value[k];
    const ti = S('title', null, c); ti.textContent = (t.L ? `${feat[t.f]} ≤ ${t.thr.toFixed(1)}; ` : 'leaf; ') + `${t.n} birds: ${t.cnt.join(' / ')}`;
    if (t.L && !small) { const tx = S('text', { x: sx(t._x), y: sy(t._d) - 12, 'text-anchor': 'middle' }, svg); tx.textContent = `${feat[t.f]} ≤ ${t.thr.toFixed(1)}`; tx.style.cssText = 'font:500 11.5px var(--disp);fill:var(--ink);paint-order:stroke;stroke:var(--pan);stroke-width:3px'; }
    if (!t.L && leaves <= 20) { const tx = S('text', { x: sx(t._x), y: sy(t._d) + 21, 'text-anchor': 'middle' }, svg); tx.textContent = t.n; tx.style.cssText = 'font:400 11px var(--disp);fill:var(--mute)'; }
  }
  box.replaceChildren(svg);
};
C.unit('10', {
  labs: {
    async split({ ctl, out }) {
      const D = await C.data('penguins'), tr = ML.range(D.y.length).filter(i => !D.test[i]), y = tr.map(i => D.y[i]), F = { fl: ['flipper length, mm', 0.5], bl: ['bill length, mm', 0.05], bd: ['bill depth, mm', 0.05], bm: ['body mass, g', 12.5] };
      let key = 'fl', crit = 'gini'; const rnd = ML.rng(5), jit = tr.map(() => (rnd() - 0.5) * 0.62);
      const imp = c => { const n = ML.sum(c); if (!n) return 0; if (crit === 'entropy') { let s = 0; for (const v of c) if (v) s -= v / n * Math.log2(v / n); return s; } return 1 - ML.sum(c.map(v => (v / n) ** 2)); };
      C.seg(ctl, { label: 'Measurement', options: Object.keys(F).map(k => [k, F[k][0].split(',')[0]]), value: key, on: v => { key = v; setup(); } });
      C.seg(ctl, { label: 'Impurity', options: [['gini', 'Gini'], ['entropy', 'Entropy']], value: crit, on: v => { crit = v; setup(); } });
      const slBox = C.$('div'); ctl.append(slBox); let sT; const say = C.msg(ctl);
      C.legend(out, D.names.map((s, k) => ({ c: C.CLS[k], label: s })));
      const p = C.plot(out, { w: 660, h: 220, x: [0, 1], y: [-0.5, 2.5], yt: [0, 1, 2], yf: v => D.names[v] || '', m: { l: 78 }, grid: false, table: false, hover: false, label: 'Training birds along the chosen measurement' });
      const st = C.stats(out, [['l', 'Left child'], ['r', 'Right child'], ['w', 'Weighted impurity'], ['g', 'Gain']]);
      const q = C.plot(out, { w: 660, h: 200, m: { l: 78 }, x: [0, 1], y: [0, 0.4], xl: '', yl: 'gain', hover: false, table: false, label: 'Gain against threshold' });
      let x, cand, gains, parent;
      const split = t => { const l = [0, 0, 0], r = [0, 0, 0]; x.forEach((v, i) => (v <= t ? l : r)[y[i]]++); const nl = ML.sum(l), nr = ML.sum(r), w = (nl * imp(l) + nr * imp(r)) / (nl + nr); return { l, r, w, g: parent - w }; };
      function setup() {
        x = tr.map(i => D[key][i]); const s = [...new Set(x)].sort((a, b) => a - b), lo = s[0], hi = s[s.length - 1], pad = (hi - lo) * 0.04; parent = imp([0, 1, 2].map(k => y.filter(v => v === k).length));
        cand = s.slice(0, -1).map((v, i) => (v + s[i + 1]) / 2); gains = cand.map(t => split(t).g); const best = ML.argmax(gains);
        p.o.xl = F[key][0]; q.o.xl = 'threshold on ' + F[key][0]; p.domain([lo - pad, hi + pad]); q.domain([lo - pad, hi + pad], [0, crit === 'gini' ? 0.4 : 1]);
        slBox.replaceChildren(); sT = C.slider(slBox, { label: 'Threshold', min: lo, max: hi, step: F[key][1], value: cand[best], fmt: v => (+v.toFixed(2)).toString(), on: draw });
        slBox.append(C.$('p', null, C.$('button', { type: 'button', class: 'btn', text: 'Jump to the best threshold', onclick() { sT.set(cand[best]); draw(); } }))); draw();
      }
      function draw() {
        const t = sT.value, s = split(t), best = ML.argmax(gains);
        p.clear(); p.rect(p.o.x[0], -0.5, t, 2.5, { c: '--ink', op: 0.06 }); p.dots(x, y.map((v, i) => v + jit[i]), { c: i => C.CLS[y[i]], r: 3.2, ring: 1 }); p.vline(t, { w: 2, label: '≤ ' + (+t.toFixed(2)) + ' goes left', left: t > (p.o.x[0] + p.o.x[1]) / 2 });
        q.clear(); q.line(cand, gains, { c: '--c7', w: 2 }); q.marker(t, Math.max(0, s.g)); q.text(cand[best], gains[best], 'best: ' + (+cand[best].toFixed(2)), { dx: 8, dy: -6 });
        st.set('l', s.l.join(' / '), `impurity ${imp(s.l).toFixed(3)}`); st.set('r', s.r.join(' / '), `impurity ${imp(s.r).toFixed(3)}`); st.set('w', s.w.toFixed(3), `parent: ${parent.toFixed(3)}`); st.set('g', s.g.toFixed(3), `best for this feature: ${gains[best].toFixed(3)}`);
        say('Counts are Adelie / Chinstrap / Gentoo. A split is good when each child is dominated by one species.');
      }
      setup();
    },
    async grow({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr0 = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]);
      let tr = tr0, seed = 0;
      const sD = C.slider(ctl, { label: 'Maximum depth', min: 1, max: 10, step: 1, value: 3, on: draw }), sM = C.slider(ctl, { label: 'Minimum birds per leaf', min: 1, max: 30, step: 1, value: 1, on: draw });
      C.button(ctl, { label: 'Resample the training birds', on: () => { seed++; const rnd = ML.rng(seed * 977); tr = tr0.map(() => tr0[Math.floor(rnd() * tr0.length)]); draw(); } }); C.button(ctl, { label: 'Back to the original sample', on: () => { tr = tr0; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [...D.names.map((s, k) => ({ c: C.CLS[k], label: s })), { c: '--mute', label: 'training' }, { c: '--mute', label: 'test', shape: 'ho' }]);
      const p = C.plot(out, { w: 660, h: 360, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', grid: false, table: false, hover: false, label: 'Decision regions of the tree' }), fld = C.field(p, { res: 3 });
      const st = C.stats(out, [['l', 'Leaves'], ['tr', 'Training accuracy'], ['te', 'Test accuracy']]), box = C.$('div'); out.append(box);
      function draw() {
        const t = ML.tree(tr.map(i => raw[i]), tr.map(i => D.y[i]), { K: 3, depth: sD.value, minLeaf: sM.value });
        fld.draw((x, y) => t.predict([x, y]), { a0: 0.1, a1: 0.4 }); p.clear(); const shown = [...new Set(tr)];
        p.dots(shown.map(i => D.bl[i]), shown.map(i => D.bd[i]), { c: k => C.CLS[D.y[shown[k]]], r: 3.4 }); p.dots(te.map(i => D.bl[i]), te.map(i => D.bd[i]), { c: k => C.CLS[D.y[te[k]]], hollow: true, r: 3.4 });
        const acc = idx => ML.acc(idx.map(i => ML.argmax(t.predict(raw[i]))), idx.map(i => D.y[i]));
        st.set('l', String(t.nLeaves)); st.set('tr', C.pct(acc(tr)), tr === tr0 ? '' : 'on the resample'); st.set('te', C.pct(acc(te)));
        drawTree(box, t.root, ['bill length', 'bill depth']);
        say(tr === tr0 ? 'Squares are questions, circles are leaves; the number under a leaf is its bird count. Hover a node for its rule.' : `Resample ${seed}: about a third of the original birds are missing and others appear twice.`);
      }
      draw();
    }
  },
  figs: {
    async prune(el) {
      const D = await C.data('u10');
      C.legend(el, [{ c: '--c1', label: 'training accuracy', shape: 'ln' }, { c: '--c2', label: '5-fold CV accuracy', shape: 'ln' }, { c: '--mute', label: 'always predict “stays”', shape: 'da' }]);
      const p = C.plot(el, { w: 760, h: 320, x: [1, 1100], xlog: true, xt: [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], y: [0.7, 1], yf: v => Math.round(v * 100) + '%', tf: v => C.pct(v), xl: 'number of leaves (log scale)', yl: 'accuracy', label: 'Training and cross-validated accuracy against tree size' });
      p.hline(D.majority, { c: '--mute', dash: true, w: 1.5 }); p.line(D.leaves, D.train, { label: 'training accuracy' }); p.line(D.leaves, D.cv, { c: '--c2', label: '5-fold CV accuracy' });
      const b = ML.argmax(D.cv); p.marker(D.leaves[b], D.cv[b]); p.text(D.leaves[b], D.cv[b], `best: ${D.leaves[b]} leaves, ${C.pct(D.cv[b])}`, { dx: 10, dy: 18 });
    }
  },
  quiz: [
    { q: 'A node holds 40 Adelie and 10 Chinstrap penguins. What is its Gini impurity?', o: ['0.20', '0.32', '0.50', '0.80'], a: 1, why: '1 − (0.8² + 0.2²) = 1 − 0.68 = 0.32. A pure node has impurity 0, and an evenly mixed two-class node has 0.5.' },
    { q: 'An unrestricted tree on the churn data reaches 99.7% training accuracy and 72.5% in cross-validation, below the majority rate. What happened?', o: ['The tree is underfitting', 'It grew until its leaves were pure and thereby fitted the noise in individual customers', 'Cross-validation does not work for trees', 'Churn cannot be predicted'], a: 1, why: 'With 1,054 leaves for 5,282 customers, most leaves hold a handful of rows. Their majority class is largely chance. A pruned tree with about twenty leaves reaches 79% on the same folds.' },
    { q: 'Why does a tree not need feature scaling?', o: ['It standardises internally', 'A split compares one feature with a threshold, which depends only on the order of the values', 'It uses the Manhattan distance', 'It ignores numeric features'], a: 1, why: 'Multiply a feature by 1,000 and every threshold is multiplied by 1,000 too; the same rows go left and right. No distances and no penalties on coefficients are involved.' },
    { q: 'Three bootstrap resamples of the same data give trees with different root splits. What does this tell you?', o: ['The implementation is non-deterministic', 'Single trees have high variance: close competitors for a split can swap places with small changes in the data', 'The features are useless', 'The trees are too shallow'], a: 1, why: 'When two candidate splits have nearly the same gain, sampling noise decides which wins, and the greedy procedure builds everything else on that choice. Averaging many such trees removes most of this variance, which is the idea of the random forest.' }
  ]
});
})();
