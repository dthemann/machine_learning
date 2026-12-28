C.unit('07', {
  labs: {
    async who({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), sc = ML.scaler(ML.pick(raw, tr)), Xtr = ML.pick(raw, tr).map(sc.f), ytr = ML.pick(D.y, tr), kn = ML.knn(Xtr, ytr, 3);
      let w = 'uniform', pm = 2, q = [45, 17.6], els = [];
      const sK = C.slider(ctl, { label: 'k, neighbours that vote', min: 1, max: 25, step: 1, value: 5, on: () => { field(); query(); } });
      C.seg(ctl, { label: 'Vote', options: [['uniform', 'one bird, one vote'], ['distance', 'weighted by 1/distance']], value: w, on: v => { w = v; field(); query(); } });
      C.seg(ctl, { label: 'Distance', options: [[2, 'Euclidean'], [1, 'Manhattan']], value: pm, on: v => { pm = v; field(); query(); } });
      const say = C.msg(ctl);
      C.legend(out, [...D.names.map((s, k) => ({ c: C.CLS[k], label: s })), { c: '--ink', label: 'neighbourhood of the query', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 400, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', grid: false, table: false, label: 'k-NN map with the neighbours of a movable query point' }), fld = C.field(p);
      p.dots(tr.map(i => D.bl[i]), tr.map(i => D.bd[i]), { c: k => C.CLS[ytr[k]], r: 3.6 });
      function field() { fld.draw((x, y) => kn.proba(sc.f([x, y]), sK.value, w, pm)); }
      function query() {
        els.forEach(e => e.remove()); els = [];
        const k = sK.value, qs = sc.f(q), nb = kn.neighbours(qs, k, pm).map(e => [e[0], e[1]]), r = nb[nb.length - 1][1];
        const ball = ML.range(73, i => { const a = i / 72 * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a), f = pm === 1 ? r / (Math.abs(c) + Math.abs(s)) : r; return [sc.mu[0] + sc.sd[0] * (qs[0] + f * c), sc.mu[1] + sc.sd[1] * (qs[1] + f * s)]; });
        els.push(p.poly(ball, { c: '--ink', w: 1.5, close: true, fill: '--pan', fop: 0.35 }));
        for (const [i] of nb) els.push(p.seg(q[0], q[1], D.bl[tr[i]], D.bd[tr[i]], { c: C.CLS[ytr[i]], w: 2 }));
        els.push(p.marker(q[0], q[1]));
        const v = [0, 0, 0], cnt = [0, 0, 0]; nb.forEach(([i, d]) => { cnt[ytr[i]]++; v[ytr[i]] += w === 'distance' ? 1 / Math.max(d, 1e-9) : 1; }); const tot = ML.sum(v), win = ML.argmax(v);
        say(`Query: bill ${q[0].toFixed(1)} × ${q[1].toFixed(1)} mm.<br>` + D.names.map((s, c) => `${s} <b>${cnt[c]}</b>${w === 'distance' && cnt[c] ? ' (' + C.pct(v[c] / tot, 0) + ' of the weight)' : ''}`).join(', ') + `.<br>Prediction: <b>${D.names[win]}</b>, probability ${C.pct(v[win] / tot, 0)}.`);
      }
      const move = (x, y) => { q = [Math.max(31.5, Math.min(60.5, x)), Math.max(12.8, Math.min(21.8, y))]; query(); };
      p.onmove = (x, y) => { move(x, y); return true; }; p.drag((x, y) => move(x, y));
      field(); query();
    },
    async curse({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i], D.fl[i], D.bm[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]), sc = ML.scaler(ML.pick(raw, tr)), Z = sc.all(raw), ytr = ML.pick(D.y, tr), yte = ML.pick(D.y, te);
      const ms = [0, 2, 5, 10, 20, 50, 100, 200], build = (m, seed) => { const rnd = ML.rng(seed * 31 + m); return Z.map(z => { const v = z.slice(); for (let j = 0; j < m; j++) v.push(ML.randn(rnd)); return v; }); };
      const res = ms.map(m => { const accs = [], contrast = []; let dist0 = null; for (let s = 1; s <= 3; s++) { const X = build(m, s), kn = ML.knn(ML.pick(X, tr), ytr, 3); accs.push(ML.acc(te.map(i => ML.argmax(kn.proba(X[i], 5))), yte)); if (s === 1) { for (const i of te) { const d = tr.map(j => Math.sqrt(ML.d2(X[i], X[j]))); contrast.push(Math.min(...d) / Math.max(...d)); } dist0 = tr.map(j => Math.sqrt(ML.d2(X[te[0]], X[j]))); } } return { m, acc: ML.mean(accs), contrast: ML.mean(contrast), dist: dist0 }; });
      const sl = C.slider(ctl, { label: 'Noise columns added', min: 0, max: ms.length - 1, step: 1, value: 0, fmt: i => String(ms[i]), on: draw, hint: 'on top of 4 real measurements' });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 250, x: [-5, 205], y: [0.3, 1.02], yt: [0.4, 0.6, 0.8, 1], yf: v => Math.round(v * 100) + '%', xl: 'noise columns added', yl: 'test accuracy, k = 5', tf: v => C.pct(v), label: 'k-NN test accuracy against the number of added noise columns' });
      const st = C.stats(out, [['a', 'Test accuracy'], ['c', 'Nearest ÷ farthest distance'], ['d', 'Dimensions']]);
      const q = C.plot(out, { w: 660, h: 220, x: [0, 2.2], y: [0, 80], xl: 'distance to a training bird ÷ mean distance', yl: 'training birds', table: false, label: 'Histogram of relative distances from one test bird to all training birds' });
      const base = Math.max(...[0, 1, 2].map(k => yte.filter(v => v === k).length)) / yte.length;
      function draw() {
        const r = res[sl.value]; p.clear(); p.hline(base, { c: '--mute', w: 1.5, dash: true, label: 'always the largest species, ' + C.pct(base, 0) }); p.line(ms, res.map(e => e.acc), { label: 'test accuracy' }); p.dots(ms, res.map(e => e.acc), { r: 4 }); p.marker(r.m, r.acc);
        const mean = ML.mean(r.dist), bins = Array(44).fill(0); r.dist.forEach(d => { bins[Math.min(43, Math.floor(d / mean / 0.05))]++; });
        q.domain(null, [0, Math.max(40, Math.ceil(Math.max(...bins) / 20) * 20)]); q.clear(); q.bars(ML.range(44, i => (i + 0.5) * 0.05), bins, { w: 10, tip: i => `<b>${bins[i]}</b> birds at ${(i * 0.05).toFixed(2)}–${((i + 1) * 0.05).toFixed(2)} × the mean distance` });
        st.set('a', C.pct(r.acc)); st.set('c', r.contrast.toFixed(2), '1.00 = all equally far'); st.set('d', String(4 + r.m));
        say(r.m === 0 ? 'Four informative features: neighbours are close and almost always of the right species.' : `With ${r.m} noise columns the nearest training bird is on average <b>${C.pct(r.contrast, 0)}</b> as far away as the farthest.`);
      }
      draw();
    }
  },
  figs: {
    async cvk(el) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), ks = [1, 2, 3, 5, 7, 9, 11, 15, 21, 31, 45, 61, 81, 121, 160];
      const rnd = ML.rng(11), fold = Array(n).fill(-1); for (let c = 0; c < 3; c++) { const idx = tr.filter(i => D.y[i] === c), pm = ML.perm(idx.length, rnd); pm.forEach((j, q) => { fold[idx[j]] = q % 5; }); }
      const acc = { uniform: ks.map(() => []), distance: ks.map(() => []) };
      for (let f = 0; f < 5; f++) { const a = tr.filter(i => fold[i] !== f), b = tr.filter(i => fold[i] === f), sc = ML.scaler(ML.pick(raw, a)), kn = ML.knn(ML.pick(raw, a).map(sc.f), ML.pick(D.y, a), 3), yb = ML.pick(D.y, b); for (const w of ['uniform', 'distance']) ks.forEach((k, j) => acc[w][j].push(ML.acc(b.map(i => ML.argmax(kn.proba(sc.f(raw[i]), k, w))), yb))); }
      const mu = w => acc[w].map(ML.mean), se = acc.uniform.map(a => ML.sd(a) / 2), m = mu('uniform'), best = ML.argmax(m);
      C.legend(el, [{ c: '--c1', label: 'one bird, one vote', shape: 'ln' }, { c: '--c2', label: 'weighted by 1/distance', shape: 'ln' }]);
      const p = C.plot(el, { w: 760, h: 300, x: [1, 160], xlog: true, xt: [1, 2, 3, 5, 10, 20, 50, 100, 160], y: [0.74, 1], yf: v => Math.round(v * 100) + '%', tf: v => C.pct(v), xl: 'k, number of neighbours (log scale)', yl: '5-fold CV accuracy', label: 'Cross-validated accuracy against k' });
      p.band(ks, m.map((v, i) => v - se[i]), m.map((v, i) => Math.min(1, v + se[i]))); p.line(ks, m, { label: 'one bird, one vote' }); p.line(ks, mu('distance'), { c: '--c2', label: 'weighted by 1/distance' }); p.hline(m[best] - se[best], { c: '--mute', w: 1, dash: true, label: 'best minus one standard error' }); p.marker(ks[best], m[best]); p.text(ks[best], m[best], `best: k = ${ks[best]}, ${C.pct(m[best])}`, { dx: 10, dy: -10 });
      const ok = ks.filter((k, i) => m[i] >= m[best] - se[best]); el.querySelector('figcaption').append(` Here that holds for k = ${ok[0]} to ${ok[ok.length - 1]}.`);
    }
  },
  quiz: [
    { q: 'k-NN is called a lazy learner. What is the practical consequence?', o: ['It cannot overfit', 'Training is instant, but every prediction compares the query with the stored training rows', 'It needs fewer training rows than other models', 'It cannot be used for regression'], a: 1, why: 'There is no fitting step; the work is deferred to prediction time, where a naive query costs one distance computation per stored row. Indexes and approximate search exist to cut that cost.' },
    { q: 'Adding 100 noise columns drops k-NN from 99% to 72%, while a logistic regression on the same data barely changes. Why?', o: ['Logistic regression ignores scaling', 'k-NN weights every feature equally in the distance; a model with coefficients can learn weights near zero for useless features', 'k-NN needs k to be larger than the number of features', 'The noise columns are correlated with the species'], a: 1, why: 'Each noise column adds a random amount to every distance. With enough of them the random part dominates and neighbours are effectively chosen at random. A fitted linear model sees that the noise columns do not reduce the loss and leaves their coefficients small.' },
    { q: 'Data are spread evenly in a 10-dimensional unit cube. A neighbourhood that contains 10% of the points extends over roughly what share of each feature\'s range?', o: ['10%', '32%', '50%', '80%'], a: 3, why: 'The edge length is 0.1^(1/10) ≈ 0.79. In two dimensions it would be 0.32. A neighbourhood that covers four fifths of every feature is not local in any useful sense.' },
    { q: 'Cross-validated accuracy on 249 birds is between 98.0% and 99.2% for every k from 1 to 25, and the grid search returns k = 1. How should you read this?', o: ['k = 1 is clearly the best model', 'The curve is flat: the differences amount to at most three birds, so choose a moderate k for stability', 'The data are too easy for k-NN', 'Cross-validation has failed'], a: 1, why: 'One bird is 0.4 percentage points here. The search has to return some maximum, but a flat top means the data cannot distinguish the candidates. A moderate k averages over more neighbours and is less sensitive to a single mislabelled or unusual bird.' }
  ]
});
