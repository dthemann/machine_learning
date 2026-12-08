C.unit('11', {
  labs: {
    async forest({ ctl, out }) {
      const D = await C.data('penguins'), $ = C.$, n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]), Xtr = ML.pick(raw, tr), ytr = ML.pick(D.y, tr), yte = ML.pick(D.y, te), N = 200;
      const modes = { rf: ['Random forest', { maxFeat: 1, bootstrap: true }], bag: ['Bagging only', { maxFeat: 2, bootstrap: true }], none: ['No randomness', { maxFeat: 2, bootstrap: false }] }, cache = {};
      let mode = 'rf', timer = null;
      const sN = C.slider(ctl, { label: 'Trees averaged', min: 1, max: N, step: 1, value: 1, on: () => { clearTimeout(timer); timer = setTimeout(draw, 25); } });
      C.seg(ctl, { label: 'Source of variety', options: Object.keys(modes).map(k => [k, modes[k][0]]), value: mode, on: v => { mode = v; draw(); }, hint: 'forest = bootstrap sample + one random feature per split' });
      const say = C.msg(ctl);
      C.legend(out, [...D.names.map((s, k) => ({ c: C.CLS[k], label: s })), { c: '--mute', label: 'training' }, { c: '--mute', label: 'test', shape: 'ho' }]);
      const p = C.plot(out, { w: 660, h: 340, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', grid: false, table: false, hover: false, label: 'Decision map of the averaged trees' }), fld = C.field(p, { res: 5 });
      p.dots(D.bl, D.bd, { c: i => C.CLS[D.y[i]], hollow: i => !!D.test[i], r: 3.2 });
      const st = C.stats(out, [['te', 'Test accuracy'], ['oob', 'Out-of-bag accuracy'], ['one', 'First tree alone, test']]);
      const thumbs = $('div', { class: 'three' }); out.append($('p', { class: 'msg', html: '<b>Trees 1, 2 and 3 on their own</b>' }), thumbs);
      const tp = ML.range(3, () => { const b = $('div'); thumbs.append(b); const q = C.plot(b, { w: 230, h: 150, m: { l: 3, r: 3, t: 3, b: 3 }, x: [31, 61], y: [12.6, 22], xaxis: false, yaxis: false, grid: false, table: false, hover: false, minw: 120, label: 'Decision map of a single tree' }); return C.field(q, { res: 4 }); });
      C.legend(out, [{ c: '--c2', label: 'test error', shape: 'ln' }, { c: '--c1', label: 'out-of-bag error', shape: 'ln' }]);
      const q = C.plot(out, { w: 660, h: 200, x: [1, N], xlog: true, xt: [1, 2, 5, 10, 20, 50, 100, 200], y: [0, 0.16], yf: v => Math.round(v * 100) + '%', tf: v => C.pct(v), xl: 'trees averaged (log scale)', yl: 'error rate', label: 'Test and out-of-bag error against the number of trees' });
      const fit = k => { if (cache[k]) return cache[k]; const f = ML.forest(Xtr, ytr, Object.assign({ K: 3, n: N, seed: 4 }, modes[k][1])), votes = te.map(() => [0, 0, 0]), terr = []; for (let t = 0; t < N; t++) { te.forEach((i, j) => { const pr = f.trees[t].predict(raw[i]); for (let c = 0; c < 3; c++) votes[j][c] += pr[c]; }); terr.push(1 - ML.acc(votes.map(ML.argmax), yte)); } return (cache[k] = { f, terr, oob: f.oobCurve() }); };
      function draw() {
        const { f, terr, oob } = fit(mode), m = sN.value, xs = ML.range(N, i => i + 1);
        fld.draw((x, y) => f.proba([x, y], m)); tp.forEach((t, i) => t.draw((x, y) => f.trees[i].predict([x, y]), { a0: 0.12, a1: 0.45 }));
        st.set('te', C.pct(1 - terr[m - 1])); st.set('oob', oob && !isNaN(oob[m - 1]) ? C.pct(1 - oob[m - 1]) : '–', oob ? 'birds a tree did not see' : 'needs bootstrap samples'); st.set('one', C.pct(1 - terr[0]));
        q.clear(); if (oob) q.line(xs, oob, { label: 'out-of-bag error' }); q.line(xs, terr, { c: '--c2', label: 'test error' }); q.vline(m, { label: m + (m === 1 ? ' tree' : ' trees'), left: m > 30 });
        say(mode === 'none' ? 'Without resampling or random features every tree is the same tree. The three small maps are identical and the error curve is flat.' : mode === 'bag' ? 'Each tree sees a different bootstrap sample but may always use the best feature. The trees differ, though less than in a forest.' : 'Each tree sees its own bootstrap sample and each split may use only one randomly chosen feature.');
      }
      draw();
    },
    async imp({ ctl, out }) {
      const D = await C.data('u11'), $ = C.$; let kind = 'mdi', leaf = '1';
      C.seg(ctl, { label: 'Importance measure', options: [['mdi', 'Impurity-based'], ['ptest', 'Permutation, test data'], ['ptrain', 'Permutation, training data']], value: kind, on: v => { kind = v; draw(); } });
      C.seg(ctl, { label: 'Minimum leaf size', options: [['1', '1 (default)'], ['20', '20']], value: leaf, on: v => { leaf = v; draw(); } });
      const say = C.msg(ctl), st = C.stats(out, [['r', 'Rank of noise_number'], ['tr', 'Training AUC'], ['te', 'Test AUC']]), box = $('div'); out.append(box);
      C.legend(out, [{ c: '--c1', label: 'real feature', shape: 'sq' }, { c: '--c2', label: 'simulated noise column', shape: 'sq' }]);
      function draw() {
        const R = D[leaf], v = R[kind], order = ML.range(v.length).sort((a, b) => v[b] - v[a]), top = order.slice(0, 10), noise = [D.cols.indexOf('noise_number'), D.cols.indexOf('noise_category')]; for (const i of noise) if (!top.includes(i)) top.push(i);
        box.replaceChildren(); C.hbars(box, { items: top.map(i => ({ label: D.cols[i], v: v[i], c: noise.includes(i) ? '--c2' : '--c1', lo: kind === 'ptest' ? v[i] - R.ptest_sd[i] : null, hi: kind === 'ptest' ? v[i] + R.ptest_sd[i] : null })), xl: kind === 'mdi' ? 'share of total impurity reduction (training data)' : 'drop in ROC AUC when the column is shuffled', left: 150, w: 660, fmt: x => x.toFixed(3) });
        st.set('r', (order.indexOf(noise[0]) + 1) + ' of ' + v.length); st.set('tr', R.auc_train.toFixed(3)); st.set('te', R.auc_test.toFixed(3));
        say(kind === 'mdi' ? 'Counted on the training rows while the trees were grown. A column with many distinct values gets credit for the splits that memorise.' : kind === 'ptest' ? 'Measured on customers the forest has not seen. Shuffling a column that carries no information costs nothing.' : 'Permutation on the training rows: better than impurity, but an overfitted forest still relies a little on what it memorised.');
      }
      draw();
    }
  },
  quiz: [
    { q: 'Why does a random forest restrict each split to a random subset of the features?', o: ['To train faster', 'To make the trees less correlated, so that averaging removes more variance', 'To reduce the bias of each tree', 'To avoid the need for pruning'], a: 1, why: 'The variance of an average of correlated trees cannot fall below ρσ². Random feature subsets stop every tree from making the same first splits, which lowers ρ. The speed-up is a side effect.' },
    { q: 'You raise the number of trees from 200 to 800. What is the risk?', o: ['The forest overfits', 'None for accuracy; the error stays flat and only time and memory grow', 'The out-of-bag estimate becomes biased', 'Individual trees get deeper'], a: 1, why: 'Each additional tree is another draw from the same distribution of trees. The average converges; it does not start to fit noise. This is different from boosting, where every added tree fits what the previous ones left over.' },
    { q: 'A column of random numbers ranks fourth by impurity-based importance. Why, and what should you use instead?', o: ['The forest has too few trees; add more', 'Deep trees split small nodes on many-valued features to memorise training rows, and the measure counts those splits; use permutation importance on held-out data', 'Random numbers correlate with churn by chance; remove them', 'Impurity importance is always wrong'], a: 1, why: 'The measure is computed on the rows the trees were fitted to, so memorisation looks like signal. On data the forest has not seen, shuffling the noise column changes nothing, and permutation importance reports zero.' },
    { q: 'Which trees contribute to the out-of-bag prediction for training row i?', o: ['All trees', 'Only the trees whose bootstrap sample did not contain row i', 'Only the first tree', 'The trees with the lowest training error'], a: 1, why: 'A bootstrap sample omits each row with probability (1 − 1/n)ⁿ ≈ 0.37. For those trees row i is new data, so averaging them gives an honest prediction without a separate validation set.' }
  ]
});
