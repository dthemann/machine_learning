C.unit('01', {
  labs: {
    async flex({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]);
      const sc = ML.scaler(ML.pick(raw, tr)), X = sc.all(raw), kn = ML.knn(ML.pick(X, tr), ML.pick(D.y, tr), 3);
      const ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150];
      const err = (k, idx) => 1 - ML.acc(idx.map(i => ML.argmax(kn.proba(X[i], k))), ML.pick(D.y, idx));
      const etr = ks.map(k => err(k, tr)), ete = ks.map(k => err(k, te));
      const sl = C.slider(ctl, { label: 'k, neighbours that vote', min: 0, max: ks.length - 1, step: 1, value: 4, fmt: i => 'k = ' + ks[i], on: draw, hint: 'small k = flexible, large k = rigid' });
      const say = C.msg(ctl);
      C.legend(out, [...D.names.map((s, k) => ({ c: C.CLS[k], label: s })), { c: '--mute', label: 'training' }, { c: '--mute', label: 'test', shape: 'ho' }]);
      const p = C.plot(out, { w: 660, h: 360, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', grid: false, table: false, label: 'k-NN decision map of penguin species' }), fld = C.field(p);
      p.dots(D.bl, D.bd, { c: i => C.CLS[D.y[i]], hollow: i => !!D.test[i], r: 3.6, tip: i => `<b>${D.names[D.y[i]]}</b> ${D.test[i] ? 'test' : 'training'} bird<br>bill ${D.bl[i]} × ${D.bd[i]} mm` });
      const st = C.stats(out, [['tr', 'Training accuracy'], ['te', 'Test accuracy'], ['gap', 'Gap']]);
      C.legend(out, [{ c: '--c1', label: 'training error', shape: 'ln' }, { c: '--c2', label: 'test error', shape: 'ln' }]);
      const q = C.plot(out, { w: 660, h: 220, x: [1, 150], xlog: true, y: [0, 0.22], xt: [1, 2, 5, 10, 20, 50, 100, 150], yt: [0, 0.05, 0.1, 0.15, 0.2], xl: 'k (log scale); flexibility decreases to the right', yl: 'error rate', yf: v => Math.round(100 * v) + '%', tf: v => C.pct(v), label: 'Training and test error against k' });
      function draw() {
        const i = sl.value, k = ks[i];
        fld.draw((x, y) => kn.proba(sc.f([x, y]), k));
        st.set('tr', C.pct(1 - etr[i])); st.set('te', C.pct(1 - ete[i])); st.set('gap', ((ete[i] - etr[i]) * 100).toFixed(1) + ' pts');
        q.clear(); q.line(ks, etr, { label: 'training error' }); q.line(ks, ete, { c: '--c2', label: 'test error' }); q.vline(k, { label: 'k = ' + k, left: k > 20 });
        say(k <= 2 ? '<b>Overfitting.</b> The map has islands around single birds; training error is near zero and test error is higher.' : etr[i] > 0.1 ? '<b>Underfitting.</b> So many birds vote that the smallest species is outvoted everywhere. Both errors are high.' : '<b>Good fit.</b> Training and test error are close, and both are low.');
      }
      draw();
    },
    async resplit({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), byC = [0, 1, 2].map(k => ML.range(n).filter(i => D.y[i] === k));
      let frac = 0.25, k = 7, seed = 1;
      C.seg(ctl, { label: 'Share held out as test', options: [[0.1, '10%'], [0.25, '25%'], [0.5, '50%']], value: frac, on: v => { frac = v; run(); } });
      C.seg(ctl, { label: 'Model', options: [[1, 'k = 1'], [7, 'k = 7'], [50, 'k = 50']], value: k, on: v => { k = v; run(); } });
      C.button(ctl, { label: 'Draw 300 new splits', pri: true, on: () => { seed++; run(); } });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 300, x: [0.835, 1.008], y: [0, 100], xt: [0.84, 0.88, 0.92, 0.96, 1], xf: v => Math.round(v * 100) + '%', xl: 'test accuracy of one split', yl: 'number of splits (of 300)', label: 'Histogram of test accuracy over 300 random splits' });
      const st = C.stats(out, [['m', 'Mean'], ['r', 'Lowest to highest'], ['sd', 'Standard deviation'], ['n', 'Test birds']]);
      function run() {
        const rnd = ML.rng(seed * 7919 + Math.round(frac * 100) + k), acc = [];
        for (let s = 0; s < 300; s++) {
          const te = [], tr = []; for (const c of byC) { const pm = ML.perm(c.length, rnd), nt = Math.round(c.length * frac); pm.forEach((j, q) => (q < nt ? te : tr).push(c[j])); }
          const sc = ML.scaler(ML.pick(raw, tr)), kn = ML.knn(ML.pick(raw, tr).map(sc.f), ML.pick(D.y, tr), 3);
          acc.push(ML.acc(te.map(i => ML.argmax(kn.proba(sc.f(raw[i]), k))), ML.pick(D.y, te)));
        }
        const nt = byC.reduce((s, c) => s + Math.round(c.length * frac), 0), bins = {}; for (const a of acc) { const b = Math.max(Math.ceil(0.84 * nt), Math.round(a * nt)); bins[b] = (bins[b] || 0) + 1; }
        const xs = Object.keys(bins).map(Number).sort((a, b) => a - b), ys = xs.map(b => bins[b]), top = Math.max(...ys);
        p.domain(null, [0, Math.ceil(top / 20) * 20]); p.clear(); p.bars(xs.map(b => b / nt), ys, { w: Math.max(4, Math.min(22, p.pw / 0.173 / nt - 3)), tip: i => `<b>${ys[i]}</b> splits: ${nt - xs[i]} of ${nt} test birds wrong, ${C.pct(xs[i] / nt)}` });
        const mean = ML.mean(acc); p.vline(mean, { label: 'mean ' + C.pct(mean), left: mean > 0.95 });
        st.set('m', C.pct(mean)); st.set('r', C.pct(Math.min(...acc), 0) + ' – ' + C.pct(Math.max(...acc), 0)); st.set('sd', (ML.sd(acc) * 100).toFixed(1) + ' pts'); st.set('n', String(nt));
        say(`The baseline that always answers Adelie scores <b>44%</b>, far left of this chart. The spread you see is the uncertainty of any single test score.`);
      }
      run();
    }
  },
  quiz: [
    { q: 'A 1-nearest-neighbour model scores 100% on the training birds and 94% on the test birds. Which statement is right?', o: ['The model is underfitting', 'The 94% is the estimate to report; the 100% says nothing about new birds', 'The test set must be too small, because the two numbers should agree', 'The model should be retrained until both numbers are 100%'], a: 1, why: 'With k = 1 every training point is its own nearest neighbour, so 100% is guaranteed and carries no information. Only the held-out score estimates performance on new data.' },
    { q: 'You try 30 model variants and report the test accuracy of the best one. Why is that number too optimistic?', o: ['Because test sets are always easier than training sets', 'Because the best of 30 noisy scores is partly best by luck, and you selected on that luck', 'Because 30 models overfit the training data', 'It is not optimistic as long as the test set was held out'], a: 1, why: 'Each test score is the true performance plus noise. Picking the maximum picks the model with the luckiest noise as well. Selection needs a validation set or cross-validation; the test set is for the one final model.' },
    { q: 'Which of these is a hyperparameter?', o: ['The slope found by least squares', 'A split threshold found while growing a tree', 'The number of neighbours k in k-NN', 'The weights of a trained network'], a: 2, why: 'k is set before training and controls flexibility. Slopes, thresholds and weights are parameters: the training algorithm finds them from the data.' },
    { q: 'A fraud model reaches 99.2% accuracy. Fraud makes up 0.7% of transactions. What do you conclude?', o: ['The model is excellent', 'The model is worse, by accuracy, than a baseline that never flags fraud', 'Accuracy cannot be computed for rare classes', 'The model overfits'], a: 1, why: 'Always answering “no fraud” is right 99.3% of the time. Against that baseline, 99.2% is a loss, and accuracy is the wrong metric here. Units 5 and 14 cover the alternatives.' }
  ]
});
