C.unit('12', {
  labs: {
    async stages({ ctl, out }) {
      const B = await C.data('bike'), all = ML.range(B.year.length).filter(i => B.year[i] === 2012), pm = ML.perm(all.length, ML.rng(21)), nf = Math.round(all.length * 0.7), fit = pm.slice(0, nf).map(j => all[j]), val = pm.slice(nf).map(j => all[j]);
      const X = fit.map(i => [B.temp[i]]), y = fit.map(i => B.rentals[i]), N = 300, cache = {}, gx = ML.lin(-5.5, 33, 240);
      let lr = 0.1, depth = 2, playing = null;
      const sM = C.slider(ctl, { label: 'Trees added so far, m', min: 0, max: N, step: 1, value: 3, on: draw });
      C.seg(ctl, { label: 'Learning rate ν', options: [[0.03, '0.03'], [0.1, '0.1'], [0.3, '0.3'], [1, '1.0']], value: lr, on: v => { lr = v; draw(); } });
      C.seg(ctl, { label: 'Depth of each tree', options: [[1, '1'], [2, '2'], [3, '3']], value: depth, on: v => { depth = v; draw(); } });
      const play = C.button(ctl, { label: 'Play from the start', pri: true, on: () => { if (playing) { clearInterval(playing); playing = null; play.textContent = 'Play from the start'; return; } if (matchMedia('(prefers-reduced-motion: reduce)').matches) { sM.set(N); draw(); return; } let m = 0; play.textContent = 'Stop'; playing = setInterval(() => { m += m < 20 ? 1 : m < 80 ? 3 : 8; if (m >= N) { m = N; clearInterval(playing); playing = null; play.textContent = 'Play from the start'; } sM.set(m); draw(); }, 90); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: 'fitting days' }, { c: '--mute', label: 'validation days', shape: 'ho' }, { c: '--ink', label: 'model after m trees', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 280, x: [-6, 34], y: [0, 9200], xl: 'mean temperature of the day, °C', yl: 'rentals per day', yf: v => C.big(v), table: false, hover: false, label: 'Boosted model after m trees' });
      C.legend(out, [{ c: '--c2', label: 'residuals of the fitting days' }, { c: '--c7', label: 'tree m + 1, fitted to these residuals', shape: 'ln' }]);
      const r = C.plot(out, { w: 660, h: 200, x: [-6, 34], y: [-5000, 5000], yt: [-4000, 0, 4000], xl: 'mean temperature of the day, °C', yl: 'residual', yf: v => C.big(v), table: false, hover: false, label: 'Residuals and the next tree' });
      const st = C.stats(out, [['f', 'Fit RMSE'], ['v', 'Validation RMSE'], ['b', 'Best number of trees']]);
      C.legend(out, [{ c: '--c1', label: 'fit RMSE', shape: 'ln' }, { c: '--c2', label: 'validation RMSE', shape: 'ln' }]);
      const q = C.plot(out, { w: 660, h: 200, x: [0, N], y: [600, 2100], yt: [600, 1000, 1400, 1800], xl: 'trees', yl: 'RMSE', yf: v => C.big(v), tf: v => C.big(v), label: 'Fit and validation RMSE against the number of trees' });
      const run = () => { const k = lr + '|' + depth; if (cache[k]) return cache[k]; const g = ML.gbr(X, y, { n: N + 1, lr, depth }), F = fit.map(() => g.f0), V = val.map(() => g.f0), rm = (P, idx) => Math.sqrt(ML.mean(idx.map((i, j) => (B.rentals[i] - P[j]) ** 2))), ef = [rm(F, fit)], ev = [rm(V, val)]; for (let m = 0; m < N; m++) { fit.forEach((i, j) => { F[j] += lr * g.trees[m].predict([B.temp[i]]); }); val.forEach((i, j) => { V[j] += lr * g.trees[m].predict([B.temp[i]]); }); ef.push(rm(F, fit)); ev.push(rm(V, val)); } return (cache[k] = { g, ef, ev, best: ML.argmax(ev.map(v => -v)) }); };
      function draw() {
        const { g, ef, ev, best } = run(), m = sM.value;
        p.clear(); p.dots(val.map(i => B.temp[i]), val.map(i => B.rentals[i]), { c: '--mute', hollow: true, r: 2.4, op: 0.55 }); p.dots(X.map(v => v[0]), y, { r: 3, ring: 1 }); p.line(gx, gx.map(v => g.predict([v], m)), { c: '--ink', w: 2.5 });
        r.clear(); r.hline(0, { c: '--axis', w: 1 }); r.dots(X.map(v => v[0]), y.map((v, i) => v - g.predict(X[i], m)), { c: '--c2', r: 2.6, ring: 1, op: 0.8 }); r.line(gx, gx.map(v => g.trees[m].predict([v])), { c: '--c7', w: 2.5 });
        st.set('f', C.big(ef[m])); st.set('v', C.big(ev[m]), m > best ? `${C.big(ev[m] - ev[best])} above its minimum` : ''); st.set('b', String(best), 'where validation RMSE is lowest');
        q.clear(); q.line(ML.range(N + 1), ef, { label: 'fit RMSE' }); q.line(ML.range(N + 1), ev, { c: '--c2', label: 'validation RMSE' }); q.vline(m, { label: 'm = ' + m, left: m > 200 }); q.marker(best, ev[best]);
        say(m === 0 ? 'No trees yet: the model is the mean of the fitting days, and the residuals are the data minus that mean.' : m <= best ? 'Each tree removes part of the remaining pattern. Fit and validation error fall together.' : '<b>Past the best point.</b> The trees are now fitting the noise of individual days: fit error keeps falling, validation error does not.');
      }
      draw();
    },
    async lr({ ctl, out }) {
      const D = await C.data('u12'), lrs = [0.01, 0.03, 0.1, 0.3, 1.0], cols = ['--c7', '--c1', '--c3', '--c2', '--c8'];
      let lr = 0.1, leaves = 31;
      C.seg(ctl, { label: 'Learning rate', options: lrs.map(v => [v, String(v)]), value: lr, on: v => { lr = v; draw(); } });
      C.seg(ctl, { label: 'Leaves per tree', options: [[7, '7'], [31, '31'], [127, '127']], value: leaves, on: v => { leaves = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, lrs.map((v, i) => ({ c: cols[i], label: 'learning rate ' + v, shape: 'ln' })));
      const p = C.plot(out, { w: 660, h: 380, x: [1, 4000], xlog: true, xt: [1, 10, 100, 1000, 4000], y: [44, 80], xl: 'trees added (log scale)', yl: 'validation RMSE, thousand dollars', tf: v => v.toFixed(1), label: 'Validation RMSE against the number of trees for five learning rates' });
      const st = C.stats(out, [['b', 'Early stopping at'], ['v', 'Validation RMSE there'], ['t', 'Test RMSE there'], ['e', 'Validation RMSE at 4,000 trees']]);
      const key = v => (v === 1 ? '1.0' : v) + '|' + leaves;
      function draw() {
        p.clear(); lrs.forEach((v, i) => { const R = D.runs[key(v)], sel = v === lr; p.line(D.iters, R.val, { c: cols[i], w: sel ? 3.2 : 1.6, op: sel ? 1 : 0.55, label: 'learning rate ' + v }); });
        const R = D.runs[key(lr)]; p.marker(R.best, R.best_val); p.text(R.best, R.best_val, `${C.big(R.best)} trees`, { dx: R.best > 800 ? -10 : 10, dy: 20, anchor: R.best > 800 ? 'end' : 'start' });
        st.set('b', C.big(R.best) + ' trees', R.best >= 4000 ? 'still improving at the limit' : ''); st.set('v', R.best_val.toFixed(1)); st.set('t', R.test.toFixed(1)); st.set('e', R.val_end.toFixed(1), R.val_end - R.best_val > 0.3 ? `+${(R.val_end - R.best_val).toFixed(1)} from overfitting` : '');
        say(lr >= 1 ? '<b>Steps too large.</b> The model overshoots, memorises quickly and never reaches a good solution.' : lr <= 0.01 ? '<b>Very small steps.</b> Still improving after 4,000 trees; it would need a larger budget to show its best.' : `With ${leaves} leaves and a learning rate of ${lr}, the validation error is lowest after <b>${C.big(R.best)}</b> trees.`);
      }
      draw();
    }
  },
  figs: {
    async stack(el) {
      const D = await C.data('u12x'), S = D.single;
      const items = [['ridge', 'Ridge regression', S.ridge, '--c1'], ['knn', 'k-NN, 10 neighbours', S.knn, '--c1'], ['forest', 'Random forest', S.forest, '--c1'], ['boosting', 'Gradient boosting', S.boosting, '--c1'],
        ['avg4', 'Average of all four', D.avg4, '--c3'], ['avg2', 'Average of forest and boosting', D.avg2, '--c3'], ['stack', 'Stacking (ridge meta-model)', D.stack, '--c3']];
      C.hbars(el, { items: items.map(([k, label, v, c]) => ({ label, v, c, text: v.toFixed(1) })), domain: [0, 75], left: 240, w: 620, rowH: 28, tf: v => String(v), xl: 'test RMSE, thousand dollars', label: 'Test error of single models and combinations' });
      C.legend(el, [{ label: 'single model', c: '--c1' }, { label: 'combination', c: '--c3' }]);
    },
    async compare(el) {
      const D = await C.data('u12');
      C.hbars(el, { items: D.compare.map(([n, v], i) => ({ label: n, v, c: i >= 2 ? '--c1' : '--mute' })), xl: 'test RMSE, thousand dollars (lower is better)', left: 240, w: 760, domain: [0, 75], fmt: v => v.toFixed(1), rowH: 30 });
    }
  },
  quiz: [
    { q: 'In gradient boosting with squared error, what is tree number m fitted to?', o: ['The original target on a bootstrap sample', 'The residuals of the model built from the first m − 1 trees', 'A random subset of the features', 'The predictions of tree m − 1'], a: 1, why: 'Each tree models what the current ensemble still gets wrong. For other losses the residual is replaced by the negative gradient of the loss, but the logic is the same.' },
    { q: 'With 31 leaves, a learning rate of 0.3 is best after 229 trees (validation RMSE 48.8) and a rate of 0.03 after 2,814 trees (46.5). Why is the slower run better?', o: ['More trees always mean a better model', 'Small steps average over many trees, so no single noisy tree shapes the model much; shrinkage acts as regularisation', 'The slower run uses larger trees', 'It is a coincidence'], a: 1, why: 'Each tree is fitted to noisy residuals. A large step commits fully to it; a small step takes a fraction and lets later trees correct the rest. The price is roughly twelve times the training time.' },
    { q: 'What happens when you keep adding trees to a random forest and to a boosted model?', o: ['Both overfit', 'Neither overfits', 'The forest levels off; the boosted model eventually overfits and needs early stopping', 'The forest overfits; the boosted model levels off'], a: 2, why: 'Forest trees are independent draws whose average converges. Boosted trees keep reducing the training error, and once the signal is used up they reduce it by fitting noise.' },
    { q: 'Which of these does not regularise a boosted model?', o: ['Lowering the learning rate', 'Limiting the number of leaves', 'Sampling rows and columns for each tree', 'Adding more trees without early stopping'], a: 3, why: 'The first three all limit how much any single tree can fit. More trees without a stopping rule do the opposite: they add capacity until the training error is zero.' }
  ]
});
