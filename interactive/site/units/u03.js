C.unit('03', {
  labs: {
    async fit({ ctl, out }) {
      const D = await C.data('diabetes'), tr = ML.range(D.y.length).filter(i => !D.test[i]), x = tr.map(i => D.X[i][2]), y = tr.map(i => D.y[i]), n = x.length, mx = ML.mean(x), my = ML.mean(y);
      const ols = ML.ridge(x.map(v => [v]), y, 0), sst = ML.sum(y.map(v => (v - my) ** 2));
      const met = (lev, sl) => { let se = 0, ae = 0; for (let i = 0; i < n; i++) { const e = y[i] - lev - sl * (x[i] - mx); se += e * e; ae += Math.abs(e); } return { rmse: Math.sqrt(se / n), mae: ae / n, r2: 1 - se / sst }; };
      const best = met(my, ols.w[0]);
      const sLev = C.slider(ctl, { label: 'Level at average BMI', min: 90, max: 220, step: 1, value: 118, on: draw }), sSl = C.slider(ctl, { label: 'Slope, points per BMI unit', min: 0, max: 20, step: 0.1, value: 3, fmt: v => v.toFixed(1), on: draw });
      C.button(ctl, { label: 'Jump to least squares', pri: true, on: () => { sLev.set(Math.round(my)); sSl.set(Math.round(ols.w[0] * 10) / 10); draw(); } });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 340, x: [17, 43], y: [0, 360], xl: 'body-mass index, kg/m²', yl: 'disease progression', table: false, label: 'Progression against BMI with the current line and its residuals' });
      const st = C.stats(out, [['rmse', 'RMSE'], ['mae', 'MAE'], ['r2', 'R²']]);
      const q = C.plot(out, { w: 660, h: 190, x: [0, 20], y: [60, 110], yt: [60, 80, 100], xl: 'slope (at the current level)', yl: 'RMSE', hover: false, table: false, label: 'RMSE as a function of the slope' });
      const sl = ML.lin(0, 20, 81);
      function draw() {
        const lev = sLev.value, s = sSl.value, m = met(lev, s), f = v => lev + s * (v - mx);
        p.clear(); for (let i = 0; i < n; i++) p.seg(x[i], y[i], x[i], f(x[i]), { c: '--c2', w: 1, op: 0.45 });
        p.dots(x, y, { r: 3, ring: 1, tip: i => `BMI <b>${x[i]}</b>, progression <b>${y[i]}</b><br>residual ${(y[i] - f(x[i])).toFixed(0)}` }); p.line([17, 43], [f(17), f(43)], { c: '--ink', w: 2.5 });
        st.set('rmse', m.rmse.toFixed(1), 'least squares: ' + best.rmse.toFixed(1)); st.set('mae', m.mae.toFixed(1)); st.set('r2', m.r2.toFixed(3), 'least squares: ' + best.r2.toFixed(3));
        q.clear(); q.line(sl, sl.map(v => met(lev, v).rmse), { c: '--c2' }); q.marker(s, Math.min(m.rmse, 110));
        say(m.rmse - best.rmse < 0.05 ? `<b>At the minimum.</b> progression ≈ ${my.toFixed(0)} + ${ols.w[0].toFixed(2)} × (BMI − ${mx.toFixed(1)}).` : `RMSE is <b>${(m.rmse - best.rmse).toFixed(1)}</b> above the least-squares minimum.`);
      }
      draw();
    },
    async metrics({ ctl, out }) {
      const D = await C.data('diabetes'), all = ML.range(D.y.length), tr = all.filter(i => !D.test[i]), te = all.filter(i => D.test[i]);
      const sets = { bmi: [2], three: [2, 3, 8], all: ML.range(10) }, fits = {}; for (const k in sets) fits[k] = ML.ridge(tr.map(i => sets[k].map(j => D.X[i][j])), tr.map(i => D.y[i]), 0);
      let which = 'all';
      C.seg(ctl, { label: 'Model', options: [['bmi', 'BMI only'], ['three', 'BMI, BP, s5'], ['all', 'All ten']], value: which, on: v => { which = v; draw(); } });
      const sE = C.slider(ctl, { label: 'Recording error on one patient', min: 0, max: 400, step: 10, value: 0, fmt: v => '+' + v, on: draw, hint: 'simulated; added to the marked patient' });
      const p = C.plot(out, { w: 660, h: 380, x: [20, 320], y: [0, 760], xl: 'predicted progression', yl: 'measured progression', table: false, label: 'Measured against predicted progression for the test patients' });
      const st = C.stats(out, [['mae', 'MAE'], ['rmse', 'RMSE'], ['med', 'Median AE'], ['r2', 'R²']]);
      const calc = (pred, yt) => { const e = pred.map((v, i) => yt[i] - v), my = ML.mean(yt); return { mae: ML.mean(e.map(Math.abs)), rmse: Math.sqrt(ML.mean(e.map(v => v * v))), med: ML.quantile(e.map(Math.abs), 0.5), r2: 1 - ML.sum(e.map(v => v * v)) / ML.sum(yt.map(v => (v - my) ** 2)) }; };
      function draw() {
        const f = fits[which], pred = te.map(i => f.predict(sets[which].map(j => D.X[i][j]))), y0 = te.map(i => D.y[i]), bi = te.indexOf(D.bad), y1 = y0.map((v, i) => i === bi ? v + sE.value : v), a = calc(pred, y0), b = calc(pred, y1);
        p.domain(null, [0, Math.max(360, Math.ceil((y1[bi] + 30) / 100) * 100)]); p.clear(); p.line([20, 320], [20, 320], { c: '--mute', w: 1.5, dash: true });
        p.dots(pred, y1, { r: 4, tip: i => `predicted <b>${pred[i].toFixed(0)}</b>, measured <b>${y1[i]}</b>` }); p.marker(pred[bi], y1[bi]); p.text(pred[bi], y1[bi], sE.value ? 'value with error' : 'patient that receives the error', { dx: 12, dy: 4 }); p.text(300, 300, 'perfect prediction', { anchor: 'end', dy: 16, cls: '' });
        const d = (k, dig) => sE.value ? `clean: ${a[k].toFixed(dig)}, change ${(b[k] - a[k] >= 0 ? '+' : '') + (b[k] - a[k]).toFixed(dig)}` : '';
        st.set('mae', b.mae.toFixed(1), d('mae', 1)); st.set('rmse', b.rmse.toFixed(1), d('rmse', 1)); st.set('med', b.med.toFixed(1), d('med', 1)); st.set('r2', b.r2.toFixed(3), d('r2', 3));
      }
      draw();
    }
  },
  figs: {
    async coef(el) {
      const D = await C.data('diabetes'), o = ML.range(10).sort((a, b) => Math.abs(D.coef[b]) - Math.abs(D.coef[a]));
      C.hbars(el, { items: o.map(j => ({ label: D.names[j], v: D.coef[j], lo: D.lo[j], hi: D.hi[j], c: [4, 5].includes(j) ? '--c2' : '--c1' })), xl: 'change in progression per standard deviation of the feature', left: 170, w: 720, domain: [-75, 62], fmt: v => (v > 0 ? '+' : '−') + Math.abs(v).toFixed(1) });
      C.legend(el, [{ c: '--c1', label: 'coefficient', shape: 'sq' }, { c: '--c2', label: 'the correlated pair s1, s2', shape: 'sq' }, { c: '--ink', label: '95% bootstrap interval', shape: 'ln' }]);
    },
    async resid(el) {
      const D = await C.data('diabetes'), tr = ML.range(D.y.length).filter(i => !D.test[i]), f = ML.ridge(tr.map(i => D.X[i]), tr.map(i => D.y[i]), 0), pred = tr.map(i => f.predict(D.X[i])), res = tr.map((i, k) => D.y[i] - pred[k]);
      const p = C.plot(el, { w: 720, h: 300, x: [20, 320], y: [-180, 180], xl: 'predicted progression', yl: 'residual = measured − predicted', label: 'Residuals against predicted values' });
      p.hline(0, { c: '--ink', w: 1.5 }); p.dots(pred, res, { r: 3, ring: 1, op: 0.85, tip: i => `predicted <b>${pred[i].toFixed(0)}</b>, residual <b>${res[i].toFixed(0)}</b>` });
      const bins = [[20, 100], [100, 150], [150, 200], [200, 320]]; for (const [a, b] of bins) { const r = res.filter((v, i) => pred[i] >= a && pred[i] < b), s = ML.sd(r); p.seg((a + b) / 2, -s, (a + b) / 2, s, { c: '--c2', w: 4 }); p.text((a + b) / 2, s, 'sd ' + s.toFixed(0), { anchor: 'middle', dy: -7 }); }
    }
  },
  quiz: [
    { q: 'You may predict one constant for every patient. Which constant gives the lowest MAE?', o: ['The mean of the training targets', 'The median of the training targets', 'The mode', 'Zero'], a: 1, why: 'Absolute error is minimised by the median, squared error by the mean. This is why MAE-trained models estimate a conditional median and least squares a conditional mean; for skewed targets the two differ noticeably.' },
    { q: 'A model has R² = −0.2 on the test set. What does that mean?', o: ['R² cannot be negative, so there is a bug', 'The model explains 20% of the variance', 'On these rows the model is worse than predicting the mean', 'The features are negatively correlated with the target'], a: 2, why: 'R² compares the model\'s squared error with that of the mean. Out of sample nothing keeps it above zero: an overfitted or mis-specified model can lose to the constant, as the mean baseline in the code (R² = −0.001) nearly does by construction.' },
    { q: 's1 and s2 are correlated at 0.89, have coefficients of opposite sign, and both bootstrap intervals include zero. What may you conclude?', o: ['s1 reduces disease progression', 'Neither feature is related to the target', 'Predictions are usable, but the two coefficients cannot be interpreted individually', 'The model must be discarded'], a: 2, why: 'Collinear features can exchange weight freely while their combined contribution stays the same. Predictions are stable; the split between the two coefficients is not.' },
    { q: 'One test value is wrong by +300. Which metric of the ten-feature model changed most in the code output?', o: ['MAE (46.2 to 49.5)', 'RMSE (58.5 to 70.7)', 'Median absolute error (unchanged)', 'All changed equally'], a: 1, why: 'RMSE squares each error, so a single residual of about 300 contributes as much as dozens of typical ones. MAE adds it once, and the median ignores it.' }
  ]
});
