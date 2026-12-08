(function () {
const prep = async () => { const B = await C.data('bike'), all = ML.range(B.year.length).filter(i => B.year[i] === 2012), T = i => (B.temp[i] - 15) / 25; return { B, all, T, y: i => B.rentals[i], sample(seed) { if (!seed) return B.u04_train.slice(); const rnd = ML.rng(seed * 104729), rest = all.filter(i => !B.u04_ext.includes(i)), pm = ML.perm(rest.length, rnd); return [...B.u04_ext, ...pm.slice(0, 28).map(j => rest[j])]; } }; };
const lamFmt = v => v <= 1.01e-6 ? 'none (10⁻⁶)' : v >= 1 ? String(+v.toPrecision(2)) : v.toExponential(0).replace('e-', '·10⁻').replace(/^1·/, '').replace(/⁻(\d)/, (m, d) => '⁻' + '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
const rmse = (m, idx, P) => Math.sqrt(ML.mean(idx.map(i => (P.y(i) - m.predict(P.T(i))) ** 2)));
C.unit('04', {
  labs: {
    async poly({ ctl, out }) {
      const P = await prep(), { B, all } = P; let seed = 0, tr = P.sample(0);
      const sD = C.slider(ctl, { label: 'Polynomial degree', min: 1, max: 12, step: 1, value: 3, on: draw }), sL = C.slider(ctl, { label: 'Ridge penalty α', min: -6, max: 2, step: 0.5, value: 1e-6, log: true, fmt: lamFmt, on: draw });
      C.button(ctl, { label: 'New training sample', on: () => { seed++; tr = P.sample(seed); draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: '30 training days' }, { c: '--mute', label: '336 test days', shape: 'ho' }, { c: '--ink', label: 'fitted curve', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 340, x: [-6, 34], y: [0, 9200], xl: 'mean temperature of the day, °C', yl: 'rentals per day', yf: v => C.big(v), table: false, label: 'Bike rentals against temperature with a polynomial fit' });
      const st = C.stats(out, [['tr', 'Training RMSE'], ['te', 'Test RMSE'], ['w', 'Largest |coefficient|']]);
      C.legend(out, [{ c: '--c1', label: 'training RMSE', shape: 'ln' }, { c: '--c2', label: 'test RMSE', shape: 'ln' }]);
      const q = C.plot(out, { w: 660, h: 220, m: { l: 66 }, x: [1, 12], xt: ML.range(12, i => i + 1), y: [400, 20000], ylog: true, yf: v => C.big(v), xl: 'polynomial degree, at the current penalty', yl: 'RMSE (log scale)', tf: v => C.big(v), label: 'Training and test RMSE against polynomial degree' });
      const xs = ML.lin(-5.3, 32.6, 220);
      function draw() {
        const d = sD.value, lam = sL.value <= 1.01e-6 ? 1e-6 : sL.value, te = all.filter(i => !tr.includes(i)), fit = dd => ML.polyRidge(tr.map(P.T), tr.map(P.y), dd, lam), m = fit(d);
        p.clear(); p.dots(te.map(i => B.temp[i]), te.map(P.y), { c: '--mute', hollow: true, r: 2.4, op: 0.55 }); p.dots(tr.map(i => B.temp[i]), tr.map(P.y), { r: 4.5, tip: k => `<b>${C.big(P.y(tr[k]))}</b> rentals at ${B.temp[tr[k]]} °C<br>${B.date[tr[k]]}` });
        p.line(xs, xs.map(v => m.predict((v - 15) / 25)), { c: '--ink', w: 2.5 });
        const a = rmse(m, tr, P), b = rmse(m, te, P), fits = ML.range(12, i => fit(i + 1)), dg = ML.range(12, i => i + 1), eTr = fits.map(f => rmse(f, tr, P)), eTe = fits.map(f => rmse(f, te, P)), bestD = ML.argmax(eTe.map(v => -v)) + 1;
        st.set('tr', C.big(a)); st.set('te', C.big(b), 'lowest at this penalty: ' + C.big(Math.min(...eTe)) + ' (degree ' + bestD + ')'); st.set('w', C.big(Math.max(...m.w.map(Math.abs))), 'on standardised powers');
        q.domain(null, [400, Math.min(20000, Math.max(3000, Math.max(...eTe) * 1.25))]); q.clear(); q.line(dg, eTr.map(v => Math.max(v, 400)), { label: 'training RMSE' }); q.line(dg, eTe.map(v => Math.min(v, 20000)), { c: '--c2', label: 'test RMSE' }); q.vline(d, { label: 'degree ' + d, left: d > 8 });
        say(d === bestD ? 'This degree has the <b>lowest test error</b> for the current penalty and sample.' : d < bestD ? '<b>Too rigid.</b> Training and test error are both above what a higher degree reaches.' : `<b>Too flexible</b> for 30 days: training error keeps falling, test error is ${C.big(b - Math.min(...eTe))} above its minimum.`);
      }
      draw();
    },
    async bv({ ctl, out }) {
      const P = await prep(), { B, all } = P, N = 40, samples = ML.range(N, s => P.sample(s + 1)), tAll = all.map(P.T), yAll = all.map(P.y);
      const ref = ML.polyRidge(tAll, yAll, 5, 0), fref = tAll.map(ref.predict), noise = Math.sqrt(ML.mean(yAll.map((v, i) => (v - fref[i]) ** 2)));
      const sD = C.slider(ctl, { label: 'Polynomial degree', min: 1, max: 12, step: 1, value: 1, on: draw }), sL = C.slider(ctl, { label: 'Ridge penalty α', min: -6, max: 2, step: 0.5, value: 1e-6, log: true, fmt: lamFmt, on: () => { cache = null; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: '40 fits to different samples', shape: 'ln' }, { c: '--c2', label: 'average of the fits', shape: 'ln' }, { c: '--ink', label: 'reference curve', shape: 'da' }]);
      const p = C.plot(out, { w: 660, h: 320, x: [-6, 34], y: [0, 9200], xl: 'mean temperature of the day, °C', yl: 'rentals per day', yf: v => C.big(v), table: false, hover: false, label: 'Forty polynomial fits to resampled training sets' });
      const st = C.stats(out, [['b', 'Bias'], ['v', 'Spread of the fits (sd)'], ['n', 'Noise (sd)'], ['e', 'Expected test RMSE']]);
      C.legend(out, [{ c: '--c1', label: 'bias', shape: 'ln' }, { c: '--c2', label: 'spread (square root of variance)', shape: 'ln' }, { c: '--ink', label: 'expected test RMSE', shape: 'ln' }]);
      const q = C.plot(out, { w: 660, h: 220, m: { l: 66 }, x: [1, 12], xt: ML.range(12, i => i + 1), y: [30, 20000], ylog: true, yt: [100, 1000, 10000], yf: v => C.big(v), xl: 'polynomial degree, at the current penalty', yl: 'rentals (log scale)', tf: v => C.big(v), label: 'Bias, spread and expected error against degree' });
      const xs = ML.lin(-5.3, 32.6, 160), ts = xs.map(v => (v - 15) / 25); let cache = null;
      const decomp = (d, lam) => { const fits = samples.map(tr => ML.polyRidge(tr.map(P.T), tr.map(P.y), d, lam)), pred = fits.map(f => tAll.map(f.predict)); let b2 = 0, v = 0; for (let k = 0; k < tAll.length; k++) { let mu = 0; for (let s = 0; s < N; s++) mu += pred[s][k]; mu /= N; let va = 0; for (let s = 0; s < N; s++) va += (pred[s][k] - mu) ** 2; b2 += (mu - fref[k]) ** 2; v += va / N; } const n = tAll.length; return { fits, bias: Math.sqrt(Math.max(b2 / n - v / n / (N - 1), 0)), sd: Math.sqrt(v / n) }; }; // bias² is corrected for the sampling noise of an average of N fits
      function draw() {
        const d = sD.value, lam = sL.value <= 1.01e-6 ? 1e-6 : sL.value; if (!cache) cache = ML.range(12, i => decomp(i + 1, lam));
        const c = cache[d - 1], tot = e => Math.sqrt(e.bias ** 2 + e.sd ** 2 + noise ** 2), dg = ML.range(12, i => i + 1);
        p.clear(); const mean = ts.map(() => 0); for (const f of c.fits) { const ys = ts.map(f.predict); ys.forEach((v, i) => { mean[i] += v / N; }); p.line(xs, ys, { w: 1, op: 0.3 }); }
        p.line(xs, mean, { c: '--c2', w: 2.8 }); p.line(xs, ts.map(ref.predict), { c: '--ink', w: 2, dash: true });
        st.set('b', C.big(c.bias)); st.set('v', C.big(c.sd)); st.set('n', C.big(noise), 'same for every model'); st.set('e', C.big(tot(c)), '√(bias² + variance + noise²)');
        q.clear(); q.line(dg, cache.map(e => Math.max(e.bias, 30)), { label: 'bias' }); q.line(dg, cache.map(e => Math.min(e.sd, 20000)), { c: '--c2', label: 'spread' }); q.line(dg, cache.map(e => Math.min(tot(e), 20000)), { c: '--ink', w: 2.5, label: 'expected test RMSE' }); q.vline(d, { label: 'degree ' + d, left: d > 8 });
        const best = ML.argmax(cache.map(e => -tot(e))) + 1;
        say(`The noise of ${C.big(noise)} rentals is the floor. Bias and spread add to it; their sum is smallest at <b>degree ${best}</b> for this penalty.`);
      }
      draw();
    },
    async paths({ ctl, out }) {
      const D = await C.data('u04'), short = { age: 'age', sex: 'sex', bmi: 'BMI', bp: 'blood pressure', s1: 's1', s2: 's2', s3: 's3', s4: 's4', s5: 's5', s6: 's6' }, hi = { bmi: '--c1', s5: '--c2', bp: '--c3', s1: '--c5' };
      let kind = 'lasso', pos = { ridge: D.ridge.best, lasso: D.lasso.best };
      C.seg(ctl, { label: 'Penalty', options: [['lasso', 'Lasso'], ['ridge', 'Ridge']], value: kind, on: v => { kind = v; sl.set(pos[kind]); draw(); } });
      const sl = C.slider(ctl, { label: 'Penalty α', min: 0, max: 50, step: 1, value: pos[kind], fmt: i => String(+D[kind].alpha[i].toPrecision(3)), on: v => { pos[kind] = v; draw(); } });
      C.button(ctl, { label: 'Lowest CV error', on: () => { pos[kind] = D[kind].best; sl.set(pos[kind]); draw(); } }); C.button(ctl, { label: 'One-standard-error rule', on: () => { pos[kind] = D[kind].one_se; sl.set(pos[kind]); draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [...Object.keys(hi).map(k => ({ c: hi[k], label: short[k], shape: 'ln' })), { c: '--mute', label: 'the other six features', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 300, x: [0.03, 50], xlog: true, y: [-45, 42], xl: 'penalty α (log scale)', yl: 'standardised coefficient', tf: v => v.toFixed(1), label: 'Coefficient paths against the penalty' });
      const st = C.stats(out, [['k', 'Non-zero coefficients'], ['e', 'CV RMSE'], ['s', 'Sum of |coefficients|']]);
      const q = C.plot(out, { w: 660, h: 200, x: [0.03, 50], xlog: true, y: [52, 80], xl: 'penalty α (log scale)', yl: '10-fold CV RMSE', tf: v => v.toFixed(1), label: 'Cross-validated RMSE against the penalty' });
      function draw() {
        const K = D[kind], al = K.alpha, i = pos[kind], dom = [al[0], al[al.length - 1]], rm = K.mse.map(Math.sqrt);
        p.domain(dom); q.domain(dom); p.clear(); q.clear(); p.hline(0, { c: '--axis', w: 1 });
        D.cols.forEach((c, j) => { if (!hi[c]) p.line(al, K.coef.map(r => r[j]), { c: '--mute', w: 1.3, op: 0.75, label: short[c] }); }); D.cols.forEach((c, j) => { if (hi[c]) p.line(al, K.coef.map(r => r[j]), { c: hi[c], w: 2.2, label: short[c] }); });
        p.vline(al[i], { label: 'α = ' + +al[i].toPrecision(3), left: i > 30 });
        q.band(al, K.mse.map((v, k) => Math.sqrt(Math.max(v - K.se[k], 0))), K.mse.map((v, k) => Math.sqrt(v + K.se[k]))); q.line(al, rm, { label: 'CV RMSE' });
        q.vline(al[K.best], { c: '--mute', dash: true, label: 'lowest', left: true }); q.vline(al[K.one_se], { c: '--mute', dash: true, label: 'one-SE rule' }); q.marker(al[i], rm[i]);
        const w = K.coef[i], nz = w.filter(v => v !== 0).length;
        st.set('k', nz + ' of 10', nz < 10 ? 'dropped: ' + D.cols.filter((c, j) => w[j] === 0).join(', ') : ''); st.set('e', rm[i].toFixed(1), 'lowest: ' + rm[K.best].toFixed(1)); st.set('s', C.big(ML.sum(w.map(Math.abs))));
        say(kind === 'lasso' ? 'Lasso paths hit zero and stay there: the model gets shorter as α grows.' : 'Ridge paths approach zero together and never reach it: all ten features stay in the model at every α.');
      }
      draw();
    }
  },
  figs: {
    geom(el) {
      const grid = C.$('div', { class: 'two' }); el.insertBefore(grid, el.querySelector('figcaption'));
      const ws = [2.0, 0.5], A = [[1, 0.3], [0.3, 1.2]], Ai = ML.inv(A), Q = w => { const a = w[0] - ws[0], b = w[1] - ws[1]; return A[0][0] * a * a + 2 * A[0][1] * a * b + A[1][1] * b * b; };
      for (const kind of ['ridge', 'lasso']) {
        const box = C.$('div'); grid.append(box);
        const p = C.plot(box, { w: 430, h: 400, m: { l: 44, r: 10, t: 10, b: 44 }, x: [-1.5, 2.9], y: [-1.75, 2.2], xl: 'coefficient w₁', yl: 'coefficient w₂', table: false, grid: false, hover: false, label: kind + ' constraint region and error contours' });
        const pts = ML.range(721, i => { const a = i / 720 * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a), r = kind === 'ridge' ? 1 : 1 / (Math.abs(c) + Math.abs(s)); return [r * c, r * s]; });
        let best = pts[0]; for (const q of pts) if (Q(q) < Q(best)) best = q; if (Math.abs(best[1]) < 0.01) best = [best[0], 0];
        p.seg(-1.5, 0, 2.9, 0, { c: '--axis', w: 1 }); p.seg(0, -1.75, 0, 2.2, { c: '--axis', w: 1 });
        p.poly(pts, { close: true, fill: '--c1', fop: 0.22, c: '--c1', w: 2 });
        const k0 = Math.sqrt(Q(best)); [1.45, 1, 0.6, 0.25].forEach(f => p.ellipse(ws, Ai, k0 * f, { c: '--ink', w: f === 1 ? 2 : 1, op: f === 1 ? 1 : 0.45 }));
        p.dots([ws[0]], [ws[1]], { c: '--ink', r: 4.5 }); p.text(ws[0], ws[1], 'least squares', { dx: 9, dy: -8 });
        p.marker(best[0], best[1]); p.text(best[0], best[1], `${kind}: w = (${best[0].toFixed(2)}, ${best[1] === 0 ? '0' : best[1].toFixed(2)})`, { dx: -6, dy: 26, anchor: 'middle' });
        p.text(-1.42, 2.0, kind === 'ridge' ? 'ridge budget: w₁² + w₂² ≤ 1' : 'lasso budget: |w₁| + |w₂| ≤ 1');
      }
    }
  },
  quiz: [
    { q: 'Raising the degree from 6 to 12 lowers the training error and raises the test error. Which component of the error grew?', o: ['Bias', 'Variance', 'Noise', 'All three equally'], a: 1, why: 'A more flexible model can represent the true curve at least as well, so bias does not rise. What rises is the dependence of the fit on the particular 30 days it saw, which is variance.' },
    { q: 'You double the number of training rows and refit the same model. Which part of the expected error shrinks?', o: ['Bias', 'Variance', 'Noise', 'None'], a: 1, why: 'More rows make the fit less dependent on any one of them. The family of functions is unchanged, so its bias is unchanged, and noise is a property of the data. A model that is bias-limited does not improve with more data.' },
    { q: 'Why must features be standardised before ridge or lasso?', o: ['The solver would not converge otherwise', 'The penalty acts on coefficient size, and coefficient size depends on the unit of the feature', 'Standardising removes collinearity', 'It makes the intercept zero'], a: 1, why: 'Measure a feature in metres instead of millimetres and its coefficient becomes 1,000 times larger, so it is penalised a million times more under ridge. Standardising gives every feature the same exchange rate between coefficient and effect.' },
    { q: 'Lasso has its lowest CV error with eight features; the one-standard-error rule picks a penalty that leaves five. Why can the five-feature model be the better choice?', o: ['It has lower training error', 'Its CV error differs from the minimum by less than the fold-to-fold noise, and it is simpler', 'Cross-validation is biased towards large models', 'Because five is closer to the square root of n'], a: 1, why: 'The CV curve is itself an estimate with an error bar. Any penalty whose error lies within one standard error of the minimum is statistically indistinguishable from the best, and among those the most regularised model is the simplest to explain and maintain.' }
  ]
});
})();
