(() => {
const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const day = i => new Date(Date.UTC(2011, 0, 1 + i)), dm = i => { const d = day(i); return d.getUTCDate() + ' ' + MON[d.getUTCMonth()]; }, dmy = i => dm(i) + ' ' + day(i).getUTCFullYear();

C.unit('18', {
  labs: {
    async backtest({ ctl, out }) {
      const D = await C.data('u18'), y = D.bike.y, T = D.bt, M = T.models, n = T.origin.length, H = 28, STORM = 667;
      const LAB = { 'seasonal naive': 'Seasonal naive', '7-day mean': '7-day mean', 'boosting': 'Boosting', 'boosting + weather': 'Boosting + weather' };
      const HINT = { 'seasonal naive': 'Repeats the last observed week, four times.', '7-day mean': 'One flat line at the mean of the last seven days.', 'boosting': 'Gradient boosting on lags and the calendar. Everything it uses is known on the forecast day.', 'boosting + weather': 'The same model plus the actual weather of each forecast day. An upper bound: a real forecast would have to rely on a weather forecast.' };
      let mi = 1, oi = 24, band = true;
      C.seg(ctl, { label: 'Model', options: M.map((m, i) => [i, LAB[m]]), value: mi, on: v => { mi = v; draw(); } });
      C.slider(ctl, { label: 'Forecast made on', min: 0, max: n - 1, step: 1, value: oi, fmt: i => 'Sunday ' + dmy(T.origin[i]), on: v => { oi = v; draw(); } });
      C.check(ctl, { label: 'Show the 80% band', value: true, on: v => { band = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--ink', label: 'actual rentals', shape: 'ln' }, { c: '--c1', label: 'forecast', shape: 'ln' }, { c: '--c1', label: 'band that held 80% of the errors of the other forecasts', shape: 'sq' }]);
      const p = C.plot(out, { w: 900, h: 330, x: [-42, 28.6], y: [0, 9500], yl: 'rentals per day', xt: [-42, -28, -14, 0, 7, 14, 21, 28], xf: v => dm(T.origin[oi] + v), yf: v => C.big(v), table: false, hover: false, label: 'One 28-day forecast against the actual rentals' });
      const mae = M.map(m => T.origin.map((o, k) => ML.mean(ML.range(H, h => Math.abs(T.fc[m][k][h] - y[o + h + 1]))))), xs = ML.range(n);
      const ticks = []; T.origin.forEach((o, k) => { const mo = day(o).getUTCMonth(); if (k === 0 || day(T.origin[k - 1]).getUTCMonth() !== mo) ticks.push(k); });
      const q = C.plot(out, { w: 900, h: 210, x: [-0.8, n - 0.2], y: [0, 2600], xl: 'forecast day: 49 Sundays of 2012', yl: 'MAE over the 28 days', xt: ticks, xf: k => MON[day(T.origin[k]).getUTCMonth()], yf: v => C.big(v), yt: [0, 1000, 2000], table: false, hover: false, label: 'Mean absolute error of each of the 49 forecasts' });
      const st = C.stats(out, [['e', 'MAE of this forecast'], ['m', 'Mean MAE of all 49'], ['r', 'Against the 7-day mean'], ['c', 'Actual values inside the band']]);
      const grp = h => Math.floor(h / 7), cache = {};
      const bands = (m, skip) => { const R = [[], [], [], []]; for (let o = 0; o < n; o++) { if (o === skip) continue; for (let h = 0; h < H; h++) R[grp(h)].push(y[T.origin[o] + h + 1] / T.fc[M[m]][o][h]); } return R.map(r => [ML.quantile(r, 0.1), ML.quantile(r, 0.9)]); };
      const cover = m => { if (cache[m] == null) { let inside = 0; for (let o = 0; o < n; o++) { const b = bands(m, o); for (let h = 0; h < H; h++) { const f = T.fc[M[m]][o][h], a = y[T.origin[o] + h + 1]; if (a >= f * b[grp(h)][0] && a <= f * b[grp(h)][1]) inside++; } } cache[m] = inside / (n * H); } return cache[m]; };
      function draw() {
        const o = T.origin[oi], f = T.fc[M[mi]][oi], hs = ML.range(H, h => h + 1), past = ML.range(43, k => k - 42);
        p.domain([-42, 28.6], [0, 9500]); p.clear();
        p.rect(0, 0, 28.6, 9500, { c: '--soft', op: 0.55 });
        if (band) { const b = bands(mi, oi); p.band(hs, f.map((v, h) => v * b[grp(h)][0]), f.map((v, h) => Math.min(9500, v * b[grp(h)][1])), { c: '--c1', op: 0.16 }); }
        p.line(past, past.map(k => y[o + k]), { c: '--ink', w: 2 }); p.line([0, ...hs], [0, ...hs].map(k => y[o + k]), { c: '--ink', w: 1.5, op: 0.55 }); p.dots(hs, hs.map(k => y[o + k]), { c: '--ink', r: 2.6, ring: 1 });
        p.line(hs, f, { c: '--c1', w: 2.5 }); p.vline(0, { c: '--ink', w: 1.5, dash: true, label: 'forecast made here', left: true });
        if (STORM > o - 42 && STORM <= o + H) { p.marker(STORM - o, y[STORM], { r: 6 }); const hh = STORM - o; p.text(hh, y[STORM], '29 Oct: Hurricane Sandy, 22 rentals', { dx: hh > 18 ? -10 : hh < 4 ? 10 : 0, dy: hh > 18 || hh < 4 ? -8 : -14, anchor: hh > 18 ? 'end' : hh < 4 ? 'start' : 'middle' }); }
        q.clear(); q.bars(xs, mae[mi], { c: k => k === oi ? '--ink' : '--c1', w: 11 }); if (mi !== 1) q.dots(xs, mae[1], { c: '--mute', r: 3, hollow: true });
        q.hline(ML.mean(mae[mi]), { c: '--ink', w: 1, dash: true, label: 'mean ' + C.big(ML.mean(mae[mi])) }); if (mi !== 1) q.text(null, null, 'circles: the 7-day mean on the same forecast day', { px: q.m.l + 8, py: q.m.t + 12 });
        const rel = ML.mean(mae[mi]) / ML.mean(mae[1]);
        st.set('e', C.big(mae[mi][oi]), 'rentals per day'); st.set('m', C.big(ML.mean(mae[mi])), 'rentals per day'); st.set('r', mi === 1 ? '–' : Math.abs(rel - 1) < 0.005 ? '±0%' : (rel < 1 ? '−' : '+') + C.pct(Math.abs(rel - 1), 0), mi === 1 ? 'this is the reference' : rel < 0.98 ? 'lower error' : rel > 1.02 ? 'higher error' : 'no real difference');
        st.set('c', C.pct(cover(mi), 0), 'target: 80%');
        say(`<b>${LAB[M[mi]]}.</b> ${HINT[M[mi]]}` + (STORM > o && STORM <= o + H ? ' This window contains 29 October 2012: Hurricane Sandy closed the system, and no model without a storm warning could have foreseen it.' : ''));
      }
      draw();
    }
  },
  figs: {
    async decomp(el) {
      const A = (await C.data('u18')).air, n = A.y.length, t = ML.range(n, i => 1949 + i / 12), cap = el.querySelector('figcaption'), box = C.$('div'); el.insertBefore(box, cap);
      const mk = (title, ys, yr, o = {}) => { const p = C.plot(box, Object.assign({ w: 900, h: o.h || 150, m: { l: 58, r: 16, t: 22, b: o.last ? 34 : 14 }, x: [1949, 1961], y: yr, xt: [1949, 1951, 1953, 1955, 1957, 1959, 1961], xf: o.last ? (v => String(v)) : (() => ''), table: false, hover: false, label: title }, o.opt || {})); p.text(null, null, title, { px: p.m.l, py: 13, cls: 'ttl' }); if (o.ref != null) p.hline(o.ref, { c: '--axis', w: 1.5 }); p.line(t, ys, { c: o.c || '--c1', w: 2 }); return p; };
      mk('Observed: passengers per month, thousands', A.y, [0, 650], { c: '--ink', opt: { yt: [0, 200, 400, 600] } });
      mk('Trend: centred 12-month moving average', A.trend, [0, 650], { opt: { yt: [0, 200, 400, 600] } });
      mk('Seasonal factor: the same twelve values every year', t.map((_, i) => A.seasonal[i % 12]), [0.7, 1.3], { ref: 1, opt: { yt: [0.8, 1, 1.2] } });
      mk('Remainder: observed ÷ (trend × seasonal factor)', A.resid, [0.7, 1.3], { ref: 1, last: true, h: 170, opt: { yt: [0.8, 1, 1.2] } });
    },
    async air(el) {
      const A = (await C.data('u18')).air, n = A.y.length, t = ML.range(n, i => 1949 + (i + 0.5) / 12), s = 72, k = Object.keys(A.fc), tf = t.slice(A.ntrain), cols = ['--c2', '--c1', '--c3'], short = ['seasonal naive', 'Holt-Winters', 'boosting on time index and month'];
      C.legend(el, [{ c: '--ink', label: 'actual', shape: 'ln' }, ...k.map((name, i) => ({ c: cols[i], label: `${short[i]}: MAPE ${C.pct(A.met[name].mape, 1)}`, shape: 'ln' }))]);
      const p = C.plot(el, { w: 900, h: 340, x: [1955, 1961], y: [200, 660], xl: '', yl: 'passengers per month, thousands', xt: [1955, 1956, 1957, 1958, 1959, 1960, 1961], xf: v => String(v), tf: v => String(Math.round(v)), label: 'Airline passengers: three forecasts for 1959 and 1960' });
      p.rect(1959, 200, 1961, 660, { c: '--soft', op: 0.55 }); p.vline(1959, { c: '--ink', w: 1.5, dash: true, label: 'forecasts start here' });
      p.line(t.slice(s), A.y.slice(s), { c: '--ink', w: 2, label: 'actual' }); k.forEach((name, i) => p.line(tf, A.fc[name], { c: cols[i], w: 2.2, label: short[i], dash: i === 2 }));
    },
    async horizon(el) {
      const T = (await C.data('u18')).bt, hs = ML.range(28, h => h + 1), cols = { 'seasonal naive': '--c3', '7-day mean': '--c2', 'boosting': '--c1', 'boosting + weather': '--c5' }, names = { 'seasonal naive': 'seasonal naive', '7-day mean': '7-day mean', 'boosting': 'boosting on lags and calendar', 'boosting + weather': 'boosting + weather of the target day (upper bound)' };
      C.legend(el, T.models.map(m => ({ c: cols[m], label: `${names[m]}: ${C.big(T.mae[m])}`, shape: 'ln' })));
      const p = C.plot(el, { w: 900, h: 340, x: [0.5, 28.5], y: [0, 1700], xl: 'horizon: days after the forecast day (a Sunday)', yl: 'mean absolute error, rentals per day', xt: [1, 7, 14, 21, 28], yf: v => C.big(v), tf: v => C.big(v), label: 'Mean absolute error by forecast horizon' });
      for (const wk of [0, 1, 2, 3]) p.rect(wk * 7 + 5.5, 0, wk * 7 + 7.5, 1700, { c: '--soft', op: 0.6 });
      p.text(6.5, 1700, 'weekends', { dy: 14, anchor: 'middle' });
      T.models.forEach(m => p.line(hs, T.mae_h[m], { c: cols[m], w: m === 'boosting' || m === 'boosting + weather' ? 2.5 : 2, label: names[m], f: v => C.big(v) }));
    },
    async shuffle(el) {
      const D = await C.data('u18'), S = D.shuffle, B = D.bt.mae;
      C.legend(el, [{ c: '--c2', label: 'shuffled 5-fold cross-validation', shape: 'sq' }, { c: '--c1', label: 'rolling-origin backtest', shape: 'sq' }]);
      C.hbars(el, { items: [{ label: 'boosting on lags and calendar', v: S['boosting'], c: '--c2' }, { label: '', v: B['boosting'], c: '--c1' }, { label: 'boosting + weather of the target day', v: S['boosting + weather'], c: '--c2' }, { label: '', v: B['boosting + weather'], c: '--c1' }], xl: 'mean absolute error on the same 1,372 forecasts, rentals per day', left: 270, w: 860, fmt: v => C.big(v), rowH: 30 });
    }
  },
  quiz: [
    { q: 'You build a demand model with lag features and evaluate it with shuffled 5-fold cross-validation. Why is the score too good?', o: ['Shuffling reduces the training set', 'Training folds contain days after the test days, and neighbouring rows share lags and targets, so the model is tested on days it has effectively seen', 'Cross-validation cannot be used for regression', 'Lag features are always leaky'], a: 1, why: 'A forecast has to be made with past data only. In a random split, the rows around every test day are in the training set. In the lab data the shuffled estimate for the weather model was 582 where the backtest measured 717. Use a rolling origin.' },
    { q: 'Gradient boosting trained on (time index, month) forecasts a growing series two years ahead and ends level with the seasonal naive forecast. What is the main reason?', o: ['Boosting needs more trees', 'Trees cannot predict values outside the range of the training targets, so beyond the training period they repeat the last level', 'The month should be one-hot encoded', 'Two years are too short a horizon'], a: 1, why: 'Every tree prediction is an average of training targets. A time index beyond the training range falls into the last leaf. Forecast a ratio or a difference to a recent level, or use a model with an explicit trend such as exponential smoothing.' },
    { q: 'In the bike backtest, boosting on lags and calendar ties with the 7-day mean, while the same model with the weather of the target day is 29% better. What follows for a production forecast?', o: ['Use the weather model; its error will be 717', 'Weather is useless because it is unknown in advance', 'The gain is an upper bound; the real gain depends on the quality of the weather forecast at each horizon, and has to be backtested with forecasts as they were available', 'Drop the baselines'], a: 2, why: 'Features must be known when the forecast is made. With actual weather the model shows what the driver is worth at best. In production it receives a weather forecast, accurate for a few days and close to seasonal normals beyond. Backtest with archived forecasts, not with what happened.' },
    { q: 'One day in the test period has 22 rentals instead of the usual 5,000. Which measure is distorted most?', o: ['MAE', 'Bias', 'MAPE, because every error for that day is divided by 22', 'MASE'], a: 2, why: 'A forecast of 5,000 for an actual of 22 is an absolute percentage error of more than 22,000%. In the lab data four such forecasts raise the MAPE of the 7-day mean from 24% to 114%, while the MAE moves from 988 to 1,005. Prefer MAE or MASE when values can be near zero.' }
  ]
});
})();
