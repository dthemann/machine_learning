C.unit('23', {
  labs: {
    async offer({ ctl, out }) {
      const D = await C.data('u23'), p = D.p, y = Array.from(D.y, Number), m = D.monthly, N = p.length, rnd = ML.perm(N, ML.rng(7));
      let cost = 50, succ = 0.3, months = 12, budget = N;
      C.slider(ctl, { label: 'Cost of one offer', min: 10, max: 150, step: 5, value: cost, on: v => { cost = v; draw(); } });
      C.slider(ctl, { label: 'Share of leavers an offer keeps', min: 0.05, max: 0.6, step: 0.05, value: succ, fmt: v => Math.round(v * 100) + '%', on: v => { succ = v; draw(); } });
      C.seg(ctl, { label: 'Value of a kept customer', options: [[6, '6 months'], [12, '12 months'], [24, '24 months']], value: months, on: v => { months = +v; draw(); }, hint: 'of the current monthly charge' });
      C.slider(ctl, { label: 'Budget: at most this many offers', min: 0, max: Math.ceil(N / 10) * 10, step: 10, value: Math.ceil(N / 10) * 10, fmt: v => v >= N ? 'no limit' : C.big(v), on: v => { budget = Math.min(v, N); draw(); } });
      const say = C.msg(ctl), st = C.stats(ctl, [['k', 'Offers'], ['pr', 'Profit on the test customers'], ['reach', 'Leavers who get an offer']]);
      const pl = C.plot(out, { w: 660, h: 380, x: [0, N], y: [-60, 100], xf: v => C.big(v), yf: v => C.big(v), xl: 'number of offers, best-ranked customers first', yl: 'profit, thousands', label: 'Campaign profit by number of offers' });
      C.legend(out, [{ label: 'ranked by expected value', c: '--c1' }, { label: 'ranked by churn probability', c: '--c3' }, { label: 'random order', c: '--mute', shape: 'da' }]);
      const curve = order => { const ys = [0]; let s = 0; for (let j = 0; j < N; j++) { const i = order[j]; s += y[i] * succ * months * m[i] - cost; ys.push(s / 1000); } return ys; };
      const xs = Array.from({ length: N + 1 }, (_, j) => j), step = 5, thin = a => a.filter((v, j) => j % step === 0 || j === N);
      function draw() {
        const ev = p.map((q, i) => q * succ * months * m[i] - cost), byEV = [...ev.keys()].sort((a, b) => ev[b] - ev[a]), byP = [...p.keys()].sort((a, b) => p[b] - p[a]);
        const cEV = curve(byEV), cP = curve(byP), cR = curve(rnd), pos = ev.filter(v => v > 0).length, k = Math.min(pos, budget);
        const lo = Math.min(...cEV, ...cP, ...cR), hi = Math.max(...cEV, ...cP, 1);
        pl.domain(null, [Math.floor(lo / 20) * 20, Math.ceil(hi * 1.15 / 10) * 10]); pl.clear(); pl.hline(0, { c: '--axis', w: 1 });
        pl.line(thin(xs), thin(cR), { label: 'random order', c: '--mute', dash: true }); pl.line(thin(xs), thin(cP), { label: 'by churn probability', c: '--c3' }); pl.line(thin(xs), thin(cEV), { label: 'by expected value', c: '--c1' });
        if (budget < N) pl.vline(budget, { c: '--mute', dash: true, w: 1, label: 'budget' });
        pl.marker(k, cEV[k]);
        const leavers = y.reduce((a, b) => a + b, 0), reached = byEV.slice(0, k).reduce((s, i) => s + y[i], 0);
        st.set('k', C.big(k), pos > budget ? `budget binds: ${C.big(pos)} have positive value` : `all with positive expected value`);
        st.set('pr', C.big(cEV[k] * 1000), `by risk alone: ${C.big(cP[k] * 1000)}`, cEV[k] > 0 ? 'good' : 'bad');
        st.set('reach', C.pct(reached / leavers, 0), `${C.big(reached)} of ${C.big(leavers)}`);
        const medV = months * 70.35;
        say(k === 0 ? 'At these settings no customer is worth an offer.' : `An offer pays when the risk exceeds <b>${(cost / (succ * medV)).toFixed(2)}</b> for a customer with the median bill. The best list has <b>${C.big(k)}</b> offers and earns <b>${C.big(cEV[k] * 1000)}</b>.`);
      }
      draw();
    },
    async segments({ ctl, out }) {
      const D = await C.data('u23'), p = D.p, y = Array.from(D.y, Number), m = D.monthly, N = p.length;
      const ev = p.map((q, i) => q * 0.3 * 12 * m[i] - 50), offer = ev.map(v => v > 0);
      const groups = { contract: { name: 'Contract', of: i => +D.contract[i], labels: ['Month-to-month', 'One year', 'Two year'] }, senior: { name: 'Senior citizen', of: i => +D.senior[i], labels: ['No', 'Yes'] }, tenure: { name: 'Tenure', of: i => D.tenure[i] <= 12 ? 0 : D.tenure[i] <= 36 ? 1 : 2, labels: ['up to 12 months', '13 to 36 months', 'more than 36 months'] } };
      let by = 'contract';
      C.seg(ctl, { label: 'Split the list by', options: [['contract', 'Contract'], ['senior', 'Senior citizen'], ['tenure', 'Tenure']], value: by, on: v => { by = v; draw(); } });
      const say = C.msg(ctl), chart = C.$('div'), tb = C.$('div'); out.append(chart, tb);
      C.legend(out, [{ label: 'leavers who get an offer', c: '--c1' }, { label: 'share of the group with an offer (tick)', c: '--ink', shape: 'ln' }]);
      function draw() {
        const G = groups[by], K = G.labels.length, s = Array.from({ length: K }, () => ({ n: 0, left: 0, pred: 0, off: 0, reach: 0 }));
        for (let i = 0; i < N; i++) { const g = s[G.of(i)]; g.n++; g.left += y[i]; g.pred += p[i]; g.off += offer[i]; g.reach += offer[i] && y[i]; }
        chart.replaceChildren();
        C.hbars(chart, { items: s.map((g, k) => ({ label: G.labels[k], v: g.left ? g.reach / g.left : 0, tick: g.off / g.n, c: '--c1', text: C.pct(g.left ? g.reach / g.left : 0, 0) })), domain: [0, 1], left: 170, w: 620, rowH: 30, tf: v => Math.round(v * 100) + '%', xl: 'share', label: 'Reach of the list by group' });
        tb.innerHTML = `<table class="t"><tr><th>${G.name}</th><th>Customers</th><th>Actually left</th><th>Predicted</th><th>Get an offer</th><th>Leavers reached</th></tr>` + s.map((g, k) => `<tr><td>${G.labels[k]}</td><td>${C.big(g.n)}</td><td>${C.pct(g.left / g.n)}</td><td>${C.pct(g.pred / g.n)}</td><td>${C.pct(g.off / g.n)}</td><td>${g.left ? C.pct(g.reach / g.left) : '–'}</td></tr>`).join('') + '</table>';
        const worst = s.reduce((a, g, k) => Math.abs(g.pred - g.left) / g.n > a.d ? { d: Math.abs(g.pred - g.left) / g.n, k } : a, { d: -1, k: 0 });
        say(`Largest gap between predicted and actual leaving: <b>${(worst.d * 100).toFixed(1)} points</b>, in the group “${G.labels[worst.k]}”.`);
      }
      draw();
    }
  },
  quiz: [
    { q: 'Two customers both have a 40% risk of leaving. One pays 20 a month, the other 100. An offer costs 50 and keeps 30% of leavers; a kept customer is worth 12 monthly charges. Who should get the offer?', o: ['Both, the risk is the same', 'Only the customer paying 100', 'Only the customer paying 20', 'Neither'], a: 1, why: 'Expected value: 0.4 × 0.3 × 1,200 − 50 = 94 for the larger bill, and 0.4 × 0.3 × 240 − 50 = −21 for the smaller one. Ranking by risk alone cannot see this difference.' },
    { q: 'A tuned gradient-boosting model and a logistic regression reach the same cross-validated average precision and Brier score. Which do you deploy?', o: ['The boosting model: it was tuned', 'The logistic regression: equal quality, easier to explain, check and maintain', 'Both, averaged', 'Neither, collect more data first'], a: 1, why: 'When two models are equal within the noise of the validation, the simpler one wins on everything that comes after the fit: explanation, monitoring, retraining.' },
    { q: 'The bootstrap interval of the campaign profit runs from about 63,000 to 82,000. What does it not include?', o: ['Variation between samples of customers', 'Uncertainty about the assumed success rate of the offer', 'The size of the test set', 'The randomness of the bootstrap itself'], a: 1, why: 'The bootstrap resamples customers. The value of a kept customer and the 30% success rate are assumptions outside the data; their uncertainty must be shown separately, for example with the sliders of the lab.' },
    { q: 'Why can a churn model alone not tell whom an offer will keep?', o: ['Its probabilities are not calibrated', 'It predicts who will leave, not who would change their decision because of the offer', 'It has too few features', 'It ignores the cost of the offer'], a: 1, why: 'Risk and response differ: some high-risk customers leave whatever happens, some low-risk ones are persuadable. Measuring the effect needs a random control group; predicting it needs uplift models.' }
  ]
});
