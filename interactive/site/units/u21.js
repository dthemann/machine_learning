C.unit('21', {
  figs: {
    async months(el) {
      const D = await C.data('u21'), M = D.months, xs = M.map(m => m.t), all = Array.from({ length: 31 }, (_, t) => t), byT = Object.fromEntries(M.map(m => [m.t, m]));
      const xt = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30], xf = t => { const mo = (t + 4) % 12, yr = 2008 + Math.floor((t + 4) / 12); return ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][mo] + ' ' + String(yr).slice(2); };
      const a = C.plot(el, { w: 660, h: 210, x: [-0.6, 30.6], y: [0, 8500], xt, xf, yf: v => C.big(v), yl: 'calls per month', label: 'Calls per month', m: { b: 30 } });
      a.rect(-0.6, 0, 7.5, 8500, { c: '--soft', op: 1 }); a.text(3.5, 7800, 'training data', { anchor: 'middle' });
      a.bars(xs, M.map(m => m.n), { w: 14, c: '--c1', tip: i => `<b>${M[i].label}</b><br>${C.big(M[i].n)} calls` });
      const b = C.plot(el, { w: 660, h: 230, x: [-0.6, 30.6], y: [0, 0.7], xt, xf, yf: v => Math.round(v * 100) + '%', yl: 'share of yes', xl: 'month', label: 'Share of yes per month', table: true });
      b.rect(-0.6, 0, 7.5, 0.7, { c: '--soft', op: 1 }); b.hline(D.validation.rate, { c: '--mute', dash: true, w: 1, label: `5% in the training data` });
      b.line(all, all.map(t => byT[t] ? byT[t].rate : null), { label: 'share of yes', c: '--c2' });      // no calls in September 2008: the line breaks b.dots(xs, M.map(m => m.rate), { c: '--c2', r: 4, tip: i => `<b>${M[i].label}</b><br>${C.pct(M[i].rate)} said yes, of ${C.big(M[i].n)} calls` });
    }
  },
  labs: {
    async drift({ ctl, out }) {
      const D = await C.data('u21'), F = D.drift, dep = D.dep, M = Object.fromEntries(D.months.map(m => [m.t, m])), keys = Object.keys(F);
      const NAME = { age: 'Age', balance: 'Balance', campaign: 'Calls in this campaign', pdays: 'Days since earlier contact', previous: 'Earlier contacts', job: 'Job', marital: 'Marital status', education: 'Education', default: 'Credit in default', housing: 'Housing loan', loan: 'Personal loan', contact: 'Telephone type', poutcome: 'Outcome of earlier campaign', score: 'Model score' };
      const psi = (a, e) => { let s = 0; for (let b = 0; b < e.length; b++) { const x = Math.max(a[b], 1e-4), y = Math.max(e[b], 1e-4); s += (x - y) * Math.log(x / y); } return s; };
      const noise = (B, m) => (B - 1) * (1 / D.nref + 1 / m);
      let feat = 'contact', mi = 0;
      const sM = C.slider(ctl, { label: 'Month', min: 0, max: dep.length - 1, step: 1, value: 0, fmt: i => M[dep[i]].label, on: v => { mi = v; draw(); } });
      const sel = C.$('select', { 'aria-label': 'Input to inspect' }, keys.map(k => C.$('option', { value: k, text: NAME[k] }))); sel.value = feat; sel.addEventListener('change', () => { feat = sel.value; draw(); });
      ctl.append(C.$('div', { class: 'ctlg' }, C.$('div', { class: 'row' }, C.$('span', { text: 'Input to inspect' })), sel));
      const say = C.msg(ctl);
      const st = C.stats(ctl, [['psi', 'PSI of this input'], ['ks', 'KS statistic D'], ['n', 'Calls this month'], ['noise', 'Noise level of this PSI']]);
      const top = C.$('div'), mid = C.$('div', { class: 'two' }), dist = C.$('div'), line = C.$('div'); mid.append(dist, line); out.append(top, mid);
      const tone = v => v >= 0.25 ? '--c2' : v >= 0.1 ? '--c5' : '--c1';
      C.legend(out, [{ label: 'below 0.1: stable', c: '--c1' }, { label: '0.1 to 0.25: worth a look', c: '--c5' }, { label: 'above 0.25: a real change', c: '--c2' }, { label: 'noise level (tick)', c: '--ink', shape: 'ln' }]);
      function draw() {
        const m = dep[mi], n = M[m].n, vals = keys.map(k => psi(F[k].cur[mi], F[k].ref));
        top.replaceChildren(); dist.replaceChildren(); line.replaceChildren();
        C.hbars(top, { items: keys.map((k, i) => ({ label: NAME[k], v: vals[i], c: tone(vals[i]), tick: noise(F[k].ref.length, n), tc: '--mute', text: vals[i] >= 10 ? vals[i].toFixed(0) : vals[i].toFixed(2) })), domain: [0, 1.5], left: 190, w: 620, rowH: 24, fmt: v => v.toFixed(2), tf: v => v.toFixed(1), marks: [{ v: 0.1 }, { v: 0.25 }], xl: `PSI against the 2008 training calls, ${M[m].label} (bars beyond 1.5 are cut)`, label: 'PSI per input' });
        const R = F[feat], cur = R.cur[mi], v = psi(cur, R.ref);
        C.hbars(dist, { items: R.bins.map((b, i) => ({ label: b, v: cur[i], tick: R.ref[i], c: '--c3', text: C.pct(cur[i], 0) })), domain: [0, Math.max(...cur, ...R.ref) * 1.1], left: 150, w: 420, rowH: R.bins.length > 8 ? 20 : 24, tf: v => Math.round(v * 100) + '%', xl: `share of calls (bar: ${M[m].label}, tick: 2008)`, label: 'Shares per bin' });
        const series = dep.map((t, j) => psi(R.cur[j], R.ref)), nz = dep.map(t => noise(R.ref.length, M[t].n)), hi = Math.min(Math.max(1, ...series) * 1.1, 5);
        const p = C.plot(line, { w: 420, h: 300, x: [0, dep.length - 1], y: [0, hi], xt: [0, 5, 10, 15, 20], xf: j => M[dep[Math.round(j)]].label.replace(' 20', ' '), yf: v => v.toFixed(1), yl: 'PSI', xl: 'month', label: 'PSI over time' });
        p.hline(0.1, { c: '--c5', dash: true, w: 1 }); p.hline(0.25, { c: '--c2', dash: true, w: 1 });
        p.line(dep.map((t, j) => j), nz, { label: 'noise level', c: '--mute', dash: true }); p.line(dep.map((t, j) => j), series.map(x => Math.min(x, hi)), { label: 'PSI', c: '--c3' }); p.marker(mi, Math.min(v, hi));
        st.set('psi', v.toFixed(3), v >= 0.25 ? 'a real change' : v >= 0.1 ? 'worth a look' : 'stable', v >= 0.25 ? 'bad' : '');
        st.set('ks', R.ks ? R.ks[mi][0].toFixed(3) : '–', R.ks ? (R.ks[mi][1] < 0.001 ? 'p below 0.001' : 'p = ' + R.ks[mi][1].toFixed(3)) : 'for numbers only');
        st.set('n', C.big(n), `${C.pct(M[m].rate, 0)} said yes`); st.set('noise', noise(R.ref.length, n).toFixed(3), `${R.ref.length} bins, ${C.big(n)} calls`);
        const big = keys.filter((k, i) => vals[i] >= 0.25).length;
        say(`In <b>${M[m].label}</b>, <b>${big} of ${keys.length}</b> series have a PSI above 0.25. ${NAME[feat]}: PSI <b>${v.toFixed(2)}</b>, against a noise level of ${noise(R.ref.length, n).toFixed(3)}.`);
      }
      draw();
    },
    async retrain({ ctl, out }) {
      const D = await C.data('u21'), P = D.policies, dep = D.dep, M = Object.fromEntries(D.months.map(m => [m.t, m])), js = dep.map((t, j) => j);
      const n = dep.map(t => M[t].n), rate = dep.map(t => M[t].rate), N = n.reduce((a, b) => a + b, 0);
      let key = 'w6', delay = 0;
      C.seg(ctl, { label: 'Retraining policy', options: [['never', 'Never'], ['exp3', 'All, every 3 months'], ['exp1', 'All, monthly'], ['w12', 'Last 12'], ['w6', 'Last 6'], ['w3', 'Last 3']], value: key, on: v => { key = v; draw(); }, hint: '“All” uses every known outcome so far; “Last k” uses the last k months with known outcomes.' });
      C.slider(ctl, { label: 'Delay until outcomes are known', min: 0, max: 3, step: 1, value: 0, fmt: v => v === 0 ? 'none' : v === 1 ? '1 month' : v + ' months', on: v => { delay = v; draw(); } });
      const say = C.msg(ctl);
      const st = C.stats(ctl, [['gap', 'Average gap, predicted vs actual share'], ['hits', 'Subscribers in the top 20%'], ['auc', 'Average ROC AUC per month'], ['re', 'Models trained']]);
      const xf = j => M[dep[Math.round(j)]].label.replace(' 20', ' ');
      const a = C.plot(out, { w: 660, h: 300, x: [0, dep.length - 1], y: [0, 0.7], xt: [0, 4, 8, 12, 16, 20], xf, yf: v => Math.round(v * 100) + '%', yl: 'share of yes', label: 'Predicted against actual share of yes' });
      const b = C.plot(out, { w: 660, h: 250, x: [0, dep.length - 1], y: [0, 1250], xt: [0, 4, 8, 12, 16, 20], xf, yf: v => C.big(v), yl: 'subscribers found, cumulative', xl: 'month', label: 'Subscribers found in the top 20%' });
      C.legend(out, [{ label: 'actual share', c: '--c2' }, { label: 'predicted, chosen policy', c: '--c1', shape: 'ln' }, { label: 'never retrained', c: '--mute', shape: 'da' }, { label: 'random 20% of each list', c: '--c5', shape: 'da' }]);
      const cum = v => { let s = 0; return v.map(x => s += x); };
      const never = P.never.delay[0];
      function draw() {
        const R = P[key].delay[delay], pm = R.map(r => r[0]), auc = R.map(r => r[1]), hits = R.map(r => r[2]), re = R.reduce((s, r) => s + r[3], 0);
        const gap = pm.reduce((s, x, j) => s + n[j] * Math.abs(x - rate[j]), 0) / N, gap0 = never.reduce((s, r, j) => s + n[j] * Math.abs(r[0] - rate[j]), 0) / N;
        a.clear(); a.line(js, never.map(r => r[0]), { label: 'never retrained', c: '--mute', dash: true }); a.line(js, pm, { label: 'predicted', c: '--c1' });
        a.dots(js, rate, { c: '--c2', r: 4, tip: j => `<b>${M[dep[j]].label}</b><br>actual ${C.pct(rate[j])} of ${C.big(n[j])} calls<br>predicted ${C.pct(pm[j])}` });
        const H = cum(hits), H0 = cum(never.map(r => r[2])), Hr = cum(D.random_top);
        b.clear(); b.line(js, Hr, { label: 'random 20%', c: '--c5', dash: true }); b.line(js, H0, { label: 'never retrained', c: '--mute', dash: true }); b.line(js, H, { label: 'chosen policy', c: '--c1' });
        st.set('gap', gap.toFixed(3), key === 'never' ? 'the model of December 2008' : `never retrained: ${gap0.toFixed(3)}`, gap < 0.07 ? 'good' : gap > 0.12 ? 'bad' : '');
        st.set('hits', C.big(H[H.length - 1]), `never: ${C.big(H0[H0.length - 1])} · random: ${C.big(Hr[Hr.length - 1])}`);
        st.set('auc', (auc.reduce((s, x) => s + x, 0) / auc.length).toFixed(3), 'validation in 2008: ' + D.validation.auc.toFixed(3)); st.set('re', String(re), re ? 'one per retraining' : 'only the original');
        say(key === 'never' ? 'The model of December 2008 keeps predicting about 7% while the actual share climbs towards 50%.' : `${P[key].name}${delay ? `, with outcomes ${delay} month${delay > 1 ? 's' : ''} late` : ''}: the gap between predicted and actual share is <b>${gap.toFixed(3)}</b> on average, and the top 20% of the lists hold <b>${C.big(H[H.length - 1] - H0[H0.length - 1])}</b> more subscribers than without retraining.`);
      }
      draw();
    }
  },
  quiz: [
    { q: 'A monitor reports a PSI of 0.12 for age in a month with 80 rows. The PSI uses 10 bins and a reference of 25,000 rows. What do you conclude?', o: ['Age has drifted; retrain now', 'Nothing yet: chance alone produces about 0.11 with 80 rows', 'Age is unimportant, so ignore it', 'The bins are wrong'], a: 1, why: 'The noise level is about (10 − 1) × (1/25,000 + 1/80) = 0.113. A value of 0.12 is what an unchanged population produces in a month this small. Pool several months or compare with the noise level before acting.' },
    { q: 'Outcomes arrive three months after each prediction. Which change can you detect in the meantime?', o: ['Concept drift: the relation between inputs and outcome', 'A drop in precision', 'A change in the mix of the inputs and of the scores', 'None of them'], a: 2, why: 'Input and score distributions are available at once, so PSI and KS can be computed every day. Precision and concept drift need the outcomes. That is why a plan needs fast checks on the inputs and a slower check of predicted against actual.' },
    { q: 'Validated on a random quarter of the 2008 calls, the model predicted a 5.0% share of yes where 5.0% was observed. In May 2010 it predicted 8% and 57% said yes. What went wrong?', o: ['The validation was computed incorrectly', 'The model overfitted the training data', 'The world changed after the validation period; a random split of past data cannot show that', 'The test set was too small'], a: 2, why: 'The validation correctly described data like 2008. The base rate and the relationship changed afterwards. Only a time-ordered test and monitoring after deployment can show such a change.' },
    { q: 'Retraining monthly on the last 3 months gave the best probabilities but found fewer subscribers than a 6- or 12-month window. Why?', o: ['Short windows always overfit the base rate', 'A few hundred recent calls describe the current share well, but are too few to learn a good ranking', 'The 3-month window used outcomes that were not yet known', 'It is chance; the windows are equivalent'], a: 1, why: 'Recent data are up to date (low bias) but scarce (high variance). The share of yes is a single number and is estimated well from a few hundred calls; a ranking over thirteen inputs needs more rows. The best window balances the two, which is the trade-off of unit 4.' }
  ]
});
