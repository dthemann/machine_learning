C.unit('14', {
  labs: {
    async conformal({ ctl, out }) {
      const D = await C.data('u14x'), cal = { 0: D.cal['0'].map(v => v / 1e6), 1: D.cal['1'].map(v => v / 1e6) }, all = [...cal[0], ...cal[1]].sort((a, b) => a - b);
      const pt = D.test_p.map(v => v / 1e6), yt = Array.from(D.test_y, Number), N = pt.length;
      let alpha = 0.1, per = false;
      const thr = (s, a) => { const k = Math.ceil((s.length + 1) * (1 - a)); return s[Math.min(k, s.length) - 1]; };
      C.slider(ctl, { label: 'Accepted error rate', min: 0.01, max: 0.3, step: 0.01, value: alpha, fmt: v => `${Math.round(v * 100)}% (coverage ${Math.round((1 - v) * 100)}%)`, on: v => { alpha = v; draw(); } });
      C.seg(ctl, { label: 'Thresholds', options: [['one', 'One for both classes'], ['per', 'One per class']], value: 'one', on: v => { per = v === 'per'; draw(); } });
      const say = C.msg(ctl);
      const bar = C.$('div'), tb = C.$('div'); out.append(bar, tb);
      function draw() {
        const q0 = per ? thr(cal[0], alpha) : thr(all, alpha), q1 = per ? thr(cal[1], alpha) : q0;
        let n = { no: 0, yes: 0, both: 0, empty: 0 }, cov = [0, 0], cnt = [0, 0];
        for (let i = 0; i < N; i++) { const inNo = pt[i] <= q0, inYes = 1 - pt[i] <= q1; n[inNo && inYes ? 'both' : inNo ? 'no' : inYes ? 'yes' : 'empty']++; cnt[yt[i]]++; if (yt[i] ? inYes : inNo) cov[yt[i]]++; }
        bar.replaceChildren();
        C.hbars(bar, { items: [['no', 'set {no}', '--c1'], ['yes', 'set {yes}', '--c2'], ['both', 'set {no, yes}', '--c3'], ['empty', 'empty set', '--c5']].map(([k, label, c]) => ({ label, v: n[k] / N, c, text: C.pct(n[k] / N) })), domain: [0, 1], left: 130, w: 620, rowH: 28, tf: v => Math.round(v * 100) + '%', xl: `share of ${C.big(N)} test customers`, label: 'Kinds of prediction set' });
        const c = (cov[0] + cov[1]) / N, c0 = cov[0] / cnt[0], c1 = cov[1] / cnt[1], tgt = 1 - alpha, mark = v => v >= tgt - 0.03 ? '' : ' class="bad"';
        tb.innerHTML = `<table class="t"><tr><th>Customers</th><th>Number</th><th>Set contains the truth</th><th>Target</th></tr><tr><td>All</td><td>${C.big(N)}</td><td${mark(c)}>${C.pct(c)}</td><td>${C.pct(tgt, 0)}</td></tr><tr><td>Did not subscribe</td><td>${C.big(cnt[0])}</td><td${mark(c0)}>${C.pct(c0)}</td><td>${per ? C.pct(tgt, 0) : '–'}</td></tr><tr><td>Subscribed</td><td>${C.big(cnt[1])}</td><td${mark(c1)}>${C.pct(c1)}</td><td>${per ? C.pct(tgt, 0) : '–'}</td></tr></table>`;
        say(per ? `Thresholds: <b>${q0.toFixed(3)}</b> for “no”, <b>${q1.toFixed(3)}</b> for “yes”. ${C.pct(n.both / N, 0)} of the customers get both answers.` : `Threshold <b>${q0.toFixed(3)}</b>. The subscribers are covered only ${C.pct(c1, 0)} of the time.`);
      }
      draw();
    },
    prev({ ctl, out }) {
      const N = 100000, pf = v => v < 0.001 ? (v * 100).toFixed(2) + '%' : v < 0.1 ? (v * 100).toFixed(1) + '%' : Math.round(v * 100) + '%';
      const sP = C.slider(ctl, { label: 'Prevalence', min: -4, max: -0.3, step: 0.05, value: 0.1, log: true, fmt: pf, on: draw }), sSe = C.slider(ctl, { label: 'Sensitivity (recall)', min: 0.5, max: 0.999, step: 0.001, value: 0.95, fmt: v => (v * 100).toFixed(1) + '%', on: draw }), sSp = C.slider(ctl, { label: 'Specificity', min: 0.5, max: 0.999, step: 0.001, value: 0.95, fmt: v => (v * 100).toFixed(1) + '%', on: draw });
      const say = C.msg(ctl), two = C.$('div', { class: 'two' }), a = C.$('div', { style: 'display:grid;gap:12px;align-content:start' }), b = C.$('div'); two.append(a, b); out.append(two);
      const cm = C.cm(a, ['healthy', 'affected']), st = C.stats(a, [['ppv', 'Precision of a positive result'], ['npv', 'A negative result is right']]);
      const p = C.plot(b, { w: 520, h: 340, x: [1e-4, 0.5], xlog: true, xt: [1e-4, 1e-3, 1e-2, 0.1, 0.5], xf: pf, y: [0, 1], yf: v => Math.round(v * 100) + '%', tf: v => C.pct(v), xl: 'prevalence (log scale)', yl: 'precision of a positive result', label: 'Precision against prevalence at fixed sensitivity and specificity' });
      const xs = ML.lin(-4, Math.log10(0.5), 80).map(v => Math.pow(10, v));
      function draw() {
        const pr = sP.value, se = sSe.value, sp = sSp.value, ppv = q => q * se / (q * se + (1 - q) * (1 - sp)), aff = Math.round(N * pr), tp = Math.round(aff * se), fp = Math.round((N - aff) * (1 - sp));
        cm({ tp: C.big(tp), fn: C.big(aff - tp), fp: C.big(fp), tn: C.big(N - aff - fp) }); st.set('ppv', C.pct(ppv(pr)), `${C.big(tp)} of ${C.big(tp + fp)} flagged`); st.set('npv', C.pct((N - aff - fp) / (N - aff - fp + aff - tp), 2));
        p.clear(); p.line(xs, xs.map(ppv), { label: 'precision' }); p.marker(pr, ppv(pr));
        say(`Of 100,000 people, <b>${C.big(aff)}</b> are affected. The test flags <b>${C.big(tp + fp)}</b>: ${C.big(tp)} of the affected and ${C.big(fp)} of the healthy.`);
      }
      draw();
    },
    async cost({ ctl, out }) {
      const D = await C.data('u14'), K = D.cost, nb = K.pos.length, tot = D.n, P = ML.sum(K.pos);
      const sV = C.slider(ctl, { label: 'Value of one subscription', min: 20, max: 300, step: 5, value: 100, on: draw }), sC = C.slider(ctl, { label: 'Cost of one call', min: 1, max: 30, step: 1, value: 5, on: draw });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 340, x: [0, 1], y: [-50, 100], xf: v => Math.round(v * 100) + '%', yf: v => C.big(v), tf: v => C.big(v * 1000), xl: 'share of customers called, best scores first', yl: 'profit, thousands', label: 'Campaign profit against the share of customers called' });
      const st = C.stats(out, [['s', 'Best share to call'], ['t', 'Score threshold there'], ['h', 'Hit rate of those calls'], ['r', 'Subscribers reached'], ['g', 'Gain over calling everybody']]);
      // walk down the ranking bin by bin (highest scores first)
      const cum = []; let cp = 0, cn = 0; for (let b = nb - 1; b >= 0; b--) { cp += K.pos[b]; cn += K.neg[b]; cum.push({ t: b / nb, tp: cp, called: cp + cn }); }
      function draw() {
        const v = sV.value, c = sC.value, xs = [0], ys = [0]; let best = { profit: 0, called: 0, tp: 0, t: 1 };
        for (const k of cum) { const pr = k.tp * v - k.called * c; xs.push(k.called / tot); ys.push(pr / 1000); if (pr > best.profit) best = { profit: pr, called: k.called, tp: k.tp, t: k.t }; }
        const all = (P * v - tot * c), half = cum.find(k => k.t <= 0.5), lo = Math.min(0, ...ys), hi = Math.max(...ys, 1);
        p.domain(null, [Math.floor(lo / 10) * 10, Math.ceil(hi * 1.12 / 10) * 10]); p.clear(); p.hline(0, { c: '--axis', w: 1 }); p.line(xs, ys, { label: 'profit' }); p.marker(best.called / tot, best.profit / 1000);
        p.text(best.called / tot, best.profit / 1000, `best: call ${C.pct(best.called / tot, 0)}`, { dy: -14, anchor: 'middle' }); if (half) { p.dots([half.called / tot], [(half.tp * v - half.called * c) / 1000], { c: '--ink', r: 5 }); p.text(half.called / tot, (half.tp * v - half.called * c) / 1000, 'threshold 0.5', { dx: 10, dy: 4 }); }
        st.set('s', C.pct(best.called / tot, 0), C.big(best.called) + ' calls'); st.set('t', best.t.toFixed(3), 'cost ÷ value = ' + (c / v).toFixed(3)); st.set('h', best.called ? C.pct(best.tp / best.called) : '–', 'base rate ' + C.pct(P / tot)); st.set('r', C.pct(best.tp / P, 0), `${C.big(best.tp)} of ${C.big(P)}`); st.set('g', '+' + C.big(best.profit - Math.max(all, 0)), all > 0 ? `calling all earns ${C.big(all)}` : 'calling all loses money');
        say(best.called === 0 ? 'At these prices no customer is worth a call.' : `Every customer with a score above about <b>${(c / v).toFixed(2)}</b> is worth calling. Profit of the best list: <b>${C.big(best.profit)}</b>.`);
      }
      draw();
    },
    async calib({ ctl, out }) {
      const D = await C.data('u14'), M = D.models; let key = 'gbw', meth = 'none';
      C.seg(ctl, { label: 'Model', options: Object.keys(M).map(k => [k, M[k].name]), value: key, on: v => { key = v; draw(); } });
      C.seg(ctl, { label: 'Calibration', options: [['none', 'None'], ['sigmoid', 'Sigmoid'], ['isotonic', 'Isotonic']], value: meth, on: v => { meth = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: 'observed share of subscribers in each tenth of the customers', shape: 'ln' }, { c: '--mute', label: 'perfect calibration', shape: 'da' }]);
      const p = C.plot(out, { w: 660, h: 380, x: [0, 1], y: [0, 1], xf: v => Math.round(v * 100) + '%', yf: v => Math.round(v * 100) + '%', xl: 'mean predicted probability in the group', yl: 'observed share of positives', label: 'Reliability diagram' });
      const st = C.stats(out, [['b', 'Brier score'], ['l', 'Log-loss'], ['e', 'Calibration error'], ['a', 'ROC AUC'], ['m', 'Mean prediction']]);
      const q = C.plot(out, { w: 660, h: 170, x: [0, 1], y: [0, 100], yt: [0, 50, 100], xf: v => Math.round(v * 100) + '%', yf: v => v + '%', xl: 'predicted probability', yl: 'share of customers', table: false, label: 'Distribution of predicted probabilities' });
      function draw() {
        const R = M[key][meth], raw = M[key].none, top = Math.max(0.5, Math.ceil(Math.max(...R.bins.map(b => Math.max(b[0], b[1]))) * 10) / 10);
        p.domain([0, top], [0, top]); p.clear(); p.line([0, top], [0, top], { c: '--mute', w: 1.5, dash: true }); p.line(R.bins.map(b => b[0]), R.bins.map(b => b[1]), { w: 2.5 });
        p.dots(R.bins.map(b => b[0]), R.bins.map(b => b[1]), { r: 5, tip: i => `predicted <b>${C.pct(R.bins[i][0])}</b>, observed <b>${C.pct(R.bins[i][1])}</b><br>${C.big(R.bins[i][2])} customers` });
        q.domain([0, top], [0, 100]); q.clear(); q.bars(ML.range(20, i => (i + 0.5) / 20).filter(x => x < top), R.hist.slice(0, Math.round(top * 20)).map(h => 100 * h / D.n), { w: 20, tip: i => `<b>${C.pct(R.hist[i] / D.n)}</b> of customers at ${i * 5}–${i * 5 + 5}%` });
        const d = (k, dg) => meth === 'none' ? '' : `before: ${raw[k].toFixed(dg)}`;
        st.set('b', R.brier.toFixed(4), d('brier', 4)); st.set('l', R.logloss.toFixed(3), d('logloss', 3)); st.set('e', C.pct(R.ece), 'mean gap to the diagonal'); st.set('a', R.auc.toFixed(3), d('auc', 3)); st.set('m', C.pct(R.mean), 'actual rate ' + C.pct(D.base));
        const worst = R.bins.reduce((a, b) => Math.abs(b[0] - b[1]) > Math.abs(a[0] - a[1]) ? b : a);
        say(R.ece < 0.012 ? '<b>Well calibrated.</b> The groups lie on the diagonal: a predicted 20% means about 20%.' : `<b>Miscalibrated.</b> In the worst group the model predicts ${C.pct(worst[0], 0)} and ${C.pct(worst[1], 0)} subscribe.`);
      }
      draw();
    }
  },
  quiz: [
    { q: 'A model reaches 88.3% accuracy on data in which 11.7% of the cases are positive. What have you learned about it?', o: ['It is a good model', 'Nothing yet: predicting “negative” for everything scores the same', 'It finds 88.3% of the positives', 'It is overfitting'], a: 1, why: 'Accuracy is dominated by the majority class. Look at recall and precision for the positive class, or at average precision against the base rate of 0.117.' },
    { q: 'After training with SMOTE the average precision is unchanged, but the mean predicted probability is 0.41 where 11.7% of cases are positive. What follows?', o: ['The model is now better at finding positives', 'The ranking is the same; the scores are inflated and must be recalibrated before they are used as probabilities', 'The test set is biased', 'SMOTE should be applied to the test set as well'], a: 1, why: 'Balancing the training data shifts every score upward. The order of the cases, and therefore every ranking metric, is unchanged. Recall at a threshold of 0.5 rises only because 0.5 now sits lower in the ranking.' },
    { q: 'A call costs 5 and a successful call earns 100. At which predicted probability does a call start to pay, if the probabilities are calibrated?', o: ['0.5', '0.25', '0.05', '0.005'], a: 2, why: 'Expected gain p × 100 exceeds the cost 5 when p > 0.05. The default of 0.5 would skip most customers who are worth calling.' },
    { q: 'A test has 99% sensitivity and 99% specificity. One person in a thousand has the condition. How likely is it that a positive result is correct?', o: ['99%', 'About 50%', 'About 9%', 'About 1%'], a: 2, why: 'Per 100,000 people: 100 affected, 99 detected. Of 99,900 healthy people 1% are flagged, which is 999. So 99 of 1,098 positives are real: 9%. The false positives of a large healthy group outnumber the true positives of a small affected group.' }
  ]
});
