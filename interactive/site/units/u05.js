C.unit('05', {
  labs: {
    async sig({ ctl, out }) {
      const D = await C.data('u05'), tr = ML.range(D.y.length).filter(i => !D.test[i]), x = tr.map(i => D.radius[i]), y = tr.map(i => D.y[i]), mu = ML.mean(x), sd = ML.sd(x), xs = x.map(v => [(v - mu) / sd]);
      const rnd = ML.rng(3), jit = x.map(() => (rnd() - 0.5) * 0.09), fits = {};
      const sR = C.slider(ctl, { label: 'Worst radius of this tumour', min: 8, max: 30, step: 0.1, value: 16, fmt: v => v.toFixed(1), on: draw }), sC = C.slider(ctl, { label: 'C (inverse penalty)', min: -3, max: 3, step: 0.5, value: 1, log: true, fmt: v => String(+v.toPrecision(2)), on: draw, hint: 'small C = strong penalty' });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c2', label: 'malignant' }, { c: '--c1', label: 'benign' }, { c: '--ink', label: 'fitted probability', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 300, x: [7, 37], y: [-0.1, 1.1], yt: [0, 0.25, 0.5, 0.75, 1], xl: 'worst radius', yl: 'P(malignant)', table: false, hover: false, label: 'Fitted probability of malignancy against worst radius' });
      const st = C.stats(out, [['p', 'P(malignant)'], ['o', 'Odds'], ['l', 'Log-odds'], ['m', 'Odds multiplier per unit']]);
      const q = C.plot(out, { w: 660, h: 180, x: [7, 37], y: [-12, 18], yt: [-10, 0, 10], xl: 'worst radius', yl: 'log-odds z', table: false, hover: false, label: 'Log-odds against worst radius' });
      const gx = ML.lin(7, 37, 200);
      function draw() {
        const Cv = sC.value, key = Cv.toPrecision(3), m = fits[key] || (fits[key] = ML.logreg(xs, y, 2, Cv)), ws = m.W[1][0] - m.W[0][0], w = ws / sd, b = m.b[1] - m.b[0] - w * mu, z = v => b + w * v, pr = v => 1 / (1 + Math.exp(-z(v))), r = sR.value;
        p.clear(); p.dots(x, y.map((v, i) => v + jit[i]), { c: i => y[i] ? '--c2' : '--c1', r: 3, ring: 1, op: 0.8 }); p.line(gx, gx.map(pr), { c: '--ink', w: 2.5 }); p.hline(0.5, { c: '--mute', w: 1, dash: true, label: 'p = 0.5' }); p.vline(r, { c: '--mute', w: 1 }); p.marker(r, pr(r));
        q.clear(); q.hline(0, { c: '--mute', w: 1, dash: true }); q.line(gx, gx.map(z), { c: '--ink', w: 2.5 }); q.vline(r, { c: '--mute', w: 1 }); q.marker(r, Math.max(-12, Math.min(18, z(r))));
        const pv = pr(r), od = pv / (1 - pv);
        st.set('p', pv.toFixed(3)); st.set('o', od >= 100 ? C.big(od) + ' : 1' : od >= 1 ? od.toFixed(1) + ' : 1' : '1 : ' + (1 / od >= 100 ? C.big(1 / od) : (1 / od).toFixed(1))); st.set('l', z(r).toFixed(2)); st.set('m', '× ' + Math.exp(w).toFixed(2));
        say(`log-odds = ${b.toFixed(2)} + ${w.toFixed(3)} × radius. The boundary p = 0.5 lies at radius <b>${(-b / w).toFixed(1)}</b>.`);
      }
      draw();
    },
    async thr({ ctl, out }) {
      const D = await C.data('u05'), $ = C.$, y = D.yt, M = { p2: { s: D.p2, name: 'Two features' }, p30: { s: D.p30, name: 'All thirty features' } }; for (const k in M) M[k].cv = ML.curves(M[k].s, y);
      let which = 'p2';
      C.seg(ctl, { label: 'Model', options: [['p2', 'Two features'], ['p30', 'All thirty features']], value: which, on: v => { which = v; draw(); } });
      const sT = C.slider(ctl, { label: 'Decision threshold', min: 0.01, max: 0.99, step: 0.01, value: 0.5, fmt: v => v.toFixed(2), on: draw });
      const top = $('div', { class: 'two' }), left = $('div'), right = $('div', { style: 'display:grid;gap:12px;align-content:start' }); top.append(left, right); out.append(top);
      C.legend(left, [{ c: '--c1', label: 'benign tumours', shape: 'sq' }, { c: '--c2', label: 'malignant tumours', shape: 'sq' }]);
      const h = C.plot(left, { w: 560, h: 300, x: [0, 1], y: [0, 60], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], xl: 'predicted probability of malignancy', yl: 'test tumours per bin', table: false, label: 'Histogram of predicted probabilities by true class' });
      const cm = C.cm(right, ['benign', 'malignant']), st = C.stats(right, [['acc', 'Accuracy'], ['rec', 'Recall'], ['pre', 'Precision'], ['spe', 'Specificity'], ['f1', 'F1']]);
      const bot = $('div', { class: 'two' }), b1 = $('div'), b2 = $('div'); bot.append(b1, b2); out.append(bot);
      const leg = () => [{ c: '--c1', label: 'selected model', shape: 'ln' }, { c: '--mute', label: 'the other model', shape: 'ln' }, { c: '--mute', label: 'no skill', shape: 'da' }];
      C.legend(b1, leg()); const roc = C.plot(b1, { w: 520, h: 360, x: [0, 1], y: [0, 1.02], xl: 'false-positive rate = 1 − specificity', yl: 'recall (true-positive rate)', table: false, hover: false, label: 'ROC curve' }), st1 = C.stats(b1, [['auc', 'ROC AUC']]);
      C.legend(b2, leg()); const pr = C.plot(b2, { w: 520, h: 360, x: [0, 1], y: [0, 1.02], xl: 'recall', yl: 'precision', table: false, hover: false, label: 'Precision-recall curve' }), st2 = C.stats(b2, [['ap', 'Average precision']]);
      const prev = ML.mean(y);
      function draw() {
        const m = M[which], o = M[which === 'p2' ? 'p30' : 'p2'], t = sT.value, c = ML.confusion(m.s, y, t), n = y.length, rec = c.tp / (c.tp + c.fn), pre = c.tp + c.fp ? c.tp / (c.tp + c.fp) : NaN, spe = c.tn / (c.tn + c.fp);
        const bins = [0, 1].map(k => { const a = Array(20).fill(0); m.s.forEach((v, i) => { if (y[i] === k) a[Math.min(19, Math.floor(v * 20))]++; }); return a; }), cx = ML.range(20, i => (i + 0.5) / 20);
        h.domain(null, [0, Math.ceil(Math.max(...bins[0], ...bins[1]) / 10) * 10]); h.clear(); h.rect(t, 0, 1, h.o.y[1], { c: '--c2', op: 0.07 });
        h.bars(cx, bins[0], { c: '--c1', w: 10, dx: -6, tip: i => `<b>${bins[0][i]}</b> benign with p in ${(i / 20).toFixed(2)}–${((i + 1) / 20).toFixed(2)}` }); h.bars(cx, bins[1], { c: '--c2', w: 10, dx: 6, tip: i => `<b>${bins[1][i]}</b> malignant with p in ${(i / 20).toFixed(2)}–${((i + 1) / 20).toFixed(2)}` });
        h.vline(t, { w: 2, label: 'called malignant →', left: t > 0.6 });
        cm(c); st.set('acc', C.pct((c.tp + c.tn) / n)); st.set('rec', C.pct(rec), `${c.fn} missed`); st.set('pre', C.pct(pre), `${c.fp} false alarms`); st.set('spe', C.pct(spe)); st.set('f1', isNaN(pre) ? '–' : (2 * pre * rec / (pre + rec)).toFixed(3));
        roc.clear(); roc.line([0, 1], [0, 1], { c: '--mute', w: 1.5, dash: true }); roc.line(o.cv.fpr, o.cv.tpr, { c: '--mute', w: 1.5, op: 0.8 }); roc.line(m.cv.fpr, m.cv.tpr, { w: 2.5 }); roc.marker(1 - spe, rec); roc.text(1 - spe, rec, 'threshold ' + t.toFixed(2), { dx: 12, dy: 16 });
        pr.clear(); pr.hline(prev, { c: '--mute', w: 1.5, dash: true, label: 'share of malignant ' + C.pct(prev, 0) }); pr.line(o.cv.rec.slice(1), o.cv.prec.slice(1), { c: '--mute', w: 1.5, op: 0.8 }); pr.line(m.cv.rec.slice(1), m.cv.prec.slice(1), { w: 2.5 }); if (!isNaN(pre)) { pr.marker(rec, pre); pr.text(rec, pre, 'threshold ' + t.toFixed(2), { dx: -12, dy: 20, anchor: 'end' }); }
        st1.set('auc', m.cv.auc.toFixed(3), 'other model: ' + o.cv.auc.toFixed(3)); st2.set('ap', m.cv.ap.toFixed(3), 'other model: ' + o.cv.ap.toFixed(3));
      }
      draw();
    }
  },
  figs: {
    async multi(el) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]), sc = ML.scaler(ML.pick(raw, tr)), m = ML.logreg(ML.pick(raw, tr).map(sc.f), ML.pick(D.y, tr), 3, 1);
      const z = ML.range(3, () => [0, 0, 0]); te.forEach(i => { z[D.y[i]][ML.argmax(m.proba(sc.f(raw[i])))]++; });
      const rec = z.map((r, k) => r[k] / ML.sum(r)), box = C.$('div', { class: 'two' }), a = C.$('div'), b = C.$('div'); box.append(a, b); el.insertBefore(box, el.querySelector('figcaption'));
      C.heat(a, { xs: D.names, ys: D.names, z, labels: true, fmt: v => String(v), lo: 0, w: 430, ch: 54, left: 92, xl: 'predicted species', yl: 'true species', tip: (ix, iy, v) => `<b>${v}</b> ${D.names[iy]} birds predicted as ${D.names[ix]}` });
      C.hbars(b, { items: [...D.names.map((s, k) => ({ label: 'recall, ' + s, v: rec[k], c: C.CLS[k] })), { label: 'macro average', v: ML.mean(rec), c: '--mute' }, { label: 'accuracy (micro)', v: ML.sum(z.map((r, k) => r[k])) / te.length, c: '--mute' }], domain: [0, 1], fmt: v => C.pct(v), tf: v => Math.round(v * 100) + '%', left: 140, w: 430, rowH: 34 });
    }
  },
  quiz: [
    { q: 'A logistic model has a coefficient of 0.69 for a feature. What does one more unit of that feature do?', o: ['It raises the probability by 0.69', 'It doubles the probability', 'It roughly doubles the odds', 'It raises the probability by 69%'], a: 2, why: 'The model is linear in the log-odds, so one unit adds 0.69 to the log-odds and multiplies the odds by e^0.69 ≈ 2. The change in probability depends on where you start: from 0.5 it goes to 0.67, from 0.98 it barely moves.' },
    { q: 'You lower the threshold of a fitted classifier from 0.5 to 0.1. What happens?', o: ['Recall rises or stays equal; precision usually falls', 'Both recall and precision rise', 'The ROC curve moves up', 'The model has to be refitted'], a: 0, why: 'More cases are flagged, so no positive that was found is lost (recall cannot fall) while more negatives are flagged too. The ROC curve does not change: the threshold only selects a point on it.' },
    { q: 'The two-feature model has a ROC AUC of 0.97. What is the precise meaning?', o: ['97% of the test tumours are classified correctly', 'A randomly chosen malignant tumour gets a higher score than a randomly chosen benign one with probability 0.97', 'The model is 97% sure of each prediction', 'Precision and recall are both 0.97'], a: 1, why: 'AUC measures ranking over all positive–negative pairs. It says nothing about any particular threshold; the accuracy at 0.5 was 92.3%.' },
    { q: 'The same test is used in a population where the disease is ten times rarer. Which metric changes?', o: ['Recall', 'Specificity', 'Precision', 'The ROC curve'], a: 2, why: 'Recall and specificity are computed within the diseased and the healthy group, so they do not depend on the mix. Precision compares true positives with false positives, and with fewer diseased people the false positives dominate. Unit 14 has a lab on this.' }
  ]
});
