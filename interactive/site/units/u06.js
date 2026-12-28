(function () {
// rows of rounds: cells[r][c] in {0 unused, 1 train, 2 validate}; widths optional
const foldDiagram = (parent, rows, o = {}) => {
  const W = o.w || 300, rh = 16, gap = 5, lab = o.labels ? 14 : 0, H = rows.length * (rh + gap) + lab + (o.note ? 18 : 0), svg = C.S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label || 'Split diagram', style: 'display:block;width:100%;max-width:' + (o.max || 360) + 'px;height:auto' });
  const ws = o.widths || rows[0].map(() => 1), tot = ML.sum(ws);
  rows.forEach((row, r) => { let x = 0; row.forEach((v, c) => { const w = ws[c] / tot * W; const e = C.S('rect', { x: x + 1, y: lab + r * (rh + gap), width: Math.max(w - 2, 1), height: rh, rx: 2 }, svg); e.style.fill = v === 2 ? 'var(--hi)' : v === 1 ? 'var(--soft)' : 'none'; e.style.stroke = v ? 'var(--ink)' : 'var(--rule)'; e.style.strokeWidth = '1px'; if (!v) e.style.strokeDasharray = '3 3'; x += w; }); });
  if (o.labels) { let x = 0; o.labels.forEach((s, c) => { const w = ws[c] / tot * W, t = C.S('text', { x: x + w / 2, y: 10, 'text-anchor': 'middle' }, svg); t.textContent = s; t.style.cssText = 'font:500 10.5px var(--disp);fill:var(--mute)'; x += w; }); }
  if (o.note) { const t = C.S('text', { x: 0, y: H - 4 }, svg); t.textContent = o.note; t.style.cssText = 'font:400 12px var(--disp);fill:var(--mute)'; }
  parent.append(svg); return svg;
};
const kf = k => ML.range(k, r => ML.range(k, c => c === r ? 2 : 1));
C.unit('06', {
  labs: {
    async schemes({ ctl, out }) {
      const D = await C.data('u06'), $ = C.$;
      const S = { holdout: ['Hold-out 20%', n => 1], k5: ['5-fold', n => 5], k10: ['10-fold', n => 10], r5x5: ['5-fold, 5 repeats', n => 25], loo: ['Leave-one-out', n => n] };
      let n = '100', sch = 'k5';
      C.seg(ctl, { label: 'Districts available', options: [['100', '100'], ['300', '300'], ['1000', '1,000']], value: n, on: v => { n = v; draw(); } });
      C.seg(ctl, { label: 'Validation scheme', options: Object.keys(S).map(k => [k, S[k][0]]), value: sch, on: v => { sch = v; draw(); } });
      const dia = $('div'); ctl.append(dia); const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 320, x: [-46, 46], y: [0, 80], xl: 'estimated RMSE minus true RMSE, thousand dollars', yl: 'experiments (of 300)', xf: v => (v > 0 ? '+' : '') + String(v).replace('-', '−'), table: false, label: 'Histogram of the error of the cross-validation estimate' });
      const st = C.stats(out, [['b', 'Average error'], ['s', 'Spread (sd)'], ['q', '9 of 10 estimates within'], ['f', 'Model fits per estimate']]);
      function draw() {
        const d = D[n].d[sch], truth = D[n].truth, bins = {}; for (const v of d) { const b = Math.max(-45, Math.min(45, Math.round(v / 3) * 3)); bins[b] = (bins[b] || 0) + 1; }
        const xs = Object.keys(bins).map(Number).sort((a, b) => a - b), ys = xs.map(b => bins[b]);
        p.domain(null, [0, Math.max(60, Math.ceil(Math.max(...ys) / 20) * 20)]); p.clear(); p.bars(xs, ys, { w: 15, tip: i => `<b>${ys[i]}</b> experiments off by ${xs[i] - 1.5 > 0 ? '+' : ''}${xs[i] - 1.5} to ${xs[i] + 1.5 > 0 ? '+' : ''}${xs[i] + 1.5}` });
        p.vline(0, { label: `true RMSE, $${truth.toFixed(1)}k on average`, left: false });
        const sd = ML.sd(d), q = ML.quantile(d.map(Math.abs), 0.9);
        st.set('b', (ML.mean(d) >= 0 ? '+' : '−') + '$' + Math.abs(ML.mean(d)).toFixed(1) + 'k'); st.set('s', '$' + sd.toFixed(1) + 'k', C.pct(sd / truth, 0) + ' of the true error'); st.set('q', '± $' + q.toFixed(1) + 'k'); st.set('f', C.big(S[sch][1](+n)));
        dia.replaceChildren(); const k = sch === 'holdout' ? [[1, 1, 1, 1, 2]] : sch === 'k10' ? kf(10) : sch === 'loo' ? kf(12) : kf(5);
        foldDiagram(dia, k, { w: 260, max: 280, note: sch === 'holdout' ? 'one round; 80% never validated on' : sch === 'r5x5' ? 'these five rounds, repeated with 5 shuffles' : sch === 'loo' ? `… one round per district: ${C.big(+n)} rounds` : `${k.length} rounds; each district validated once`, label: S[sch][0] + ' split diagram' });
        say(sch === 'k5' ? `The folds themselves suggest a standard error of $${D[n].naive_se.toFixed(1)}k. The actual spread is <b>$${sd.toFixed(1)}k</b>.` : sch === 'holdout' ? `Only ${Math.round(+n / 5)} districts score the model, so the estimate swings widely.` : `Spread <b>$${sd.toFixed(1)}k</b>, against $${ML.sd(D[n].d.k5).toFixed(1)}k for plain 5-fold.`);
      }
      draw();
    },
    async curve({ ctl, out }) {
      const D = await C.data('u06'), L = D.lc, n = L.sizes; let which = 'forest';
      C.seg(ctl, { label: 'Model', options: [['ridge', 'Ridge regression'], ['forest', 'Random forest']], value: which, on: v => { which = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: 'training RMSE', shape: 'ln' }, { c: '--c2', label: 'validation RMSE', shape: 'ln' }, { c: '--ink', label: "Delaney's equation", shape: 'da' }]);
      const p = C.plot(out, { w: 660, h: 360, x: [28, 960], xlog: true, xt: n, y: [0, 1.6], xl: 'molecules used for training (log scale)', yl: 'RMSE, log mol/L', tf: v => v.toFixed(3), label: 'Learning curve: training and validation RMSE against training-set size' });
      const st = C.stats(out, [['g', 'Gap at 900 molecules'], ['d', 'Gain from the last doubling'], ['v', 'Validation RMSE at 900']]);
      function draw() {
        const m = L[which], lo = (a, s) => a.map((v, i) => v - s[i]), hi = (a, s) => a.map((v, i) => v + s[i]);
        p.clear(); p.band(n, lo(m.train, m.train_sd), hi(m.train, m.train_sd)); p.band(n, lo(m.valid, m.valid_sd), hi(m.valid, m.valid_sd), { c: '--c2' });
        p.line(n, m.train, { label: 'training RMSE' }); p.line(n, m.valid, { c: '--c2', label: 'validation RMSE' }); p.dots(n, m.train, { r: 4 }); p.dots(n, m.valid, { c: '--c2', r: 4 });
        p.hline(L.delaney, { dash: true, label: "Delaney's equation, " + L.delaney.toFixed(2) });
        const gap = m.valid[5] - m.train[5], gain = m.valid[4] - m.valid[5];
        st.set('g', gap.toFixed(2)); st.set('d', '−' + gain.toFixed(3), '480 → 900 molecules'); st.set('v', m.valid[5].toFixed(2));
        say(which === 'ridge' ? '<b>Bias-limited.</b> Training error rose to meet validation error. The last doubling of the data improved validation by 0.004: the model has nothing more to learn from these features.' : '<b>Variance-limited.</b> The forest nearly memorises its training molecules (0.34) and validation is still dropping by 0.07 per doubling. More data would help; so would stronger regularisation.');
      }
      draw();
    }
  },
  figs: {
    splits(el) {
      const g = C.$('div', { class: 'three' }); el.insertBefore(g, el.querySelector('figcaption'));
      const box = t => { const d = C.$('div', null, C.$('p', { class: 'ui', style: 'font:650 15px var(--disp);margin:0 0 8px', text: t })); g.append(d); return d; };
      foldDiagram(box('K-fold, shuffled'), kf(5), { note: 'rows are interchangeable' });
      const gw = [3, 1, 2, 4, 1, 2, 3, 2], held = [[0, 5], [3], [2, 6], [1, 7], [4]];
      foldDiagram(box('Group k-fold'), held.map(hs => gw.map((w, c) => hs.includes(c) ? 2 : 1)), { widths: gw, labels: 'ABCDEFGH'.split(''), note: 'A to H are patients; none is ever split' });
      foldDiagram(box('Time-series split'), ML.range(5, r => ML.range(6, c => c <= r ? 1 : c === r + 1 ? 2 : 0)), { labels: ['oldest', '', '', '', '', 'newest'], note: 'training window grows; the future stays unseen' });
    }
  },
  quiz: [
    { q: 'With 100 districts, the 5-fold estimate had a spread of $8.9k and a 20% hold-out about twice that. Why?', o: ['Hold-out trains on fewer rows', 'Hold-out scores the model on 20 districts; 5-fold scores on all 100, each exactly once', 'K-fold uses a better model', 'Hold-out is biased towards optimism'], a: 1, why: 'The noise of an error estimate shrinks with the number of rows it is averaged over. K-fold validates on every row, so it averages over five times as many. The small difference in training size matters much less.' },
    { q: 'For ridge regression on the solubility data, training and validation error have met at about 1.2. What is the sensible next step?', o: ['Collect more molecules', 'Reduce the penalty to zero', 'Use a more flexible model or better descriptors', 'Use more folds'], a: 2, why: 'Converged curves at a high error mean the model family cannot express the relationship. More rows would trace the same plateau. The forest, and even more so Delaney\'s partition-coefficient feature, show there is more signal to capture.' },
    { q: 'Each patient contributes five blood samples. Shuffled k-fold gives an AUC of 0.95, GroupKFold by patient gives 0.78. Which do you report for use on new patients?', o: ['0.95, because it uses more information', '0.78', 'The average, 0.865', 'Neither; use leave-one-out'], a: 1, why: 'With shuffled rows the model sees other samples of the very patient it is tested on and can recognise the person. A new patient has no samples in the training data, which is the situation GroupKFold reproduces.' },
    { q: 'On 143 test cases model A scores 91.0% accuracy and model B 92.4%. What can you conclude?', o: ['B is better', 'A is overfitting', 'Nothing yet: the difference is two test cases and well inside the sampling noise', 'The test set is too easy'], a: 2, why: 'The standard error of a proportion near 0.92 with n = 143 is about 2.3 points. A gap of 1.4 points is two tumours. A paired bootstrap or cross-validation on more data is needed before preferring either.' }
  ]
});
})();
