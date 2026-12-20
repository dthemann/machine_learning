C.unit('22', {
  labs: {
    async source({ ctl, out }) {
      const D = await C.data('u22'), H = D.history;
      let label = 'approved', feats = 'all', rw = false;
      C.seg(ctl, { label: 'The model learns from', options: [['approved', 'Past decisions'], ['repaid', 'Repayment']], value: label, on: v => { label = v; sync(); draw(); } });
      C.seg(ctl, { label: 'Features it may use', options: [['all', 'All, with group'], ['nogroup', 'Without group'], ['noproxy', 'Without group and postcode']], value: feats, on: v => { feats = v; draw(); } });
      const box = C.$('div'); ctl.append(box); const chk = C.check(box, { label: 'Reweigh the past decisions', value: false, on: v => { rw = v; draw(); } });
      const sync = () => { box.hidden = label !== 'approved'; if (label !== 'approved') { rw = false; chk.set(false); } };
      const say = C.msg(ctl);
      const st = C.stats(ctl, [['ratio', 'Approval ratio B / A'], ['gap', 'Gap in true positive rate'], ['auc', 'ROC AUC for repayment']]);
      const chart = C.$('div'); out.append(chart);
      C.legend(out, [{ label: 'group A', c: '--c1' }, { label: 'group B', c: '--c2' }, { label: 'the bank’s past decisions (tick)', c: '--ink', shape: 'ln' }]);
      function draw() {
        const M = D.models[`${label}-${feats}${rw ? '-rw' : ''}`];
        chart.replaceChildren();
        C.hbars(chart, { items: [
          { label: 'A: approved', v: M.A.sel, tick: H.A.approved, c: '--c1', text: C.pct(M.A.sel) }, { label: 'B: approved', v: M.B.sel, tick: H.B.approved, c: '--c2', text: C.pct(M.B.sel) },
          { label: 'A: repayers approved', v: M.A.tpr, tick: H.A.tpr, c: '--c1', text: C.pct(M.A.tpr) }, { label: 'B: repayers approved', v: M.B.tpr, tick: H.B.tpr, c: '--c2', text: C.pct(M.B.tpr) },
          { label: 'A: approved who repay', v: M.A.ppv, tick: H.A.ppv, c: '--c1', text: C.pct(M.A.ppv) }, { label: 'B: approved who repay', v: M.B.ppv, tick: H.B.ppv, c: '--c2', text: C.pct(M.B.ppv) }],
          domain: [0, 1], left: 190, w: 640, rowH: 30, tf: v => Math.round(v * 100) + '%', xl: 'share, on 2,400 test applicants', label: 'Approval rates and error rates per group' });
        const ratio = M.B.sel / M.A.sel, gap = M.A.tpr - M.B.tpr;
        st.set('ratio', ratio.toFixed(2), ratio < 0.8 ? 'below the four-fifths line' : 'above the four-fifths line', ratio < 0.8 ? 'bad' : '');
        st.set('gap', (gap * 100).toFixed(1), `points: ${C.pct(M.A.tpr, 0)} against ${C.pct(M.B.tpr, 0)}`, gap > 0.15 ? 'bad' : '');
        st.set('auc', M.auc.toFixed(3), 'how well the score ranks actual repayment');
        say(label === 'approved' && !rw && feats !== 'noproxy' ? `The model has learned the penalty${feats === 'nogroup' ? ' through the postcode, although the group column is gone' : ''}: group B is approved <b>${C.pct(M.B.sel, 0)}</b> of the time, group A <b>${C.pct(M.A.sel, 0)}</b>.`
          : rw ? `Reweighing makes approval and group unrelated in the training data. Approval rates: <b>${C.pct(M.A.sel, 0)}</b> and <b>${C.pct(M.B.sel, 0)}</b>.`
          : label === 'repaid' ? `Trained on repayment, the gap reflects the difference in finances: approval <b>${C.pct(M.A.sel, 0)}</b> against <b>${C.pct(M.B.sel, 0)}</b>, precision nearly equal.`
          : `Without group and postcode, part of the penalty remains, because the target itself contains it.`);
      }
      sync(); draw();
    },
    async thresholds({ ctl, out }) {
      const D = await C.data('u22'), H = D.hist, NB = 200, G = ['A', 'B'];
      // counts at or above each bin edge, per group and outcome
      const tail = {}; for (const g of G) { tail[g] = {}; for (const v of ['0', '1']) { const h = H[g][v], t = new Array(NB + 1).fill(0); for (let b = NB - 1; b >= 0; b--) t[b] = t[b + 1] + h[b]; tail[g][v] = t; } }
      const at = (g, thr) => { const b = Math.min(NB, Math.max(0, Math.round(thr * NB))), P = tail[g]['1'][0], N = tail[g]['0'][0], tp = tail[g]['1'][b], fp = tail[g]['0'][b]; return { P, N, tp, fp, sel: (tp + fp) / (P + N), tpr: tp / P, fpr: fp / N, ppv: tp + fp ? tp / (tp + fp) : NaN }; };
      const find = (g, fn, target) => { let best = 0.5, bd = 1e9; for (let b = 0; b <= NB; b++) { const d = Math.abs(fn(at(g, b / NB)) - target); if (d < bd) { bd = d; best = b / NB; } } return best; };
      const sA = C.slider(ctl, { label: 'Threshold for group A', min: 0.3, max: 0.99, step: 0.005, value: 0.77, fmt: v => v.toFixed(3), on: draw }), sB = C.slider(ctl, { label: 'Threshold for group B', min: 0.3, max: 0.99, step: 0.005, value: 0.77, fmt: v => v.toFixed(3), on: draw });
      const bt = C.$('div', { class: 'btns', style: 'display:flex;flex-wrap:wrap;gap:6px' }); ctl.append(bt);
      C.button(bt, { label: 'Same threshold', on: () => { sB.set(sA.value); draw(); } });
      C.button(bt, { label: 'Equal approval rates', on: () => { sB.set(find('B', r => r.sel, at('A', sA.value).sel)); draw(); } });
      C.button(bt, { label: 'Equal opportunity', on: () => { sB.set(find('B', r => r.tpr, at('A', sA.value).tpr)); draw(); } });
      C.button(bt, { label: 'Equal precision', on: () => { sB.set(find('B', r => r.ppv, at('A', sA.value).ppv)); draw(); } });
      const say = C.msg(ctl);
      const st = C.stats(ctl, [['def', 'Approved loans that default'], ['rej', 'Repayers turned down']]);
      const two = C.$('div', { class: 'two' }), tb = C.$('div'), pl = C.$('div'); two.append(tb, pl); out.append(two);
      const p = C.plot(pl, { w: 420, h: 400, x: [0, 1], y: [0, 1], xf: v => Math.round(v * 100) + '%', yf: v => Math.round(v * 100) + '%', xl: 'defaulters approved (false positive rate)', yl: 'repayers approved (true positive rate)', label: 'ROC curve per group' });
      const roc = {}; for (const g of G) { roc[g] = { x: [], y: [] }; for (let b = NB; b >= 0; b--) { const r = at(g, b / NB); roc[g].x.push(r.fpr); roc[g].y.push(r.tpr); } }
      C.legend(pl, [{ label: 'group A', c: '--c1' }, { label: 'group B', c: '--c2' }]);
      function draw() {
        const r = { A: at('A', sA.value), B: at('B', sB.value) }, row = (lab, f, fmt = v => C.pct(v)) => `<tr><td>${lab}</td><td>${fmt(f(r.A))}</td><td>${fmt(f(r.B))}</td><td>${(Math.abs(f(r.A) - f(r.B)) * 100).toFixed(1)}</td></tr>`;
        tb.innerHTML = `<table class="t"><tr><th>Per group</th><th>A</th><th>B</th><th>Gap, points</th></tr>${row('Approval rate', x => x.sel)}${row('Repayers approved (TPR)', x => x.tpr)}${row('Defaulters approved (FPR)', x => x.fpr)}${row('Approved who repay (PPV)', x => x.ppv)}<tr><td>Applicants</td><td>${C.big(r.A.P + r.A.N)}</td><td>${C.big(r.B.P + r.B.N)}</td><td></td></tr></table>`;
        p.clear(); p.seg(0, 0, 1, 1, { c: '--axis', w: 1, dash: true });
        for (const [g, c] of [['A', '--c1'], ['B', '--c2']]) { p.line(roc[g].x, roc[g].y, { label: 'group ' + g, c }); p.dots([r[g].fpr], [r[g].tpr], { c, r: 7, tip: () => `<b>Group ${g}</b>, threshold ${(g === 'A' ? sA : sB).value.toFixed(3)}<br>TPR ${C.pct(r[g].tpr)} · FPR ${C.pct(r[g].fpr)}` }); }
        const def = r.A.fp + r.B.fp, rej = (r.A.P - r.A.tp) + (r.B.P - r.B.tp);
        st.set('def', C.big(def), `of ${C.big(r.A.tp + r.A.fp + r.B.tp + r.B.fp)} approvals`); st.set('rej', C.big(rej), `of ${C.big(r.A.P + r.B.P)} who would repay`);
        say(`A good applicant is turned down <b>${C.pct(1 - r.A.tpr, 0)}</b> of the time in group A and <b>${C.pct(1 - r.B.tpr, 0)}</b> in group B. An approval is right <b>${C.pct(r.A.ppv, 0)}</b> and <b>${C.pct(r.B.ppv, 0)}</b> of the time.`);
      }
      draw();
    }
  },
  quiz: [
    { q: 'A model trained on past hiring decisions does not see the applicants’ sex. Is it therefore free of the sex bias in those decisions?', o: ['Yes, it cannot use what it does not see', 'Not necessarily: other features can stand in for sex, and the labels themselves contain the bias', 'Only if the data set is large', 'Only for linear models'], a: 1, why: 'Removing the attribute (“fairness through unawareness”) leaves proxies such as the postcode in this unit, and the target still encodes the old decisions. In the lab, removing the group changed the approval rates by less than half a point.' },
    { q: 'Two groups repay at 86% and 80%. A model is calibrated in both groups and approves with one threshold. What do you expect?', o: ['All fairness measures are equal', 'Equal true and false positive rates, unequal precision', 'Roughly equal precision, but unequal true and false positive rates', 'Equal selection rates'], a: 2, why: 'With different base rates, a calibrated score and one threshold give similar precision, while the error rates differ (here a TPR of 0.86 against 0.77). The identity FPR = p/(1 − p) · (1 − PPV)/PPV · TPR shows why not everything can be equal.' },
    { q: 'Which criterion fits a model that decides who is invited to a free screening programme?', o: ['Equal selection rates', 'Equal true positive rates: those who need screening get the same chance in every group', 'Equal precision', 'The overall accuracy'], a: 1, why: 'The benefit should reach those who need it. Equal true positive rates (equal opportunity) mean that a person who would benefit has the same chance of an invitation, whatever their group.' },
    { q: 'Reweighing gives approved applicants of group B a weight of 1.25 and rejected ones a weight of 0.60. What does this achieve?', o: ['The model ignores group B', 'In the weighted training data, approval and group become unrelated', 'The model becomes calibrated', 'The postcode is removed'], a: 1, why: 'The weights P(group) · P(label) / P(group and label) make every combination as common as it would be if group and label were independent. The model can then no longer learn the old penalty from the label.' }
  ]
});
