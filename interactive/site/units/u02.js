C.unit('02', {
  labs: {
    async scale({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bm[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]), Rtr = ML.pick(raw, tr);
      const mn = [0, 1].map(j => Math.min(...Rtr.map(r => r[j]))), mx = [0, 1].map(j => Math.max(...Rtr.map(r => r[j]))), sc = ML.scaler(Rtr);
      const T = { raw: x => x, kg: x => [x[0], x[1] / 1000], std: sc.f, mm: x => x.map((v, j) => (v - mn[j]) / (mx[j] - mn[j])) };
      let mode = 'raw', k = 7;
      C.seg(ctl, { label: 'Units for the distance', options: [['raw', 'mm and g'], ['kg', 'mm and kg'], ['std', 'standardised'], ['mm', 'min–max']], value: mode, on: v => { mode = v; draw(); } });
      C.seg(ctl, { label: 'Neighbours', options: [[1, 'k = 1'], [7, 'k = 7'], [25, 'k = 25']], value: k, on: v => { k = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [...D.names.map((s, c) => ({ c: C.CLS[c], label: s })), { c: '--mute', label: 'training' }, { c: '--mute', label: 'test', shape: 'ho' }]);
      const p = C.plot(out, { w: 660, h: 380, x: [31, 61], y: [2500, 6500], xl: 'bill length, mm', yl: 'body mass, g', grid: false, table: false, yf: v => C.big(v), label: 'k-NN decision map by bill length and body mass' }), fld = C.field(p);
      p.dots(D.bl, D.bm, { c: i => C.CLS[D.y[i]], hollow: i => !!D.test[i], r: 3.6, tip: i => `<b>${D.names[D.y[i]]}</b> ${D.test[i] ? 'test' : 'training'} bird<br>bill ${D.bl[i]} mm, mass ${C.big(D.bm[i])} g` });
      const st = C.stats(out, [['tr', 'Training accuracy'], ['te', 'Test accuracy'], ['w', 'Mass range ÷ bill range']]);
      function draw() {
        const f = T[mode], kn = ML.knn(Rtr.map(f), ML.pick(D.y, tr), 3), acc = idx => ML.acc(idx.map(i => ML.argmax(kn.proba(f(raw[i]), k))), ML.pick(D.y, idx));
        fld.draw((x, y) => kn.proba(f([x, y]), k));
        const a = f(mn), b = f(mx), ratio = (b[1] - a[1]) / (b[0] - a[0]);
        st.set('tr', C.pct(acc(tr))); st.set('te', C.pct(acc(te))); st.set('w', ratio >= 10 ? Math.round(ratio) + ' : 1' : ratio.toFixed(2) + ' : 1', 'in distance units');
        say(mode === 'raw' ? `Body mass spans <b>${Math.round(ratio)} times</b> as many distance units as bill length. Neighbours are chosen by mass alone.` : mode === 'kg' ? `Now mass spans ${ratio.toFixed(2)} units for every unit of bill length. Neighbours are chosen by bill length alone. Same birds, opposite map.` : 'Both features span a comparable range, so both influence which birds count as neighbours.');
      }
      draw();
    },
    async rows({ ctl, out }) {
      const D = await C.data('u02'), $ = C.$, S = D.stats, on = { imp: false, ratio: false, hot: false, std: false };
      const steps = [['imp', '1 Impute missing bedrooms with the training median'], ['ratio', '2 Add a feature: rooms per household'], ['hot', '3 One-hot encode ocean_proximity'], ['std', '4 Standardise the numeric columns']];
      for (const [key, label] of steps) C.check(ctl, { label, value: false, on: v => { on[key] = v; draw(); } });
      const box = $('div', { class: 'scroll' }), note = C.msg(out); out.prepend(box);
      const fmt = v => v == null ? 'missing' : Math.abs(v) >= 100 ? C.big(v) : v.toFixed(2);
      function draw() {
        let cols = ['total_rooms', 'total_bedrooms', 'households', 'median_income'], rows = D.rows.map(r => ({ v: r.slice(0, 4), cat: r[4], ch: [false, false, false, false] }));
        if (on.imp) rows.forEach(r => { if (r.v[1] == null) { r.v[1] = D.median_bedrooms; r.ch[1] = true; } });
        if (on.ratio) { cols = [...cols, 'rooms_per_household']; rows.forEach(r => { r.v.push(r.v[0] / r.v[2]); r.ch.push(true); }); }
        if (on.std) rows.forEach(r => { r.v = r.v.map((v, j) => v == null ? null : (v - S[cols[j]][0]) / S[cols[j]][1]); r.ch = r.v.map(v => v != null); });
        const head = [...cols, ...(on.hot ? D.cats.map(c => 'ocean = ' + c) : ['ocean_proximity'])];
        const tb = $('table', { class: 't' }, $('tr', null, ...head.map(h => $('th', { class: 'n', text: h }))));
        for (const r of rows) tb.append($('tr', null, ...r.v.map((v, j) => $('td', { class: 'n', text: on.std && v != null ? (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2) : fmt(v), style: (r.ch[j] ? 'background:var(--hi);color:var(--hiink);' : '') + (v == null ? 'color:var(--bad);font-style:italic;' : '') + 'font-family:var(--mono);font-size:13.5px;font-weight:500;padding-right:8px' })), ...(on.hot ? D.cats.map(c => $('td', { class: 'n', text: c === r.cat ? '1' : '0', style: 'background:var(--hi);color:var(--hiink);font-family:var(--mono);font-size:13.5px;font-weight:500;padding-right:8px' + (c === r.cat ? '' : ';opacity:.55') })) : [$('td', { class: 'n', text: r.cat, style: 'font-weight:500;font-size:13.5px' })])));
        box.replaceChildren(tb);
        const learned = []; if (on.imp) learned.push(`median of total_bedrooms = <b>${D.median_bedrooms}</b>`); if (on.hot) learned.push(`the <b>5</b> levels of ocean_proximity`); if (on.std) learned.push(`mean and sd of ${cols.length} columns, for example median_income: <b>${S.median_income[0].toFixed(2)}</b> ± <b>${S.median_income[1].toFixed(2)}</b>`);
        note(learned.length ? 'Fitted on the training rows and stored in the pipeline: ' + learned.join('; ') + '.' : 'Nothing fitted yet. One cell is missing and one column is text; most models would refuse this table.');
      }
      draw();
    },
    async leak({ ctl, out }) {
      const D = await C.data('u02'), L = D.leak;
      const sl = C.slider(ctl, { label: 'Noise columns to choose from', min: 0, max: L.length - 1, step: 1, value: 4, fmt: i => C.big(L[i].p), on: draw, hint: 'the best 20 are kept each time' });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 560, h: 320, cats: ['selection outside CV (leaky)', 'selection inside CV (clean)'], y: [0, 1], yt: [0, 0.25, 0.5, 0.75, 1], yf: v => Math.round(v * 100) + '%', yl: '5-fold CV accuracy', label: 'Cross-validated accuracy with feature selection outside and inside the loop' });
      const st = C.stats(out, [['w', 'Reported, leaky'], ['r', 'Reported, clean'], ['o', 'Optimism from the leak']]);
      function draw() {
        const d = L[sl.value]; p.clear(); p.bars([0, 1], [d.wrong, d.right], { c: i => i ? '--c1' : '--c2', w: 24, tip: i => `<b>${C.pct(i ? d.right : d.wrong)}</b> ${i ? 'inside' : 'outside'} CV` });
        p.text(0, d.wrong, C.pct(d.wrong), { anchor: 'middle', dy: -8 }); p.text(1, d.right, C.pct(d.right), { anchor: 'middle', dy: -8 });
        p.hline(D.majority, { dash: true, label: 'majority-class rate ' + C.pct(D.majority) });
        st.set('w', C.pct(d.wrong)); st.set('r', C.pct(d.right)); st.set('o', '+' + ((d.wrong - d.right) * 100).toFixed(1) + ' pts');
        say(`With <b>${C.big(d.p)}</b> noise columns, selecting on all rows reports <b>${C.pct(d.wrong)}</b> for a model that has learned nothing. There is no signal to find, so every point above the dashed line is leak.`);
      }
      draw();
    }
  },
  figs: {
    async engineer(el) {
      const D = await C.data('u02x'), R = D.engineer, col = { 'linear regression': '--c1', 'gradient boosting': '--c3' };
      C.hbars(el, { items: [...R].sort((a, b) => (a.model < b.model) - (a.model > b.model)).map(r => ({ label: `${r.model}, ${r.features}`, v: r.rmse, lo: r.rmse - r.sd, hi: r.rmse + r.sd, c: col[r.model], text: r.rmse.toFixed(1) })), domain: [0, 75], left: 300, w: 660, rowH: 28, tf: v => String(v), xl: 'cross-validated RMSE, thousand dollars (line: ± 1 sd over folds)', label: 'Error with three feature sets for two models' });
    }
  },
  quiz: [
    { q: 'You standardise the full dataset and then split it into training and test rows. What is the flaw?', o: ['Standardising changes the labels', 'The test rows contributed to the mean and sd, so the features already carry information about them', 'Standardisation must use the median', 'None: the split is still random'], a: 1, why: 'The scaler is a fitted object. Fitting it on all rows lets test data shape the training features. The effect of this particular leak is usually small, but the habit is what causes the large ones; fit preparation on training rows only, ideally inside a pipeline.' },
    { q: 'Which model gives identical predictions if you multiply one feature by 1,000?', o: ['k-nearest neighbours', 'Ridge regression', 'A decision tree', 'An SVM with an RBF kernel'], a: 2, why: 'A tree only compares a feature with a threshold, so any order-preserving rescaling moves the threshold and nothing else. Distances (k-NN, RBF kernel) and penalties on coefficients (ridge) all change with the unit.' },
    { q: 'A readmission model uses “number of follow-up calls after discharge” and reaches an AUC of 0.97. What is the most likely explanation?', o: ['Follow-up calls prevent readmission', 'The feature is recorded after or because of the outcome: target leakage', 'The model is underfitting', 'AUC is unreliable for hospitals'], a: 1, why: 'Calls are made after discharge and often because a patient is deteriorating. The value does not exist at the moment the prediction is needed, so the score will not survive deployment.' },
    { q: 'In the noise experiment, selection outside cross-validation reports 74% accuracy. Where does the excess over the 63% majority rate come from?', o: ['Logistic regression overfits 20 features', 'Among 10,000 noise columns some match the labels by chance; choosing them with all rows means they also match the validation rows', 'Five folds are too few', 'The breast-cancer labels are easy'], a: 1, why: 'The selector searched for chance agreement using every row, including those later used for validation. The agreement is then “confirmed” on rows that helped create it. Refitting the selector inside each fold removes the effect.' }
  ]
});
