C.unit('09', {
  labs: {
    async svm({ ctl, out }) {
      const D = await C.data('bc2'), n = D.y.length, raw = ML.range(n, i => [D.x1[i], D.x2[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]), sc = ML.scaler(ML.pick(raw, tr)), Z = sc.all(raw), Xtr = ML.pick(Z, tr), ytr = tr.map(i => D.y[i] ? 1 : -1);
      let kern = 'linear', timer = null;
      C.seg(ctl, { label: 'Kernel', options: [['linear', 'Linear'], ['rbf', 'RBF']], value: kern, on: v => { kern = v; draw(); } });
      const sC = C.slider(ctl, { label: 'C, price of a violation', min: -2, max: 2, step: 0.5, value: 1, log: true, fmt: v => String(+v.toPrecision(2)), on: later }), sG = C.slider(ctl, { label: 'γ, reach of a support vector (RBF)', min: -1.5, max: 1.5, step: 0.25, value: 0.56, log: true, fmt: v => String(+v.toPrecision(2)), on: later, hint: 'large γ = short reach' });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c2', label: 'malignant' }, { c: '--c1', label: 'benign' }, { c: '--ink', label: 'support vector', shape: 'ho' }, { c: '--ink', label: 'boundary', shape: 'ln' }, { c: '--ink', label: 'margin edge', shape: 'da' }]);
      const p = C.plot(out, { w: 660, h: 400, x: [7, 37], y: [-0.01, 0.3], xl: 'worst radius', yl: 'worst concave points', grid: false, table: false, hover: false, label: 'SVM decision function, margin and support vectors' }), fld = C.field(p, { res: 4 });
      const st = C.stats(out, [['sv', 'Support vectors'], ['tr', 'Training accuracy'], ['te', 'Test accuracy'], ['m', 'Margin width']]);
      function later() { clearTimeout(timer); timer = setTimeout(draw, 30); }
      function draw() {
        const Cv = sC.value, g = sG.value, m = ML.svm(Xtr, ytr, { C: Cv, kernel: kern, gamma: g, tol: 1e-3, maxIter: 60000 }), c1 = C.rgb('--c1'), c2 = C.rgb('--c2');
        fld.draw((x, y) => m.f(sc.f([x, y])), { rgba: v => { const c = v > 0 ? c2 : c1; return [c[0], c[1], c[2], 0.07 + 0.36 * Math.min(1, Math.abs(v))]; } });
        p.clear(); const sv = m.sv.map(i => tr[i]);
        p.dots(sv.map(i => D.x1[i]), sv.map(i => D.x2[i]), { c: '--ink', hollow: true, r: 6 }); p.dots(tr.map(i => D.x1[i]), tr.map(i => D.x2[i]), { c: k => ytr[k] > 0 ? '--c2' : '--c1', r: 3, ring: 1 });
        if (kern === 'linear') { const line = lev => [7, 37].map(x1 => { const z1 = (x1 - sc.mu[0]) / sc.sd[0], z2 = (lev - m.b - m.w[0] * z1) / m.w[1]; return [x1, sc.mu[1] + sc.sd[1] * z2]; }); for (const lev of [-1, 0, 1]) { const q = line(lev); p.line([q[0][0], q[1][0]], [q[0][1], q[1][1]], { c: '--ink', w: lev ? 1.5 : 2.5, dash: !!lev }); } }
        const acc = idx => ML.acc(idx.map(i => m.f(Z[i]) > 0 ? 1 : 0), idx.map(i => D.y[i]));
        st.set('sv', String(m.sv.length), 'of ' + tr.length + ' training tumours'); st.set('tr', C.pct(acc(tr))); st.set('te', C.pct(acc(te))); st.set('m', kern === 'linear' ? (2 / Math.hypot(m.w[0], m.w[1])).toFixed(2) + ' sd' : '–', kern === 'linear' ? '2 / ‖w‖' : 'not a single number for RBF');
        say(kern === 'linear' ? 'Only the ringed tumours define this line. Every other point could be removed without changing it.' : g >= 5 ? '<b>Overfitting.</b> Each support vector speaks only for its own neighbourhood.' : g <= 0.06 ? 'With a long reach the RBF boundary is almost straight.' : 'The boundary bends where the data ask for it.');
      }
      draw();
    },
    async grid({ ctl, out }) {
      const D = await C.data('u09'), nC = D.C.length, rows = ML.range(nC, i => nC - 1 - i), f = v => v >= 1 ? String(+v.toPrecision(2)) : v.toExponential(0).replace('e-', 'e−');
      let sel = [6, rows.indexOf(8)];
      const say = C.msg(ctl), st = C.stats(ctl, [['cv', 'CV accuracy'], ['tr', 'Training accuracy'], ['te', 'Test accuracy'], ['sv', 'Support vectors']]);
      const h = C.heat(out, { xs: D.gamma.map(f), ys: rows.map(i => f(D.C[i])), xl: 'γ (log scale)', yl: 'C (log scale)', lo: 0.6, hi: 1, w: 640, ch: 30, left: 70, xskip: 2, fmt: v => C.pct(v), tip: (ix, iy, v) => `<b>${C.pct(v)}</b> CV accuracy<br>C = ${f(D.C[rows[iy]])}, γ = ${f(D.gamma[ix])}`, on: (ix, iy) => { sel = [ix, iy]; draw(); } });
      const legend = C.$('div', { class: 'leg' }, C.$('span', { text: '60%' }), C.$('span', { style: `display:inline-block;width:160px;height:10px;border-radius:3px;background:linear-gradient(90deg,${ML.range(7, i => C.seq(i / 6)).join(',')})` }), C.$('span', { text: '100% CV accuracy' })); out.append(legend);
      function draw() {
        const [ix, iy] = sel, i = rows[iy], cv = D.cv[i][ix], trn = D.train[i][ix];
        h.draw(rows.map(r => D.cv[r]), sel);
        st.set('cv', C.pct(cv)); st.set('tr', C.pct(trn)); st.set('te', C.pct(D.test[i][ix])); st.set('sv', String(D.nsv[i][ix]), 'of ' + D.ntrain);
        say(`<b>C = ${f(D.C[i])}, γ = ${f(D.gamma[ix])}.</b> ` + (trn < 0.9 ? 'Underfitting: even the training tumours are poorly classified.' : trn - cv > 0.05 ? 'Overfitting: the training set is learned by heart and the folds are not.' : cv > 0.975 ? 'On the ridge: training and validation agree at a high level.' : 'A usable but not optimal setting.'));
      }
      draw();
    }
  },
  quiz: [
    { q: 'You delete a training point that lies far from the boundary on the correct side and refit the SVM. What changes?', o: ['The margin widens', 'The boundary rotates slightly', 'Nothing: only support vectors determine the solution', 'The number of support vectors falls by one'], a: 2, why: 'Points outside the margin have zero hinge loss and a zero coefficient in the solution. The same fit results without them. This is very different from logistic regression, where every point pulls on the boundary a little.' },
    { q: 'What does a very large γ do to an RBF SVM?', o: ['Makes the boundary almost linear', 'Shrinks each support vector\'s influence to its immediate surroundings, so the model memorises the training points', 'Reduces the number of support vectors', 'Has the same effect as a very small C'], a: 1, why: 'The kernel exp(−γd²) falls to zero within a short distance when γ is large. Each training point then decides only about itself: training accuracy goes to 100% and new points far from any training point receive the default class.' },
    { q: 'In the grid search the column γ = 1 shows 0.627 for every C. What is 0.627?', o: ['Random guessing between two classes', 'The share of the majority class: away from the training points the model predicts benign for everything', 'The accuracy of a linear SVM', 'A numerical failure of the solver'], a: 1, why: 'With thirty standardised features, typical squared distances are around 60, so exp(−1·60) is zero for practical purposes: no validation tumour is “near” any support vector. The decision function reduces to its bias term, which favours the larger class.' },
    { q: 'Why does the RBF SVM gain six points of accuracy from standardising the features?', o: ['Standardising removes outliers', 'The kernel depends on Euclidean distance, which unscaled features with large ranges dominate', 'The solver needs zero-mean data', 'It does not; the gain is chance'], a: 1, why: 'In the raw data the area features run into the thousands and the smoothness features are below 0.2. The distance, and with it the kernel, is then decided by a handful of large-range features. This is the same effect as for k-NN in unit 2.' }
  ]
});
