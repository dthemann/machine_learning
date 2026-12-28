(() => {
const DEC = s => Array.from(s, ch => parseInt(ch, 17));     // one image: 64 characters, base 17 (0..16)
// 8x8 image on a canvas: 'ink' = intensities 0..scale in the ink colour; 'div' = signed values, orange adds ink, blue removes it
const img = (vals, size, mode, scale) => {
  const cv = C.$('canvas', { width: 8, height: 8, style: `width:${size}px;height:${size}px;image-rendering:pixelated;border-radius:4px;background:var(--soft)` }), ctx = cv.getContext('2d'), im = ctx.createImageData(8, 8), ink = C.rgb('--ink'), neg = C.rgb('--c1'), pos = C.rgb('--c2');
  for (let i = 0; i < 64; i++) { const v = vals[i], c = mode === 'ink' ? ink : v < 0 ? neg : pos; im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = Math.max(0, Math.min(1, (mode === 'ink' ? v : Math.abs(v)) / scale)) * 255; }
  ctx.putImageData(im, 0, 0); return cv;
};
const dsvg = (px, size = 60) => `<svg width="${size}" height="${size}" viewBox="0 0 8 8" style="display:block;margin:2px auto 4px">${px.map((v, i) => v ? `<rect x="${i % 8}" y="${i >> 3}" width="1.03" height="1.03" fill="currentColor" fill-opacity="${(v / 16).toFixed(2)}"/>` : '').join('')}</svg>`;

C.unit('17', {
  labs: {
    async pca({ ctl, out }) {
      const [DG, D] = await Promise.all([C.data('digits'), C.data('u17')]), A = D.pca, cum = []; A.evr.reduce((s, v, i) => (cum[i] = s + v), 0);
      let k = 10, sel = 6;
      C.slider(ctl, { label: 'Components kept, k', min: 1, max: 64, step: 1, value: k, on: v => { k = v; draw(); } });
      const pick = C.$('div', { class: 'thumbs', role: 'group', 'aria-label': 'Test image' }); ctl.append(C.$('div', { class: 'ctlg' }, C.$('div', { class: 'row' }, C.$('span', { text: 'Test image' })), pick));
      const ths = A.demo.map((id, j) => { const b = C.$('button', { type: 'button', class: 'th', 'aria-label': 'a handwritten ' + DG.y[id], onclick() { sel = j; draw(); } }); b.append(img(DEC(DG.px[id]), 30, 'ink', 16)); pick.append(b); return b; });
      const say = C.msg(ctl);
      const top = C.$('div', { class: 'imgrow' }), rh = C.$('p', { class: 'recipe-h', text: 'The recipe: the mean image plus weighted components' }), rec = C.$('div', { class: 'recipe' }); out.append(top, rh, rec);
      const p = C.plot(out, { w: 660, h: 220, x: [0, 64], y: [0, 1.02], xl: 'number of components', yl: 'share of variance kept', yt: [0, 0.25, 0.5, 0.75, 1], yf: v => C.pct(v, 0), table: false, hover: false, label: 'Cumulative explained variance' });
      const st = C.stats(out, [['v', 'Variance kept'], ['e', 'Error of this image'], ['t', 'Error over 450 test images'], ['n', 'Numbers stored']]);
      const card = (label, el, sub) => C.$('div', { class: 'it' }, el, C.$('b', { text: label }), sub ? C.$('span', { text: sub }) : null);
      function draw() {
        const id = A.demo[sel], x = DEC(DG.px[id]), c = x.map((v, i) => v - A.mean[i]), sc = A.comps.map(v => { let s = 0; for (let i = 0; i < 64; i++) s += v[i] * c[i]; return s; });
        const xr = A.mean.map((m, i) => { let s = m; for (let j = 0; j < k; j++) s += sc[j] * A.comps[j][i]; return s; }), err = Math.sqrt(ML.mean(x.map((v, i) => (v - xr[i]) ** 2)));
        ths.forEach((b, j) => b.setAttribute('aria-pressed', String(j === sel)));
        top.replaceChildren(card('Original', img(x, 128, 'ink', 16), '64 pixel values'), card('Rebuilt', img(xr, 128, 'ink', 16), `from ${k} number${k > 1 ? 's' : ''}`), card('Difference', img(x.map((v, i) => v - xr[i]), 128, 'div', 8), 'original minus rebuilt'));
        const items = [C.$('div', { class: 'it' }, img(A.mean, 46, 'ink', 16), C.$('span', { text: 'mean' }))];
        for (let j = 0; j < 10; j++) { const mx = Math.max(...A.comps[j].map(Math.abs)); items.push(C.$('span', { class: 'op', text: sc[j] < 0 ? '−' : '+' }), C.$('div', { class: 'it' + (j < k ? '' : ' off') }, img(A.comps[j], 46, 'div', mx), C.$('span', { text: Math.abs(sc[j]).toFixed(1) + ' ×' }))); }
        if (k > 10) items.push(C.$('span', { class: 'op', text: `+ ${k - 10} more` }));
        rec.replaceChildren(...items);
        p.clear(); p.line(ML.range(65), [0, ...cum], { c: '--c1', w: 2.5 }); p.hline(0.9, { c: '--mute', w: 1, dash: true, label: '90%' }); p.vline(k, { c: '--ink', w: 1.5 }); p.marker(k, cum[k - 1]);
        st.set('v', C.pct(cum[k - 1], 0)); st.set('e', err.toFixed(2), 'RMSE in grey levels of 16'); st.set('t', A.rmse[k - 1].toFixed(2), 'RMSE in grey levels of 16'); st.set('n', `${k} of 64`);
        say(`Rebuilt image = mean image + ${k} weighted component${k > 1 ? 's' : ''}. The weights are this image's scores. ` + (k < 10 ? 'Greyed-out components are not used.' : ''));
      }
      draw();
    },
    async emb({ ctl, out }) {
      const [DG, D] = await Promise.all([C.data('digits'), C.data('u17')]), n = DG.y.length, y = Array.from(DG.y, Number), E = Object.fromEntries(D.emb.map(e => [e.id, e])), COL = [...C.CLS.slice(0, 8), '--ink', '--mute'];
      const par = { pca: 'pca', tsne: 'tsne30', umap: 'umap15' }; let method = 'pca', hi = -1;
      C.seg(ctl, { label: 'Method', options: [['pca', 'PCA'], ['tsne', 't-SNE'], ['umap', 'UMAP']], value: method, on: v => { method = v; boxT.hidden = v !== 'tsne'; boxU.hidden = v !== 'umap'; draw(); } });
      const boxT = C.$('div'), boxU = C.$('div'); boxT.hidden = boxU.hidden = true; ctl.append(boxT, boxU);
      C.seg(boxT, { label: 'Perplexity', options: [['tsne5', '5'], ['tsne30', '30'], ['tsne30b', '30, other start'], ['tsne100', '100']], value: 'tsne30', on: v => { par.tsne = v; draw(); } });
      C.seg(boxU, { label: 'Neighbours', options: [['umap5', '5'], ['umap15', '15'], ['umap50', '50'], ['umap15d', '15, min_dist 0.8']], value: 'umap15', on: v => { par.umap = v; draw(); } });
      C.seg(ctl, { label: 'Highlight one digit', options: [[-1, 'all'], ...ML.range(10, d => [d, String(d)])], value: -1, on: v => { hi = v; draw(); } });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 580, m: { l: 12, r: 12, t: 10, b: 26 }, x: [-0.03, 1.03], y: [-0.03, 1.03], xaxis: false, yaxis: false, grid: false, table: false, label: 'Two-dimensional map of 1,797 handwritten digits' });
      const st = C.stats(out, [['t', 'Neighbours kept'], ['r', 'Distances kept'], ['a', '5-NN accuracy on the map']]);
      const NOTE = { pca: 'A straight projection onto the two directions of largest variance. It keeps 28% of the variance, and most classes overlap.', tsne5: 'Each point attends to about five neighbours. The islands are ragged and some break apart.', tsne30: 'The usual default: one island per digit. The ones come in several pieces, and a few strays sit on foreign islands.', tsne30b: 'The same settings from a random start instead of a PCA start. The islands are the same. Their positions are not.',
        tsne100: 'Each point attends to about a hundred neighbours. Islands become rounder and move closer together.', umap5: 'A very local view: thin, stringy islands.', umap15: 'The usual default: compact islands with wide gaps between them.', umap50: 'Fifty neighbours: the islands contract into dense streaks, and the ones now touch the eights.', umap15d: 'A large min_dist lets points spread out. The islands are looser; the neighbours are the same.' };
      function draw() {
        const e = E[par[method]], xs = e.x.map(v => v / 999), ys = e.y.map(v => v / 999), on = i => hi < 0 || y[i] === hi, bg = ML.range(n).filter(i => !on(i)), fg = ML.range(n).filter(on), tip = i => `${dsvg(DEC(DG.px[i]))}<b>a handwritten ${y[i]}</b>`;
        p.clear(); if (bg.length) p.dots(bg.map(i => xs[i]), bg.map(i => ys[i]), { c: '--axis', r: 2.2, ring: 0, op: 0.7 });
        p.dots(fg.map(i => xs[i]), fg.map(i => ys[i]), { c: j => COL[y[fg[j]]], r: 2.7, ring: 0.5, op: 0.9, tip: j => tip(fg[j]) });
        for (let d = 0; d < 10; d++) { if (hi >= 0 && d !== hi) continue; const ix = fg.filter(i => y[i] === d), t = p.text(ML.quantile(ix.map(i => xs[i]), 0.5), ML.quantile(ix.map(i => ys[i]), 0.5), String(d), { anchor: 'middle', dy: 7 }); t.style.fontSize = '19px'; t.style.fontWeight = '700'; }
        p.text(null, null, method === 'pca' ? `→ component 1 (${C.pct(D.pca2evr[0], 0)} of the variance)   ↑ component 2 (${C.pct(D.pca2evr[1], 0)})` : 'the axes have no meaning: only neighbourhoods do', { px: p.m.l + 4, py: p.H - 8, bg: false });
        st.set('t', e.trust.toFixed(2), 'trustworthiness, 10 neighbours'); st.set('r', e.rho.toFixed(2), 'rank correlation with the 64-D distances'); st.set('a', e.knn.toFixed(3), 'in 64 dimensions: ' + D.knn64.toFixed(3));
        say(NOTE[e.id]);
      }
      draw();
    }
  },
  figs: {
    async biplot(el) {
      const B = (await C.data('u17')).bc, F = ['mean radius', 'mean texture', 'mean concave points', 'mean compactness', 'mean smoothness', 'mean fractal dimension'], K = 22;
      C.legend(el, [{ c: '--c1', label: 'benign' }, { c: '--c2', label: 'malignant' }, { c: '--ink', label: 'loading of a feature', shape: 'ln' }]);
      const p = C.plot(el, { w: 500, h: 420, x: [-7, 17], y: [-9, 13.5], xl: `component 1 (${C.pct(B.evr[0], 0)} of the variance)`, yl: `component 2 (${C.pct(B.evr[1], 0)})`, table: false, label: 'Biplot of the breast-cancer data' });
      p.dots(B.s1, B.s2, { c: i => B.mal[i] ? '--c2' : '--c1', r: 2.8, ring: 0.6, op: 0.75, tip: i => `<b>${B.mal[i] ? 'malignant' : 'benign'}</b><br>component 1: ${B.s1[i].toFixed(1)}<br>component 2: ${B.s2[i].toFixed(1)}` });
      for (const f of F) { const j = B.names.indexOf(f), x = B.l1[j] * K, y = B.l2[j] * K, a = Math.atan2(p.Y(0) - p.Y(y), p.X(x) - p.X(0)), hx = p.X(x), hy = p.Y(y), w = 5, l = 10;
        p.seg(0, 0, x, y, { c: '--ink', w: 2 }); const tri = [[hx, hy], [hx - l * Math.cos(a) + w * Math.sin(a), hy + l * Math.sin(a) + w * Math.cos(a)], [hx - l * Math.cos(a) - w * Math.sin(a), hy + l * Math.sin(a) - w * Math.cos(a)]].map(q => [p.X.inv(q[0]), p.Y.inv(q[1])]); p.poly(tri, { c: '--ink', w: 1, close: true, fill: '--ink', fop: 1 });
        p.text(x, y, f.replace('mean ', ''), { dx: 7, dy: y < 0 ? 14 : (f === 'mean smoothness' ? -5 : f === 'mean compactness' ? 12 : 4) }); }
    },
    async load(el) {
      const B = (await C.data('u17')).bc, idx = ML.range(10), n = idx.length;
      C.legend(el, [{ c: '--c1', label: 'component 1' }, { c: '--c2', label: 'component 2' }]);
      const p = C.plot(el, { w: 500, h: 420, m: { l: 150, r: 16, t: 10, b: 44 }, x: [-0.3, 0.42], xt: [-0.2, 0, 0.2, 0.4], y: [-0.6, n - 0.4], yaxis: false, xgrid: true, grid: false, xl: 'loading', table: false, label: 'Loadings of the ten mean features on components 1 and 2' });
      p.vline(0, { c: '--axis', w: 1.5 });
      idx.forEach((j, r) => { const yy = n - 1 - r; p.seg(Math.min(B.l1[j], B.l2[j], 0), yy, Math.max(B.l1[j], B.l2[j], 0), yy, { c: '--grid', w: 1.5 }); p.text(null, yy, B.names[j].replace('mean ', ''), { px: p.m.l - 10, dy: 4, anchor: 'end', bg: false }); });
      p.dots(idx.map(j => B.l1[j]), idx.map((j, r) => n - 1 - r), { c: '--c1', r: 5.5, tip: i => `<b>${B.names[idx[i]]}</b><br>loading on component 1: <b>${B.l1[idx[i]].toFixed(2)}</b>` });
      p.dots(idx.map(j => B.l2[j]), idx.map((j, r) => n - 1 - r), { c: '--c2', r: 5.5, tip: i => `<b>${B.names[idx[i]]}</b><br>loading on component 2: <b>${B.l2[idx[i]].toFixed(2)}</b>` });
    },
    async knn(el) {
      const K = (await C.data('u17')).knn;
      const p = C.plot(el, { w: 760, h: 300, x: [0.9, 70], y: [0.3, 1.02], xlog: true, xt: [1, 2, 3, 5, 10, 20, 40, 64], xl: 'number of components (log scale)', yl: 'cross-validated accuracy', yt: [0.4, 0.6, 0.8, 1], tf: v => v.toFixed(3), label: 'k-NN accuracy by number of principal components' });
      p.hline(K.full, { c: '--mute', w: 1.5, dash: true, label: 'all 64 pixels: ' + K.full.toFixed(3) }); p.line(K.k, K.acc, { c: '--c1', w: 2.5, label: 'accuracy' }); p.dots(K.k, K.acc, { c: '--c1', r: 4.5, tip: i => `<b>${K.k[i]}</b> component${K.k[i] > 1 ? 's' : ''}<br>accuracy <b>${K.acc[i].toFixed(3)}</b>` });
    }
  },
  quiz: [
    { q: 'You run PCA on customer data with annual revenue in euros and satisfaction on a scale from 1 to 5, without standardising. What will the first component be?', o: ['An equal mix of both features', 'Almost exactly the revenue axis, because its variance in its own units is far larger', 'The satisfaction axis, because it is bounded', 'It depends on the random seed'], a: 1, why: 'PCA maximises variance, and variance depends on units. In the tumour data the unstandardised first component holds 98% of the variance and consists of the two area measurements. Standardise unless all features share one unit, as pixels do.' },
    { q: 'For the digit images, 21 components keep 90% of the variance, and a 5-NN classifier on 15 components is as accurate as on all 64 pixels. How should k be chosen when PCA feeds a classifier?', o: ['Always the number for 95% of the variance', 'Always two, so the result can be plotted', 'By cross-validation, with PCA inside the pipeline and k tuned like any hyperparameter', 'As large as possible'], a: 2, why: 'A variance target is a convention. What counts for a model is its validation score, and that can saturate earlier or later than any variance threshold. PCA belongs inside the pipeline so that each fold fits its own components.' },
    { q: 'On a t-SNE map, cluster A is twice as wide as cluster B and lies far from it. What may you conclude?', o: ['A is more variable than B', 'A and B are very different from each other', 'Points inside each cluster are close neighbours in the original space; sizes and gaps carry no reliable information', 'B contains fewer points'], a: 2, why: 't-SNE optimises who is next to whom. It evens out density, so the width of an island is not a variance, and the placement of islands relative to each other changes with the random start: compare “30” and “30, other start” in the lab.' },
    { q: 'You fitted t-SNE on last month\'s customers and want to place this month\'s 500 new customers on the same map. What is the clean way?', o: ['Call transform on the fitted t-SNE', 'Refit t-SNE on the new customers alone and overlay the pictures', 'Use a method with a transform, such as PCA or UMAP, or refit on all data and accept a new map', 'Average the coordinates of the nearest old customers and call it t-SNE'], a: 2, why: 'scikit-learn\'s t-SNE has no transform: the map exists only for the points it was fitted on. Two separate fits give unrelated coordinate systems. PCA and UMAP learn a mapping that can be applied to new rows.' }
  ]
});
})();
