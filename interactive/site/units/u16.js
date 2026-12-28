(() => {
// colour index per cluster: clusters take the colour of the class they mostly contain (greedy), remaining clusters get the next free colours
const match = (lab, y, k) => {
  const col = Array(k).fill(-1); if (!y) return ML.range(k);
  const cnt = ML.range(k, () => [0, 0, 0]); lab.forEach((c, i) => { if (c >= 0) cnt[c][y[i]]++; });
  const pairs = []; cnt.forEach((r, c) => r.forEach((v, s) => pairs.push([v, c, s]))); pairs.sort((a, b) => b[0] - a[0]); const used = new Set();
  for (const [v, c, s] of pairs) if (v > 0 && col[c] < 0 && !used.has(s)) { col[c] = s; used.add(s); }
  let nx = 0; for (let c = 0; c < k; c++) if (col[c] < 0) { while (used.has(nx)) nx++; col[c] = nx; used.add(nx); }
  return col;
};
const SP = ['Adelie', 'Chinstrap', 'Gentoo'];

C.unit('16', {
  labs: {
    async kmeans({ ctl, out }) {
      const P = await C.data('penguins'), N = P.bl.length, rr = ML.rng(11);
      const sets = { peng: P.bl.map((v, i) => [v, P.bm[i]]), rand: ML.range(N, () => [32 + rr() * 28, 2700 + rr() * 3600]) };
      let mode = 'peng', k = 3, std = true, showSp = false, seed = 1, Xr, Z, sc, cen, lab, iter, phase, done, trail, timer = null, best;
      C.seg(ctl, { label: 'Data', options: [['peng', 'Penguins'], ['rand', 'Random points']], value: mode, on: v => { mode = v; restart(true); } });
      C.slider(ctl, { label: 'Number of clusters k', min: 2, max: 6, step: 1, value: 3, on: v => { k = v; restart(true); } });
      C.check(ctl, { label: 'Standardise both features first', value: true, on: v => { std = v; restart(true); } });
      C.check(ctl, { label: 'Colour the points by species', value: false, on: v => { showSp = v; draw(); } });
      const row = C.$('div', { class: 'ctlg' }); ctl.append(row);
      C.button(row, { label: 'Step', pri: true, on: () => { stop(); step(); draw(); } }); C.button(row, { label: 'Run', on: run }); C.button(row, { label: 'New start', on: () => { seed++; restart(false); } });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 420, x: [30, 62], y: [2500, 6500], xl: 'bill length, mm', yl: 'body mass, g', grid: false, table: false, hover: false, label: 'k-means step by step' }), fld = C.field(p, { res: 4 });
      const st = C.stats(out, [['it', 'Iteration'], ['in', 'Inertia'], ['si', 'Silhouette'], ['ar', 'Agreement with species (ARI)']]);
      const toZ = x => std ? sc.f(x) : x, toRaw = z => std ? z.map((v, j) => v * sc.sd[j] + sc.mu[j]) : z;
      function stop() { if (timer) { clearInterval(timer); timer = null; } }
      function restart(newData) {
        stop(); Xr = sets[mode]; sc = ML.scaler(Xr); Z = std ? sc.all(Xr) : Xr;
        if (newData) { best = Infinity; for (let s = 1; s <= 20; s++) best = Math.min(best, ML.kmeans(Z, k, s).inertia); }
        const rnd = ML.rng(seed * 7919 + k); cen = ML.perm(N, rnd).slice(0, k).map(i => [...Z[i]]); lab = null; iter = 0; phase = 0; done = false; trail = [cen.map(c => [...c])]; draw();
      }
      function step() {
        if (done) return;
        if (phase === 0) { const nl = ML.kmeansAssign(Z, cen); if (lab && nl.every((v, i) => v === lab[i])) done = true; lab = nl; phase = 1; }
        else { cen = ML.kmeansUpdate(Z, lab, cen); trail.push(cen.map(c => [...c])); phase = 0; iter++; }
      }
      function run() { stop(); if (done) return; if (matchMedia('(prefers-reduced-motion: reduce)').matches) { while (!done) step(); draw(); return; } timer = setInterval(() => { step(); draw(); if (done) stop(); }, 320); }
      function draw() {
        const y = mode === 'peng' ? P.y : null, col = lab ? match(lab, y, k) : ML.range(k), cols = col.map(c => C.CLS[c]);
        fld.draw((x, yy) => { const z = toZ([x, yy]); let b = 0, bd = Infinity; for (let c = 0; c < k; c++) { const d = ML.d2(z, cen[c]); if (d < bd) { bd = d; b = c; } } const v = Array(k).fill(0); v[b] = 1; return v; }, { colors: cols, a0: 0.14, a1: 0.14 });
        p.clear(); p.dots(Xr.map(r => r[0]), Xr.map(r => r[1]), { c: i => showSp && y ? C.CLS[y[i]] : lab ? cols[lab[i]] : '--mute', r: 3.3, ring: 0.8 });
        for (let c = 0; c < k; c++) { const path = trail.map(t => toRaw(t[c])); if (path.length > 1) p.line(path.map(v => v[0]), path.map(v => v[1]), { c: '--ink', w: 1.5 }); const m = toRaw(cen[c]); p.marker(m[0], m[1]); }
        if (mode === 'rand') p.text(null, null, 'simulated: uniform random points', { px: p.m.l + 10, py: p.m.t + 16 });
        const J = lab ? ML.inertia(Z, lab, cen) : NaN, sil = lab ? ML.silhouette(Z, lab).mean : NaN;
        st.set('it', String(iter), done ? 'converged' : phase === 1 ? 'points assigned, centres not yet moved' : lab ? 'centres moved' : 'random start'); st.set('in', lab ? (J >= 1000 ? C.big(J) : J.toFixed(1)) : '–', std ? 'in standardised units' : 'in mm² and g²');
        st.set('si', lab ? sil.toFixed(2) : '–'); st.set('ar', lab && y ? ML.ari(lab, y).toFixed(2) : '–', y ? '' : 'random points have no species');
        const fmtJ = v => v >= 1000 ? C.big(v) : v.toFixed(1);
        say(!lab ? `${k} randomly chosen points serve as the starting centres. Press Step: every point joins its nearest centre.`
          : done ? `<b>Converged after ${iter} iteration${iter === 1 ? '' : 's'}.</b> ` + (J > best * 1.005 ? `This start ended in a worse solution: inertia ${fmtJ(J)}, against ${fmtJ(best)} for the best of 20 other starts. Libraries therefore run several starts and keep the best.` : `No other of 20 starts found a lower inertia.`) + (mode === 'rand' ? ` These points are uniform random numbers, and k-means still returns ${k} tidy groups.` : '')
          : phase === 1 ? '<b>Assignment.</b> Each point took the colour of its nearest centre. Next, the centres move to the mean of their points.' : '<b>Update.</b> Each centre moved to the mean of its cluster. Next, the points are assigned again.');
      }
      restart(true);
    },
    async dend({ ctl, out }) {
      const D = (await C.data('u16')).dend, n = D.leaves.length, top = D.h[n - 2]; let k = 3;
      C.slider(ctl, { label: 'Number of clusters', min: 1, max: 8, step: 1, value: 3, on: v => { k = v; draw(); } });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 760, h: 420, m: { l: 62, r: 12, t: 12, b: 62 }, x: [0, n * 10], y: [0, top * 1.07], xaxis: false, yl: 'merge distance (Ward)', table: false, hover: false, label: 'Dendrogram of 60 penguins' });
      const st = C.stats(out, [['k', 'Clusters'], ['a', 'Agreement with species (ARI)'], ['b', 'Agreement with species and sex (ARI)']]);
      const clusters = k => { const par = new Int32Array(2 * n - 1).fill(-1); for (let t = 0; t < n - k; t++) { par[D.a[t]] = n + t; par[D.b[t]] = n + t; } return ML.range(n, i => { while (par[i] >= 0) i = par[i]; return i; }); };
      function draw() {
        p.clear(); const cl = clusters(k), cut = k === 1 ? top * 1.035 : (D.h[n - k] + D.h[n - k - 1]) / 2, order = []; D.leaves.forEach(id => { if (!order.includes(cl[id])) order.push(cl[id]); });
        const colOf = id => C.CLS[order.indexOf(cl[id])];
        D.icoord.forEach((xs, q) => { const ys = D.dcoord[q], below = ys[1] < cut, leaf = D.leaves[Math.min(n - 1, Math.floor((xs[0] + xs[3]) / 20))]; p.line(xs, ys, { c: below ? colOf(leaf) : '--mute', w: below ? 2 : 1.5 }); });
        p.hline(cut, { c: '--ink', dash: true, label: k === 1 ? 'no cut: one cluster' : `cut: ${k} clusters` });
        p.dots(ML.range(n, i => 10 * i + 5), Array(n).fill(0), { c: i => colOf(D.leaves[i]), r: 4, ring: 1 });
        D.leaves.forEach((id, i) => { p.text(10 * i + 5, 0, 'ACG'[D.species[id]], { dy: 21, anchor: 'middle', bg: false }).style.fontSize = '10px'; p.text(10 * i + 5, 0, 'fm'[D.sex[id]], { dy: 35, anchor: 'middle', bg: false }).style.fontSize = '10px'; });
        p.text(null, 0, 'species', { px: p.m.l - 8, dy: 21, anchor: 'end', bg: false }); p.text(null, 0, 'sex', { px: p.m.l - 8, dy: 36, anchor: 'end', bg: false });
        st.set('k', String(k), k === 1 ? '' : 'cut at a distance of ' + cut.toFixed(1)); st.set('a', k === 1 ? '–' : ML.ari(cl, D.species).toFixed(2)); st.set('b', k === 1 ? '–' : ML.ari(cl, D.species.map((s, i) => s * 2 + D.sex[i])).toFixed(2));
        const comp = order.map(c => { const cnt = [0, 0, 0]; cl.forEach((v, id) => { if (v === c) cnt[D.species[id]]++; }); return cnt.map((v, s) => v ? `${v} ${SP[s]}` : '').filter(Boolean).join(' + '); });
        say(k === 1 ? 'Without a cut, all 60 birds form one cluster.' : `<b>From left to right:</b> ${comp.join(' · ')}.`);
      }
      draw();
    },
    async map({ ctl, out }) {
      const M = (await C.data('u16')).map, n = M.lat.length, q = Math.PI / 180, XY = M.lat.map((la, i) => [(M.lon[i] + 119.5) * 111.32 * Math.cos(37 * q), (la - 37) * 110.57]);
      let method = 'db', eps = 20, minPts = 15, k = 6;
      C.seg(ctl, { label: 'Method', options: [['db', 'DBSCAN'], ['km', 'k-means']], value: method, on: v => { method = v; boxD.hidden = v !== 'db'; boxK.hidden = v !== 'km'; draw(); } });
      const boxD = C.$('div'), boxK = C.$('div'); boxK.hidden = true; ctl.append(boxD, boxK);
      C.slider(boxD, { label: 'Radius eps', min: 4, max: 40, step: 1, value: eps, fmt: v => v + ' km', on: v => { eps = v; draw(); } });
      C.slider(boxD, { label: 'Minimum districts within the radius', min: 3, max: 30, step: 1, value: minPts, on: v => { minPts = v; draw(); } });
      C.slider(boxK, { label: 'Number of clusters k', min: 2, max: 12, step: 1, value: k, on: v => { k = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: 'largest clusters, by size' }, { c: '--ink', label: 'smaller clusters' }, { c: '--axis', label: 'noise' }]);
      const p = C.plot(out, { w: 600, h: 640, m: { l: 52, r: 14, t: 10, b: 44 }, x: [-124.7, -114], y: [32.3, 42.2], xl: 'longitude', yl: 'latitude', xt: [-124, -122, -120, -118, -116], xf: v => Math.abs(v) + '° W', yf: v => v + '° N', grid: false, table: false, hover: false, label: 'Map of clustered census districts' });
      const st = C.stats(out, [['k', 'Clusters'], ['n', 'Noise'], ['l', 'Largest cluster']]);
      const cities = [['Los Angeles', 34.05, -118.24, -1], ['San Diego', 32.72, -117.16, -1], ['San Francisco', 37.77, -122.42, -1], ['Sacramento', 38.58, -121.49, 1], ['Fresno', 36.74, -119.79, 1]];
      function draw() {
        let lab, nc;
        if (method === 'db') { const d = ML.dbscanGeo(M.lat, M.lon, eps, minPts); lab = d.lab; nc = d.k; } else { const r = ML.kmeans(XY, k, 3); lab = r.lab; nc = k; }
        const size = Array(nc).fill(0); let noise = 0; lab.forEach(l => { if (l < 0) noise++; else size[l]++; }); const rank = ML.range(nc).sort((a, b) => size[b] - size[a]), pos = []; rank.forEach((c, i) => { pos[c] = i; });
        p.clear(); p.dots(M.lon, M.lat, { c: i => lab[i] < 0 ? '--axis' : pos[lab[i]] < 8 ? C.CLS[pos[lab[i]]] : '--ink', r: i => lab[i] < 0 ? 1.5 : 2.3, ring: 0, op: i => lab[i] < 0 ? 0.9 : pos[lab[i]] < 8 ? 0.85 : 0.6 });
        for (const [name, la, lo, side] of cities) p.text(lo, la, name, { dx: side * 16, dy: 4, anchor: side < 0 ? 'end' : 'start' });
        const big = nc ? size[rank[0]] / n : 0;
        st.set('k', String(nc)); st.set('n', C.pct(noise / n, 0), C.big(noise) + ' of ' + C.big(n) + ' districts'); st.set('l', nc ? C.pct(big, 0) : '–', nc ? 'of all districts' : '');
        say(method === 'km' ? `k-means assigns every district to one of ${k} regions. Dense cities and empty desert share a cluster, and no district is noise.`
          : nc === 0 ? 'No district has enough neighbours within the radius: everything is noise.'
          : noise / n > 0.4 ? `<b>Mostly noise.</b> Only the densest city cores have ${minPts} districts within ${eps} km in this sample.`
          : big > 0.5 ? `<b>Chained together.</b> One cluster holds ${C.pct(big, 0)} of all districts: at ${eps} km, neighbouring metropolitan areas are linked through the suburbs between them.`
          : `${nc} dense areas. ${C.pct(noise / n, 0)} of the districts, mostly rural, stay unassigned.`);
      }
      draw();
    },
    async anomaly({ ctl, out }) {
      const D = await C.data('u16a'), GX = D.grid.x, GY = D.grid.y, nx = GX.length, ny = GY.length, CODE = '0123456789abcdefghijklmnopqrstuvwxyz';
      const NAME = { iforest: 'Isolation forest', lof: 'Local outlier factor', knn: 'Distance to 10th neighbour', mahal: 'Robust Mahalanobis' };
      let det = 'iforest', di = 0, share = 3;
      C.seg(ctl, { label: 'Detector', options: [['iforest', 'Isolation forest'], ['lof', 'LOF'], ['knn', 'k-NN distance'], ['mahal', 'Mahalanobis']], value: det, on: v => { det = v; draw(); } });
      C.slider(ctl, { label: 'Flag the most unusual', min: 1, max: 15, step: 1, value: share, fmt: v => v + '% of tumours', on: v => { share = v; draw(); } });
      C.button(ctl, { label: 'Draw ten other malignant tumours', on: () => { di = (di + 1) % D.draws.length; draw(); } });
      const say = C.msg(ctl), st = C.stats(ctl, [['flag', 'Tumours flagged'], ['hit', 'Malignant among them'], ['ap', 'Average precision of the ranking']]);
      const p = C.plot(out, { w: 620, h: 540, x: [-3.4, 4.6], y: [-2.6, 5], xl: 'worst area (logged, standardised)', yl: 'worst concave points (logged, standardised)', grid: false, table: false, label: 'Anomaly scores of a detector over two tumour measurements' }), fld = C.field(p, { res: 4 });
      C.legend(out, [{ label: 'benign', c: '--c1' }, { label: 'malignant', c: '--c2' }, { label: 'flagged for review', c: '--ink', shape: 'ho' }, { label: 'stronger tint: more unusual', c: C.seq(0.85) }]);
      const cell = (x, y) => { const i = Math.round((x - GX[0]) / (GX[1] - GX[0])), j = Math.round((y - GY[0]) / (GY[1] - GY[0])); return i < 0 || j < 0 || i >= nx || j >= ny ? 0 : j * nx + i; };
      function draw() {
        const R = D.draws[di], S = R.det[det], g = S.grid, n = S.s.length, k = Math.max(1, Math.round(n * share / 100));
        fld.draw((x, y) => CODE.indexOf(g[cell(x, y)]) / 35, { rgba: t => { const q = Math.floor(t * 8) / 8, c = C.seqRGB(q); return [c[0], c[1], c[2], 0.04 + 0.62 * q * q]; } });
        const order = S.s.map((v, i) => i).sort((a, b) => S.s[b] - S.s[a]), flag = new Set(order.slice(0, k)), mal = Array.from(R.mal, Number);
        const hits = order.slice(0, k).filter(i => mal[i]).length;
        p.clear();
        const idx = S.s.map((v, i) => i), ben = idx.filter(i => !mal[i]), bad = idx.filter(i => mal[i]);
        p.dots(ben.map(i => R.x[i]), ben.map(i => R.y[i]), { c: '--c1', r: 3.2, tip: j => `benign tumour<br>score rank ${order.indexOf(ben[j]) + 1} of ${n}` });
        const fl = [...flag]; p.dots(fl.map(i => R.x[i]), fl.map(i => R.y[i]), { c: '--ink', r: 7, hollow: true });
        p.dots(bad.map(i => R.x[i]), bad.map(i => R.y[i]), { c: '--c2', r: 5, tip: j => `<b>malignant</b><br>score rank ${order.indexOf(bad[j]) + 1} of ${n}` });
        st.set('flag', String(k), `${share}% of ${n}`); st.set('hit', `${hits} of 10`, `precision ${C.pct(hits / k, 0)} · random: ${C.pct(10 / n, 1)}`, hits >= 5 ? 'good' : hits <= 1 ? 'bad' : '');
        st.set('ap', S.ap.toFixed(2), 'random order: 0.03');
        say(`${NAME[det]}, draw ${di + 1} of ${D.draws.length}: the ${k} most unusual tumours include <b>${hits}</b> of the 10 malignant ones.`);
      }
      draw();
    }
  },
  figs: {
    async choose(el) {
      const D = await C.data('u16'), ch = D.choose, ks = ch.map(d => d.k), row = C.$('div', { class: 'three' }), cap = el.querySelector('figcaption'); el.insertBefore(row, cap);
      const mk = (title, xs, ys, yr, fmt, note) => { const box = C.$('div'); row.append(box); const p = C.plot(box, { w: 300, h: 240, m: { l: 50, r: 12, t: 26, b: 40 }, x: [0.6, 8.4], y: yr, xl: 'number of clusters k', xt: [1, 2, 3, 4, 5, 6, 7, 8], yf: fmt, table: false, minw: 220, label: title }); p.line(xs, ys, { c: '--c1', w: 2 }); p.dots(xs, ys, { c: '--c1', r: 4, tip: i => `k = <b>${xs[i]}</b><br>${title.toLowerCase()} <b>${fmt(ys[i])}</b>` }); p.text(null, null, title, { px: p.m.l, py: 14, cls: 'ttl' }); if (note) note(p); return p; };
      mk('Inertia', [1, ...ks], [D.inertia1, ...ch.map(d => d.inertia)], [0, 1400], v => C.big(v));
      mk('Silhouette', ks, ch.map(d => d.sil), [0.2, 0.6], v => v.toFixed(2), p => p.text(2, ch[0].sil, 'highest at 2', { dx: 8, dy: 4 }));
      mk('Stability', ks, ch.map(d => d.stab), [0.6, 1.1], v => v.toFixed(2), p => { for (const d of ch) if (d.stab > 0.95) p.text(d.k, d.stab, String(d.k), { dy: -9, anchor: 'middle' }); });
    },
    async gmm(el) {
      const G = (await C.data('u16')).gmm, col = match(G.lab, G.y, 3), cols = col.map(c => C.CLS[c]);
      C.legend(el, [0, 1, 2].map(s => ({ c: C.CLS[s], label: `component that is mostly ${SP[s]}` })).concat([{ c: '--mute', label: 'below 90% probability', shape: 'ho' }]));
      const p = C.plot(el, { w: 500, h: 380, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', grid: false, table: false, label: 'Gaussian mixture on two penguin measurements' });
      p.dots(G.bl, G.bd, { c: i => cols[G.lab[i]], r: 3.2, ring: 0.8, hollow: i => G.maxp[i] < 0.9, tip: i => `<b>${SP[G.y[i]]}</b><br>component ${G.lab[i] + 1} with probability ${C.pct(G.maxp[i], 0)}` });
      G.means.forEach((m, c) => { p.ellipse(m, G.covs[c], 2, { c: cols[c] }); p.marker(m[0], m[1], { r: 5 }); });
    },
    async bic(el) {
      const G = (await C.data('u16')).gmm, ks = [1, 2, 3, 4, 5, 6], best = G.bic.indexOf(Math.min(...G.bic));
      const p = C.plot(el, { w: 500, h: 380, x: [0.6, 6.4], y: [1650, 1950], xl: 'number of components', yl: 'BIC', xt: ks, label: 'BIC by number of mixture components', tf: v => String(Math.round(v)) });
      p.line(ks, G.bic, { c: '--c1', w: 2, label: 'BIC' }); p.dots(ks, G.bic, { c: '--c1', r: 4.5, tip: i => `<b>${ks[i]}</b> component${i ? 's' : ''}<br>BIC <b>${C.big(G.bic[i])}</b>` }); p.marker(ks[best], G.bic[best]); p.text(ks[best], G.bic[best], 'minimum: ' + C.big(G.bic[best]), { dy: -14, anchor: 'middle' });
    }
  },
  quiz: [
    { q: 'You run k-means on customers with two features: annual revenue in euros and number of orders per year. The clusters turn out to be pure revenue bands. Why?', o: ['k-means can only use one feature', 'Euclidean distance is dominated by the feature with the largest numeric spread, so revenue decides every assignment', 'The number of clusters was too small', 'Orders per year is a count and cannot be clustered'], a: 1, why: 'A difference of 10,000 euros outweighs any difference in order counts. Standardise the features, or transform them, so that each contributes on a comparable scale. In the first lab, unticking “standardise” turns the clusters into bands of body mass for the same reason.' },
    { q: 'For the penguins the silhouette is highest at k = 2, yet there are three species. What is the right reading?', o: ['The silhouette is wrong', 'There are really only two species', 'Two groups are the most clearly separated structure in this geometry; whether two, three or six clusters are right depends on the purpose', 'k-means failed to converge'], a: 2, why: 'The silhouette answers a geometric question, and the gap between Gentoo and the two smaller species is the widest in the data. Three clusters approximate species and six approximate species and sex. An index cannot decide which level is useful.' },
    { q: 'On four penguin measurements a Gaussian mixture reaches an ARI of 0.96 against the species, k-means 0.80. Which property of the data explains the difference?', o: ['The mixture uses the species labels', 'The species form elongated, correlated clouds, which full covariance matrices model and round k-means clusters cut', 'k-means was not standardised', 'Mixtures always beat k-means'], a: 1, why: 'Within a species, bigger birds have longer bills, longer flippers and more mass, so each species is a stretched ellipsoid. A mixture with full covariances fits that shape. k-means measures plain Euclidean distance to a centre and splits such clouds. With round clusters the two methods would agree.' },
    { q: 'k-means with k = 3 on uniformly random points returns three neat groups with a silhouette near 0.4. What follows?', o: ['The random data contain three clusters', 'A silhouette of 0.4 proves structure', 'Clustering algorithms return clusters whether or not groups exist; a result needs stability and usefulness before it counts as a finding', 'k should be increased until the silhouette falls'], a: 2, why: 'k-means partitions any cloud of points into k compact cells, and compact cells score a decent silhouette. Check whether other samples reproduce the clusters, whether a second method agrees, and whether the clusters differ in something that was not used to form them.' },
    { q: 'An anomaly detector is run on 10,000 transactions, of which about 20 are fraudulent. The review team can check 50 a day. Which number tells you best whether the detector helps?', o: ['Its accuracy', 'Its ROC AUC', 'The number of frauds among the 50 highest scores, against the 0.1 expected at random', 'The contamination setting'], a: 2, why: 'With 0.2% fraud, accuracy is meaningless and a good ROC AUC can still hide a poor top of the list. Precision at the review budget answers the team’s question directly: 50 random checks would find 0.1 frauds on average.' }
  ]
});
})();
