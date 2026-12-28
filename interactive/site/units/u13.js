(function () {
const erf = x => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
const cdf = z => 0.5 * (1 + erf(z / Math.SQRT2)), pdf = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
const fnum = v => v >= 100 ? String(Math.round(v)) : v >= 1 ? String(+v.toPrecision(2)) : String(+v.toPrecision(1));
C.unit('13', {
  labs: {
    async repeats({ ctl, out }) {
      const D = await C.data('u13x'), d = D.diff;
      let r = 1;
      C.slider(ctl, { label: 'Repeats of 5-fold cross-validation', min: 1, max: 10, step: 1, value: 1, fmt: v => `${v} (${5 * v} differences)`, on: v => { r = v; draw(); } });
      const say = C.msg(ctl), st = C.stats(ctl, [['m', 'Mean difference'], ['pn', 'Ordinary test'], ['pc', 'Corrected test']]);
      const p = C.plot(out, { w: 640, h: 300, x: [-0.75, 0.75], y: [-0.5, 3.5], yt: [], xt: [-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6], xf: v => (v > 0 ? '+' : '') + v.toFixed(1), xl: 'difference in RMSE, thousand dollars (min_samples_leaf 30 minus default)', yaxis: false, label: 'Fold differences and two intervals' });
      C.legend(out, [{ label: 'one fold', c: '--c1' }, { label: 'ordinary 95% interval', c: '--c2', shape: 'ln' }, { label: 'corrected 95% interval', c: '--c3', shape: 'ln' }]);
      function draw() {
        const R = D.rows[r - 1], x = d.slice(0, 5 * r);
        p.clear(); p.vline(0, { c: '--axis', w: 1 });
        p.dots(x, x.map((v, i) => 2.6 + ((i * 37) % 11) / 14), { c: '--c1', r: 4, tip: i => `fold ${i % 5 + 1}, repeat ${Math.floor(i / 5) + 1}<br>difference ${x[i].toFixed(3)}` });
        p.seg(R.naive[0], 1.4, R.naive[1], 1.4, { c: '--c2', w: 4 }); p.dots([R.mean], [1.4], { c: '--c2', r: 6 }); p.text(R.naive[1], 1.4, ' ordinary', { dx: 6, dy: 4 });
        p.seg(R.corr[0], 0.4, R.corr[1], 0.4, { c: '--c3', w: 4 }); p.dots([R.mean], [0.4], { c: '--c3', r: 6 }); p.text(R.corr[1], 0.4, ' corrected', { dx: 6, dy: 4 });
        const pf = v => v < 0.001 ? 'below 0.001' : v.toFixed(3);
        st.set('m', R.mean.toFixed(3), `thousand dollars, sd ${R.sd.toFixed(3)}`); st.set('pn', 'p = ' + pf(R.p_naive), R.p_naive < 0.05 ? '“significant”' : 'not significant', R.p_naive < 0.05 ? 'bad' : ''); st.set('pc', 'p = ' + pf(R.p_corr), R.p_corr < 0.05 ? 'significant' : 'not significant');
        say(`With ${R.J} differences the ordinary interval runs from <b>${R.naive[0].toFixed(3)}</b> to <b>${R.naive[1].toFixed(3)}</b>, the corrected one from <b>${R.corr[0].toFixed(3)}</b> to <b>${R.corr[1].toFixed(3)}</b>.`);
      }
      draw();
    },
    async search({ ctl, out }) {
      const D = await C.data('u13'), $ = C.$, G = 21, rows = ML.range(G, i => G - 1 - i);
      const SF = { A: { z: D.A, ys: D.leaves, yl: 'leaves per tree (log scale)' }, B: { z: D.B, ys: D.l2, yl: 'L2 penalty (log scale)' } };
      let surf = 'A', strat = 'random', n = 16, seed = 1, reveal = false, heat = null;
      C.seg(ctl, { label: 'Landscape', options: [['A', 'Learning rate × leaves'], ['B', 'Learning rate × L2 penalty']], value: surf, on: v => { surf = v; build(); } });
      C.seg(ctl, { label: 'Strategy', options: [['grid', 'Grid'], ['random', 'Random'], ['bayes', 'Bayesian']], value: strat, on: v => { strat = v; draw(); } });
      C.seg(ctl, { label: 'Budget, evaluations', options: [[9, '9'], [16, '16'], [25, '25'], [36, '36']], value: n, on: v => { n = v; draw(); } });
      const row = $('div', { class: 'ctlg' }); ctl.append(row); C.button(row, { label: 'Run again with a new seed', pri: true, on: () => { seed++; draw(); } }); C.check(row, { label: 'Reveal the whole landscape', value: false, on: v => { reveal = v; draw(); } });
      const two = $('div', { class: 'two' }), left = $('div'), right = $('div', { style: 'display:grid;gap:12px;align-content:start' }); two.append(left, right); out.append(two);
      const hbox = $('div'); left.append(hbox, $('div', { class: 'leg' }, $('span', { text: 'lowest RMSE' }), $('span', { style: `display:inline-block;width:140px;height:10px;border-radius:3px;background:linear-gradient(90deg,${ML.range(7, i => C.seq(1 - i / 6)).join(',')})` }), $('span', { text: '25 or more above it' })));
      const st = C.stats(right, [['run', 'This run, best found'], ['opt', 'True optimum of the landscape'], ['rank', 'Rank of the best found']]);
      const tr = C.plot(right, { w: 520, h: 230, x: [1, 36], y: [0, 12], xl: 'evaluations', yl: 'best so far, above the optimum', tf: v => '+' + v.toFixed(2), label: 'Best cross-validated RMSE found so far, relative to the optimum' });
      const typ = C.stats(right, [['g', 'Grid, typical result'], ['r', 'Random, median of 300 runs'], ['b', 'Bayesian, median of 100 runs']]), say = C.msg(right);
      const gridIdx = k => ML.range(k, i => Math.round((i + 0.5) / k * G - 0.5));
      function cellsFor(Z) {
        const rnd = ML.rng(seed * 7907 + n * 13 + (surf === 'A' ? 1 : 2));
        if (strat === 'grid') { const g = gridIdx(Math.round(Math.sqrt(n))), c = []; for (const i of g) for (const j of g) c.push([i, j]); return c; }
        const all = []; for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) all.push([i, j]);
        if (strat === 'random') return ML.perm(all.length, rnd).slice(0, n).map(k => all[k]);
        const done = ML.perm(all.length, rnd).slice(0, 4), P = all.map(c => [c[0] / (G - 1), c[1] / (G - 1)]), ell = 2 * 0.25 * 0.25, kf = (a, b) => Math.exp(-((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / ell);
        while (done.length < n) {
          const yv = done.map(k => Math.min(Z[all[k][0]][all[k][1]], 150)), mu = ML.mean(yv), sd = ML.sd(yv) + 1e-9, t = yv.map(v => (v - mu) / sd), m = done.length, K = ML.range(m, a => ML.range(m, b => kf(P[done[a]], P[done[b]]) + (a === b ? 1e-3 : 0))), Ki = ML.inv(K), al = Ki.map(r => ML.sum(r.map((v, b) => v * t[b]))), best = Math.min(...t);
          let bi = -1, be = -1; for (let c = 0; c < all.length; c++) { if (done.includes(c)) continue; const ks = done.map(k => kf(P[c], P[k])); let mean = 0, q = 0; for (let a = 0; a < m; a++) { mean += ks[a] * al[a]; let s = 0; for (let b = 0; b < m; b++) s += Ki[a][b] * ks[b]; q += ks[a] * s; } const s = Math.sqrt(Math.max(1 - q, 1e-9)), zz = (best - mean) / s, ei = (best - mean) * cdf(zz) + s * pdf(zz); if (ei > be) { be = ei; bi = c; } }
          done.push(bi);
        }
        return done.map(k => all[k]);
      }
      function build() { hbox.replaceChildren(); const F = SF[surf]; heat = C.heat(hbox, { xs: D.lr.map(fnum), ys: rows.map(i => fnum(F.ys[i])), xl: 'learning rate (log scale)', yl: F.yl, w: 620, ch: 22, left: 70, xskip: 2, yskip: 2, blank: 'var(--soft)', color: v => C.seq(1 - Math.min(1, (v - zmin()) / 25)), tip: (ix, iy, v) => `<b>${v.toFixed(2)}</b> CV RMSE<br>learning rate ${fnum(D.lr[ix])}, ${surf === 'A' ? 'leaves ' : 'L2 '}${fnum(F.ys[rows[iy]])}` }); draw(); }
      const zmin = () => Math.min(...SF[surf].z.flat());
      function draw() {
        const Z = SF[surf].z, zm = zmin(), cells = cellsFor(Z), key = new Map(cells.map((c, k) => [c[0] * G + c[1], k]));
        heat.draw(rows.map(i => Z[i].map((v, j) => reveal || key.has(i * G + j) ? v : null)));
        let bk = 0; cells.forEach((c, k) => { if (Z[c[0]][c[1]] < Z[cells[bk][0]][cells[bk][1]]) bk = k; });
        cells.forEach(([i, j], k) => { const [x, y] = heat.cellXY(j, rows.indexOf(i)), t = 1 - Math.min(1, (Z[i][j] - zm) / 25), tx = C.S('text', { x, y: y + 3.5, 'text-anchor': 'middle' }, heat.overlay); tx.textContent = k + 1; tx.style.cssText = `font:600 10px var(--disp);pointer-events:none;fill:${(C.dark() ? t < 0.5 : t > 0.5) ? '#fff' : '#0b0b0b'}`; if (k === bk) { const r = C.S('rect', { x: x - 13, y: y - 11, width: 26, height: 22, rx: 3, fill: 'none' }, heat.overlay); r.style.cssText = 'stroke:var(--hi);stroke-width:3px;pointer-events:none'; } });
        const vals = cells.map(c => Z[c[0]][c[1]]), bsf = []; vals.forEach((v, k) => bsf.push(k ? Math.min(bsf[k - 1], v) : v)); const found = bsf[bsf.length - 1], rank = Z.flat().filter(v => v < found).length + 1;
        tr.domain([1, n], [0, Math.max(2, Math.ceil(Math.min(bsf[0] - zm, 30)))]); tr.clear(); tr.line(ML.range(n, k => k + 1), bsf.map(v => v - zm), { label: 'best so far' }); tr.dots(ML.range(n, k => k + 1), bsf.map(v => v - zm), { r: 3.5 });
        st.set('run', found.toFixed(2), '+' + (found - zm).toFixed(2) + ' above the optimum'); st.set('opt', zm.toFixed(2)); st.set('rank', rank + ' of 441');
        const T = D.summary[surf][String(n)], d = v => '+' + (v - zm).toFixed(2); typ.set('g', d(T.grid), 'always the same cells'); typ.set('r', d(T.random_med), `80% of runs: ${d(T.random_q[0])} to ${d(T.random_q[1])}`); typ.set('b', d(T.bo_med), `80% of runs: ${d(T.bo_q[0])} to ${d(T.bo_q[1])}`);
        say(strat === 'grid' ? `A grid of ${Math.round(Math.sqrt(n))} × ${Math.round(Math.sqrt(n))} tries only ${Math.round(Math.sqrt(n))} distinct values of each setting.` : strat === 'random' ? `Random search tries ${n} distinct values of each setting. A single run can be lucky or unlucky; the median tells you what to expect.` : 'The first four trials are random. Each later trial goes where a Gaussian-process model of the earlier results expects the largest improvement.');
      }
      build();
    },
    async halving({ ctl, out }) {
      const D = await C.data('u13'), H = D.halving, B = H.budgets, N = H.curves.length; let seed = 1, future = true, start = 0;
      C.seg(ctl, { label: 'Budget of the first round', options: [[0, '22 trees'], [1, '67 trees'], [2, '200 trees']], value: start, on: v => { start = v; draw(); }, hint: 'a third of the candidates survives each round' });
      C.button(ctl, { label: 'Draw 27 new candidates', pri: true, on: () => { seed++; draw(); } }); C.check(ctl, { label: 'Show what eliminated candidates would have done', value: true, on: v => { future = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--mute', label: 'cut in round 1', shape: 'ln' }, { c: '--c3', label: 'cut in round 2', shape: 'ln' }, { c: '--c2', label: 'cut in round 3', shape: 'ln' }, { c: '--c1', label: 'trained to 600 trees', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 380, x: [20, 660], xlog: true, xt: B, y: [46, 90], xl: 'trees (log scale)', yl: 'validation RMSE, thousand dollars', table: false, hover: false, label: 'Successive halving on 27 boosting configurations' });
      const st = C.stats(out, [['c', 'Trees fitted'], ['w', 'Winner at 600 trees'], ['b', 'Best of the 27 at 600 trees'], ['r', 'True rank of the winner']]);
      // stage = index of the last budget a candidate was trained to; the winner is the best at 600 among those that got there
      const sh = (idx, s0) => { const stage = new Map(idx.map(i => [i, s0])); let alive = idx, cost = 0; for (let r = s0; r < 3; r++) { cost += alive.length * B[r]; alive = [...alive].sort((a, b) => H.curves[a][r] - H.curves[b][r]).slice(0, alive.length / 3); alive.forEach(i => stage.set(i, r + 1)); } cost += alive.length * B[3]; const win = [...alive].sort((a, b) => H.curves[a][3] - H.curves[b][3])[0]; return { stage, win, cost }; };
      const summary = [0, 1, 2].map(s0 => { const rs = ML.rng(99); let hit = 0, top3 = 0, regret = 0; for (let k = 0; k < 2000; k++) { const idx = ML.perm(N, rs).slice(0, 27), w = sh(idx, s0).win, ord = [...idx].sort((a, b) => H.curves[a][3] - H.curves[b][3]); if (ord[0] === w) hit++; if (ord.indexOf(w) < 3) top3++; regret += H.curves[w][3] - H.curves[ord[0]][3]; } return { hit: hit / 2000, top3: top3 / 2000, regret: regret / 2000 }; });
      function draw() {
        const idx = ML.perm(N, ML.rng(seed * 5003)).slice(0, 27), { stage, win, cost } = sh(idx, start), col = ['--mute', '--c3', '--c2', '--c1'], ord = [...idx].sort((a, b) => H.curves[a][3] - H.curves[b][3]);
        p.clear(); for (const s of [0, 1, 2, 3]) for (const i of idx) { if (stage.get(i) !== s) continue; const c = H.curves[i], k = s - start; if (future && s < 3) p.line(B.slice(s), c.slice(s), { c: col[k], w: 1.2, dash: '3 4', op: 0.7 }); p.line(B.slice(start, s + 1), c.slice(start, s + 1), { c: s === 3 ? '--c1' : col[k], w: i === win ? 3.2 : 1.6, op: k === 0 ? 0.6 : 1 }); if (s < 3) p.dots([B[s]], [Math.min(c[s], 90)], { c: col[k], r: 3 }); }
        p.marker(B[3], H.curves[win][3]); if (ord[0] !== win && future) p.text(B[3], H.curves[ord[0]][3], 'best at 600', { anchor: 'end', dx: -8, dy: 14 });
        st.set('c', C.big(cost), `instead of ${C.big(27 * B[3])}: ${C.pct(cost / (27 * B[3]), 0)}`); st.set('w', H.curves[win][3].toFixed(2)); st.set('b', H.curves[ord[0]][3].toFixed(2)); st.set('r', (ord.indexOf(win) + 1) + ' of 27');
        const c = H.cfg[win], S = summary[start]; say(`Winner: learning rate ${fnum(c.learning_rate)}, ${c.max_leaf_nodes} leaves.<br>Over 2,000 draws with this first-round budget, the winner was the true best candidate in <b>${C.pct(S.hit, 0)}</b> of cases and among the best three in <b>${C.pct(S.top3, 0)}</b>; on average it was ${S.regret.toFixed(2)} worse than the best.`);
      }
      draw();
    }
  },
  figs: {
    async optimism(el) {
      const D = await C.data('u13'), O = D.optimism;
      C.legend(el, [{ c: '--c1', label: 'validation RMSE of the selected configuration', shape: 'ln' }, { c: '--c2', label: 'its true RMSE on 8,000 unseen districts', shape: 'ln' }, { c: '--mute', label: 'best true RMSE among the configurations tried', shape: 'da' }]);
      const p = C.plot(el, { w: 760, h: 330, x: [1, 150], xlog: true, xt: [1, 2, 5, 10, 20, 50, 150], y: [58, 77], xl: 'configurations tried (log scale)', yl: 'RMSE, thousand dollars', tf: v => v.toFixed(1), label: 'Validation score and true error of the selected configuration against the number of configurations tried' });
      p.line(O.N, O.oracle, { c: '--mute', dash: true, label: 'best available' }); p.line(O.N, O.val, { label: 'validation RMSE of the winner' }); p.line(O.N, O.test, { c: '--c2', label: 'true RMSE of the winner' }); p.dots(O.N, O.val, { r: 3.5 }); p.dots(O.N, O.test, { c: '--c2', r: 3.5 });
      const k = O.N.length - 1; p.seg(O.N[k], O.val[k], O.N[k], O.test[k], { c: '--ink', w: 1.5 }); p.text(O.N[k], (O.val[k] + O.test[k]) / 2, 'optimism ' + (O.test[k] - O.val[k]).toFixed(1), { anchor: 'end', dx: -8, dy: 4 });
    }
  },
  quiz: [
    { q: 'You have 81 trials for four settings, and only one of them turns out to matter. How many values of that setting does each strategy try?', o: ['Grid 81, random 81', 'Grid 3, random 81', 'Grid 9, random 9', 'Grid 81, random 3'], a: 1, why: 'A 3 × 3 × 3 × 3 grid repeats each of three values 27 times; the repeats differ only in settings that do not matter. Random search draws a fresh value of every setting in every trial.' },
    { q: 'The best configuration found has its learning rate at the lower end of the searched range. What should you do?', o: ['Accept it; the search has converged', 'Extend the range downward and search again', 'Switch to grid search', 'Increase the number of folds'], a: 1, why: 'An optimum at the boundary means the true optimum may lie outside. The search can only report the best value it was allowed to try.' },
    { q: 'What is the characteristic failure of successive halving?', o: ['It needs more compute than random search', 'It can eliminate a configuration that starts slowly but would have ended best', 'It cannot be parallelised', 'It only works for neural networks'], a: 1, why: 'Early rounds rank candidates by their performance on a small budget. A low learning rate looks bad after 22 trees and excellent after 2,000. Hyperband hedges by running several brackets with different starting budgets.' },
    { q: 'A random search reports 53.7 as the cross-validated RMSE of its best configuration; nested cross-validation of the same procedure gives 55.4. Which number describes what to expect on new data?', o: ['53.7, because it belongs to the chosen model', '55.4', 'Their average', 'Neither; only training error counts'], a: 1, why: 'The inner score is the minimum over many noisy estimates and is biased downward. The outer folds were never used for selection, so their score is an unbiased estimate for the whole procedure.' }
  ]
});
})();
