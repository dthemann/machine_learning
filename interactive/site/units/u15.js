C.unit('15', {
  labs: {
    async pdp({ ctl, out }) {
      const D = await C.data('u15'), keys = Object.keys(D.pdp); let key = 'median_income', centre = false;
      C.seg(ctl, { label: 'Feature', options: keys.map(k => [k, k.replace(/_/g, ' ')]), value: key, on: v => { key = v; draw(); } });
      C.check(ctl, { label: 'Centre the curves at the left edge', value: false, on: v => { centre = v; draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: 'coastal district (ICE)', shape: 'ln' }, { c: '--c2', label: 'inland district (ICE)', shape: 'ln' }, { c: '--ink', label: 'partial dependence, all test districts', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 400, x: [0, 1], y: [0, 550], xl: '', yl: 'predicted value, thousand dollars', table: false, hover: false, label: 'ICE curves and partial dependence' });
      const st = C.stats(out, [['r', 'Range of the average curve'], ['s', 'Typical range of one district'], ['i', 'Deviation from the average shape']]);
      function draw() {
        const F = D.pdp[key], g = F.grid, sh = r => centre ? r.map(v => v - r[0]) : r, ice = F.ice.map(sh), avg = sh(F.avg), all = ice.flat().concat(avg), lo = Math.min(...all), hi = Math.max(...all);
        p.o.xl = F.label; p.o.yl = centre ? 'change in predicted value, thousand dollars' : 'predicted value, thousand dollars'; p.domain([g[0], g[g.length - 1]], [Math.floor(lo / 50) * 50, Math.ceil(hi / 50) * 50]); p.clear();
        ice.forEach((r, i) => p.line(g, r, { c: D.inland[i] ? '--c2' : '--c1', w: 1.1, op: 0.55 })); p.line(g, avg, { c: '--ink', w: 3.2 });
        for (const d of F.dec) p.seg(d, p.o.y[0], d, p.o.y[0] + (p.o.y[1] - p.o.y[0]) * 0.03, { c: '--ink', w: 2 });
        const ranges = F.ice.map(r => Math.max(...r) - Math.min(...r)), ar = Math.max(...F.avg) - Math.min(...F.avg), cen = r => { const mu = ML.mean(r); return r.map(v => v - mu); }, cp = cen(F.avg), ci = F.ice.map(cen);
        const rmsP = Math.sqrt(ML.mean(cp.map(v => v * v))), rmsR = Math.sqrt(ML.mean(ci.flatMap(r => r.map((v, k) => (v - cp[k]) ** 2)))), ratio = rmsR / rmsP;
        st.set('r', C.big(ar), 'highest minus lowest point, thousand dollars'); st.set('s', C.big(ML.quantile(ranges, 0.5)), 'median range of the 40 ICE curves'); st.set('i', ratio.toFixed(2) + ' ×', 'spread of the single curves around it, relative to its own variation');
        say(ratio < 0.5 ? '<b>A fair summary.</b> The single curves share the shape of the average.' : ratio < 1 ? '<b>Use with care.</b> Single districts deviate from the average shape by more than half of its own variation.' : '<b>The average hides most of it.</b> Single districts deviate from the average by more than the average itself varies.');
      }
      draw();
    },
    async shap({ ctl, out }) {
      const D = await C.data('u15'), S = D.shap, n = S.values.length, sig = z => 1 / (1 + Math.exp(-z)), sg = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
      const sl = C.slider(ctl, { label: 'Customer, ordered by predicted risk', min: 0, max: n - 1, step: 1, value: n - 3, fmt: i => `${i + 1} of ${n}`, on: draw });
      const say = C.msg(ctl), st = C.stats(out, [['p', 'Predicted churn probability'], ['b', 'Average customer (base value)'], ['a', 'What happened']]);
      const p = C.plot(out, { w: 760, h: 380, m: { l: 250, r: 20, t: 14, b: 46 }, x: [-5, 3], y: [-0.7, 9.7], yaxis: false, xgrid: true, grid: false, xl: 'log-odds of churn', table: false, hover: false, label: 'SHAP waterfall for one customer' });
      const fmtv = v => typeof v === 'string' ? v : (Math.abs(v) >= 100 ? C.big(v) : String(+v.toFixed(1)));
      function draw() {
        const i = sl.value, v = S.values[i], ord = ML.range(v.length).sort((a, b) => Math.abs(v[b]) - Math.abs(v[a])), top = ord.slice(0, 8), rest = ML.sum(ord.slice(8).map(j => v[j])), rows = [...top.map(j => ({ label: `${S.cols[j]} = ${fmtv(S.raw[i][j])}`, v: v[j] })), { label: `${v.length - 8} other features`, v: rest }];
        const total = S.base + ML.sum(v), lo = Math.min(S.base, total, -3) - 1.2, hi = Math.max(S.base, total, 1) + 1.2; p.domain([Math.floor(lo), Math.ceil(hi)]); p.clear();
        let cur = S.base; p.vline(S.base, { c: '--mute', w: 1.5, dash: true });
        rows.forEach((r, k) => { const y = 9 - k, nx = cur + r.v; p.rect(cur, y - 0.32, nx, y + 0.32, { c: r.v >= 0 ? '--c2' : '--c1', op: 0.9, rx: 3 }); p.text(null, y, r.label, { px: p.m.l - 10, dy: 4, anchor: 'end' }); p.text(Math.max(cur, nx), y, (r.v >= 0 ? '+' : '−') + Math.abs(r.v).toFixed(2), { dx: 6, dy: 4 }); if (k < rows.length - 1) p.seg(nx, y - 0.32, nx, y - 1 + 0.32, { c: '--mute', w: 1 }); cur = nx; });
        p.text(null, 0, 'prediction', { px: p.m.l - 10, dy: 4, anchor: 'end' }); p.marker(total, 0); p.text(total, 0, `${sg(total)} → ${C.pct(S.p[i], 0)}`, { dx: 12, dy: 4 }); p.text(S.base, 9.55, 'base value ' + sg(S.base), { dx: 6, dy: 0 });
        st.set('p', C.pct(S.p[i])); st.set('b', C.pct(sig(S.base)), 'log-odds ' + sg(S.base)); st.set('a', S.churned[i] ? 'churned' : 'stayed');
        say(`Base value ${sg(S.base)} plus all contributions (${(total - S.base >= 0 ? '+' : '−') + Math.abs(total - S.base).toFixed(2)}) gives ${sg(total)} in log-odds, a probability of <b>${C.pct(S.p[i])}</b>.`);
      }
      draw();
    }
  },
  figs: {
    async perm(el) {
      const D = await C.data('u15'), it = [...D.perm].sort((a, b) => b.v - a.v);
      C.hbars(el, { items: it.map(d => ({ label: d.label, v: d.v, c: d.group ? '--c2' : '--c1' })), xl: 'rise in test RMSE when shuffled, thousand dollars', left: 330, w: 860, fmt: v => '+' + v.toFixed(1), rowH: 27 });
      C.legend(el, [{ c: '--c1', label: 'one column shuffled', shape: 'sq' }, { c: '--c2', label: 'a group of dependent columns shuffled together', shape: 'sq' }]);
    },
    async geo(el) {
      const D = await C.data('u15'), G = D.geo, n = G.lat.length, rows = ML.range(n, i => n - 1 - i), vals = G.z.flat().filter(v => v != null), lo = Math.min(...vals), hi = Math.max(...vals);
      const hm = C.heat(el, { xs: G.lon.map(v => Math.abs(v).toFixed(0) + '° W'), ys: rows.map(i => G.lat[i].toFixed(0) + '° N'), z: rows.map(i => G.z[i]), w: 560, ch: 18, left: 64, xskip: 6, yskip: 6, lo, hi, fmt: v => C.big(v), tip: (ix, iy, v) => `<b>${C.big(v)}</b> thousand dollars<br>${G.lat[rows[iy]].toFixed(1)}° N, ${Math.abs(G.lon[ix]).toFixed(1)}° W` }); hm.root.firstChild.style.maxWidth = '640px';
      el.insertBefore(C.$('div', { class: 'leg' }, C.$('span', { text: C.big(lo) }), C.$('span', { style: `display:inline-block;width:160px;height:10px;border-radius:3px;background:linear-gradient(90deg,${ML.range(7, i => C.seq(i / 6)).join(',')})` }), C.$('span', { text: C.big(hi) + ' thousand dollars, average prediction' })), el.querySelector('figcaption'));
    },
    async shapglobal(el) {
      const D = await C.data('u15'), S = D.shap, o = ML.range(S.cols.length).sort((a, b) => S.global[b] - S.global[a]).slice(0, 10);
      C.hbars(el, { items: o.map(j => ({ label: S.cols[j], v: S.global[j] })), xl: 'mean |SHAP value|, log-odds', left: 130, w: 500, fmt: v => v.toFixed(2), rowH: 26 });
    },
    async dep(el) {
      const D = await C.data('u15'), K = D.dep, types = ['Month-to-month', 'One year', 'Two year'];
      C.legend(el, types.map((t, i) => ({ c: C.CLS[i], label: t })));
      const p = C.plot(el, { w: 500, h: 330, x: [-1, 74], y: [Math.floor(Math.min(...K.shap) * 2) / 2, Math.ceil(Math.max(...K.shap) * 2) / 2], xl: 'tenure, months', yl: 'SHAP value of tenure, log-odds', label: 'SHAP dependence plot for tenure' });
      p.hline(0, { c: '--axis', w: 1 }); p.dots(K.tenure, K.shap, { c: i => C.CLS[types.indexOf(K.contract[i])], r: 2.8, ring: 0.8, op: 0.8, tip: i => `tenure <b>${K.tenure[i]}</b> months, SHAP <b>${K.shap[i].toFixed(2)}</b><br>${C.esc(K.contract[i])}` });
    }
  },
  quiz: [
    { q: 'Shuffled alone, longitude raises the RMSE by 67. Shuffled together with latitude, the pair raises it by 41. Why is the single-column figure larger?', o: ['Longitude is more important than location', 'Shuffling one coordinate creates impossible places, and the error measures the model\'s extrapolation there', 'Ten shuffles are too few', 'Latitude cancels the effect of longitude'], a: 1, why: 'A real latitude with a random longitude is usually not a place where districts exist. The model was never trained there and its predictions are arbitrary. Moving both coordinates together keeps every row a real location and isolates the value of knowing where a district is.' },
    { q: 'The partial-dependence curve of a feature is flat, but the ICE curves rise for some rows and fall for others. What do you conclude?', o: ['The feature is irrelevant', 'The feature matters through an interaction: its effect depends on other features and cancels in the average', 'The model is overfitted', 'The grid is too coarse'], a: 1, why: 'Partial dependence is an average. Opposite effects in different parts of the data cancel in it. The ICE curves show them, which is why the two are plotted together.' },
    { q: 'For a churn classifier, a customer\'s SHAP values sum to +0.9 on a base value of −1.57. What is the predicted probability?', o: ['0.90', '0.67, because −1.57 + 0.9 = −0.67', 'About 0.34: the sum −0.67 is a log-odds value and has to be passed through the logistic function', 'It cannot be computed from these numbers'], a: 2, why: 'SHAP values for a classifier are additive in log-odds. −1.57 + 0.9 = −0.67, and 1 / (1 + e^0.67) ≈ 0.34. Adding SHAP values to probabilities directly gives wrong numbers.' },
    { q: 'The model shows that customers with a two-year contract have a much lower predicted churn. May you conclude that moving customers to two-year contracts will reduce churn?', o: ['Yes, SHAP values are causal', 'Yes, if permutation importance confirms it', 'No: the model describes an association; customers who choose long contracts may differ in ways that also make them stay', 'No, because contract type is categorical'], a: 2, why: 'All three tools describe what the fitted model does with its inputs. Whether changing an input changes the outcome is a causal question that needs an experiment, for example offering the contract to a random half of a customer group.' }
  ]
});
