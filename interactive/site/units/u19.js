C.unit('19', {
  labs: {
    async gd({ ctl, out }) {
      const B = await C.data('bike'), ix = ML.range(B.year.length).filter(i => B.year[i] === 2012), xr = ix.map(i => B.temp[i]), y = ix.map(i => B.rentals[i] / 1000), mu = ML.mean(xr), sd = Math.sqrt(ML.mean(xr.map(v => (v - mu) ** 2)));
      let std = false, opt = 'gd', lr = 0.003, steps = 100;
      C.check(ctl, { label: 'Standardise the temperature first', value: false, on: v => { std = v; setup(); draw(); } });
      C.seg(ctl, { label: 'Optimiser', options: [['gd', 'Gradient descent'], ['mom', 'Momentum'], ['adam', 'Adam']], value: opt, on: v => { opt = v; draw(); } });
      C.slider(ctl, { label: 'Learning rate', min: -4, max: 0.3, step: 0.01, value: lr, log: true, fmt: v => v < 0.01 ? v.toFixed(4) : v < 0.1 ? v.toFixed(3) : v.toFixed(2), on: v => { lr = v; draw(); } });
      C.slider(ctl, { label: 'Steps', min: 1, max: 500, step: 1, value: steps, on: v => { steps = v; draw(); } });
      const say = C.msg(ctl);
      const p = C.plot(out, { w: 660, h: 360, x: [-1, 7], y: [-0.15, 0.55], xl: 'intercept b, thousand rentals', yl: 'slope w', grid: false, table: false, hover: false, label: 'Loss surface of a straight-line model with the path of gradient descent' }), fld = C.field(p, { res: 4 });
      const q = C.plot(out, { w: 660, h: 210, x: [-6, 34], y: [0, 9.5], xl: 'mean temperature of the day, °C', yl: 'rentals, thousands', table: false, hover: false, label: 'The line reached, on the data' });
      const st = C.stats(out, [['s', 'Steps taken'], ['l', 'Loss'], ['m', 'Lowest possible loss'], ['c', 'Steepest ÷ flattest direction']]);
      let x, S, best, Lmin, ev;
      const loss = (b, w) => b * b + 2 * b * w * S.x + w * w * S.xx - 2 * b * S.y - 2 * w * S.xy + S.yy;
      function setup() {
        x = std ? xr.map(v => (v - mu) / sd) : xr; S = { x: ML.mean(x), xx: ML.mean(x.map(v => v * v)), y: ML.mean(y), xy: ML.mean(x.map((v, i) => v * y[i])), yy: ML.mean(y.map(v => v * v)) };
        const w = (S.xy - S.x * S.y) / (S.xx - S.x * S.x); best = [S.y - w * S.x, w]; Lmin = loss(best[0], best[1]);
        const tr = 2 + 2 * S.xx, det = 4 * (S.xx - S.x * S.x), d = Math.sqrt(tr * tr / 4 - det); ev = [tr / 2 - d, tr / 2 + d];
        p.o.yl = std ? 'slope w, thousand rentals per standard deviation' : 'slope w, thousand rentals per °C'; p.domain(std ? [-1, 9] : [-1, 7], std ? [-1.5, 4] : [-0.15, 0.55]);
        const Lmax = Math.max(loss(p.o.x[0], p.o.y[0]), loss(p.o.x[1], p.o.y[1]), loss(p.o.x[0], p.o.y[1]), loss(p.o.x[1], p.o.y[0]));
        fld.draw((b, w) => Math.min(1, Math.log(loss(b, w) / Lmin) / Math.log(Lmax / Lmin)), { rgba: t => { const c = C.seqRGB(Math.floor(t * 12) / 12); return [c[0], c[1], c[2], 0.2 + 0.5 * Math.floor(t * 12) / 12]; } });
      }
      function draw() {
        let b = 0, w = 0, vb = 0, vw = 0, mb = 0, mw = 0, sb = 0, sw = 0, done = 0, conv = null, div = false; const pb = [0], pw = [0];
        for (let t = 1; t <= steps; t++) {
          let gb = 0, gw = 0; for (let i = 0; i < x.length; i++) { const e = b + w * x[i] - y[i]; gb += e; gw += e * x[i]; } gb *= 2 / x.length; gw *= 2 / x.length;
          if (opt === 'gd') { b -= lr * gb; w -= lr * gw; }
          else if (opt === 'mom') { vb = 0.9 * vb + gb; vw = 0.9 * vw + gw; b -= lr * vb; w -= lr * vw; }
          else { mb = 0.9 * mb + 0.1 * gb; mw = 0.9 * mw + 0.1 * gw; sb = 0.999 * sb + 0.001 * gb * gb; sw = 0.999 * sw + 0.001 * gw * gw; b -= lr * (mb / (1 - 0.9 ** t)) / (Math.sqrt(sb / (1 - 0.999 ** t)) + 1e-8); w -= lr * (mw / (1 - 0.9 ** t)) / (Math.sqrt(sw / (1 - 0.999 ** t)) + 1e-8); }
          done = t; if (!isFinite(b) || !isFinite(w) || Math.abs(b) > 1e4 || Math.abs(w) > 1e4) { div = true; break; } pb.push(b); pw.push(w); if (conv == null && loss(b, w) <= Lmin * 1.001) conv = t;
        }
        const L = div ? Infinity : loss(b, w);
        p.clear(); p.line(pb, pw, { c: '--ink', w: 1.6 }); p.dots(pb.slice(0, 60), pw.slice(0, 60), { c: '--ink', r: 2.2, ring: 0 }); p.dots([best[0]], [best[1]], { c: '--ink', hollow: true, r: 7 }); p.text(best[0], best[1], 'minimum', { dx: 11, dy: 4 });
        if (!div) p.marker(b, w); p.text(0, 0, 'start', { dx: 8, dy: 14 });
        const u = v => std ? mu + sd * v : v, tx = [-6, 34], line = (bb, ww) => tx.map(v => bb + ww * (std ? (v - mu) / sd : v));
        q.clear(); q.dots(xr, y, { c: '--mute', r: 2.3, ring: 0, op: 0.55 }); q.line(tx, line(best[0], best[1]), { c: '--mute', w: 1.5, dash: true }); if (!div) q.line(tx, line(b, w), { c: '--ink', w: 2.5 });
        q.text(null, null, 'dashed: the least-squares line', { px: q.m.l + 8, py: q.m.t + 13 });
        st.set('s', String(done)); st.set('l', div ? '∞' : L < 100 ? L.toFixed(2) : C.big(L), div ? 'diverged' : `${C.pct(L / Lmin - 1, L / Lmin - 1 < 0.1 ? 1 : 0)} above the minimum`, div ? 'bad' : ''); st.set('m', Lmin.toFixed(2), 'mean squared error'); st.set('c', C.big(ev[1] / ev[0]) + ' : 1', 'ratio of curvatures');
        const lim = 2 / ev[1];
        say(div ? `<b>Diverged after ${done} steps.</b> ` + (opt === 'gd' ? `For plain gradient descent on this surface, every learning rate above ${lim < 0.01 ? lim.toFixed(4) : lim.toFixed(2)} overshoots by more than it corrects.` : 'The steps grow instead of shrinking.')
          : conv != null ? `<b>Arrived after ${conv} step${conv > 1 ? 's' : ''}:</b> the loss is within 0.1% of the minimum.`
          : `<b>Not there yet.</b> After ${done} steps the loss is ${C.pct(L / Lmin - 1, 0)} above the minimum.` + (!std && opt === 'gd' ? ` The valley is ${C.big(ev[1] / ev[0])} times more curved across than along. A learning rate small enough for the steep direction is far too small for the flat one.` : ''));
      }
      setup(); draw();
    },
    async train({ ctl, out }) {
      const [DG, D] = await Promise.all([C.data('digits'), C.data('u19')]), X = DG.px.map(s => C.dec17(s).map(v => v / 16)), y = Array.from(DG.y, Number);
      const Xf = D.fit.map(i => X[i]), yf = D.fit.map(i => y[i]), Xv = D.val.map(i => X[i]), yv = D.val.map(i => y[i]), E = 30;
      let hidden = 32, opt = 'adam', lr = 0.003, bs = 32, net, hist = null, prev = null, timer = null, runId = 0;
      C.seg(ctl, { label: 'Hidden units', options: [[0, 'none'], [8, '8'], [32, '32'], [128, '128']], value: hidden, on: v => { hidden = v; } });
      C.seg(ctl, { label: 'Optimiser', options: [['sgd', 'SGD'], ['momentum', 'Momentum'], ['adam', 'Adam']], value: opt, on: v => { opt = v; } });
      C.slider(ctl, { label: 'Learning rate', min: -4, max: 0.5, step: 0.01, value: lr, log: true, fmt: v => v < 0.01 ? v.toFixed(4) : v < 0.1 ? v.toFixed(3) : v.toFixed(2), on: v => { lr = v; } });
      C.seg(ctl, { label: 'Batch size', options: [[8, '8'], [32, '32'], [128, '128']], value: bs, on: v => { bs = v; } });
      const row = C.$('div', { class: 'ctlg' }); ctl.append(row); C.button(row, { label: 'Train 30 epochs', pri: true, on: start });
      const say = C.msg(ctl);
      C.legend(out, [{ c: '--c1', label: 'training loss', shape: 'ln' }, { c: '--c2', label: 'validation loss', shape: 'ln' }, { c: '--mute', label: 'validation loss of the previous run', shape: 'da' }]);
      const p = C.plot(out, { w: 660, h: 300, x: [0, E], y: [0.02, 6], ylog: true, yt: [0.03, 0.1, 0.3, 1, 3], yf: v => String(v), xl: 'epoch', yl: 'cross-entropy loss (log scale)', table: false, hover: false, label: 'Training and validation loss by epoch' });
      const st = C.stats(out, [['e', 'Epoch'], ['t', 'Training loss'], ['v', 'Validation loss'], ['a', 'Validation accuracy']]);
      const wh = C.$('p', { class: 'recipe-h' }), wbox = C.$('div', { class: 'thumbs' }); out.append(wh, wbox);
      const clamp = v => isFinite(v) ? Math.min(Math.max(v, 0.021), 5.9) : 5.9;
      function weights() {
        const w = net.W[0], k = hidden ? Math.min(hidden, 32) : 10; wh.textContent = hidden ? `Input weights of ${k === hidden ? 'the' : 'the first'} ${k} hidden units` : 'Input weights of the ten outputs: one template per digit, 0 to 9';
        wbox.replaceChildren(...ML.range(k, o => { const v = Array.from(w.subarray(o * 64, o * 64 + 64)), mx = Math.max(...v.map(Math.abs)) || 1; return C.img8(v, 38, 'div', mx); }));
      }
      function show(done) {
        const n = hist.length - 1, xs = ML.range(n + 1), last = hist[n];
        p.clear(); p.hline(Math.log(10), { c: '--axis', w: 1.5, dash: true, label: 'guessing: 2.30' }); if (prev) p.line(ML.range(prev.length), prev.map(h => clamp(h.v)), { c: '--mute', w: 1.5, dash: true });
        p.line(xs, hist.map(h => clamp(h.t)), { c: '--c1', w: 2.5 }); p.line(xs, hist.map(h => clamp(h.v)), { c: '--c2', w: 2.5 });
        const f = v => isFinite(v) ? (v >= 10 ? '> 10' : v.toFixed(3)) : 'NaN';
        st.set('e', `${n} of ${E}`); st.set('t', f(last.t)); st.set('v', f(last.v)); st.set('a', isFinite(last.a) ? C.pct(last.a, 1) : '–', `${Math.round((1 - last.a) * yv.length) || 0} of ${yv.length} wrong`);
        weights();
        if (!done) { say(`Training… epoch ${n} of ${E}.`); return; }
        const tl = hist.map(h => h.t), jumps = tl.filter((v, i) => i > 0 && (!isFinite(v) || v - tl[i - 1] > Math.max(0.1 * tl[i - 1], 0.02))).length, vmin = Math.min(...hist.map(h => h.v)), name = { sgd: 'SGD', momentum: 'SGD with momentum', adam: 'Adam' }[opt];
        say(!isFinite(last.t) || last.t > 1.2 ? (jumps > 0 || !isFinite(last.t) ? `<b>The learning rate is too large for ${name}.</b> The loss jumps instead of falling, and the network ends close to guessing.` : `<b>The learning rate is too small for ${name}.</b> The loss falls steadily, yet 30 epochs are far from enough.`)
          : jumps >= 3 ? `<b>Unsteady.</b> The loss rose in ${jumps} of 30 epochs: the learning rate is on the high side. Validation accuracy ${C.pct(last.a, 1)}.`
          : last.v > vmin * 1.15 && last.t < last.v * 0.6 ? `<b>Starting to overfit.</b> The training loss keeps falling while the validation loss has risen from its minimum of ${vmin.toFixed(3)}. Validation accuracy ${C.pct(last.a, 1)}.`
          : last.t > 0.3 ? `<b>Learning, but unfinished.</b> The curves are still falling after 30 epochs. A larger learning rate or more epochs would help. Validation accuracy ${C.pct(last.a, 1)}.`
          : `<b>A healthy run.</b> Both curves fall and stay close together. Validation accuracy ${C.pct(last.a, 1)}` + (hidden ? '.' : ' with no hidden layer: this is logistic regression.'));
      }
      function start() {
        if (hist && hist.length === E + 1) prev = hist; const id = ++runId; clearTimeout(timer);
        net = ML.mlp(hidden ? [64, hidden, 10] : [64, 10], { seed: 3 }); const rnd = ML.rng(17), ev = () => { const a = net.eval(Xf, yf), b = net.eval(Xv, yv); return { t: a.loss, v: b.loss, a: b.acc }; }; hist = [ev()]; show(false);
        const cfg = { lr, opt, bs }, epoch = () => { if (id !== runId) return; const perm = ML.perm(Xf.length, rnd); for (let i = 0; i < perm.length; i += cfg.bs) net.step(Xf, yf, perm.slice(i, i + cfg.bs), { lr: cfg.lr, opt: cfg.opt }); hist.push(ev()); const stop = hist.length === E + 1 || !isFinite(hist[hist.length - 1].t); if (stop) while (hist.length < E + 1) hist.push(hist[hist.length - 1]); show(stop); if (!stop) timer = setTimeout(epoch, 0); };
        timer = setTimeout(epoch, 30);
      }
      start();
    }
  },
  figs: {
    async lr(el) {
      const D = await C.data('u19'), cols = { sgd: '--c1', momentum: '--c2', adam: '--c3' }, names = { sgd: 'SGD', momentum: 'SGD with momentum 0.9', adam: 'Adam' };
      C.legend(el, Object.keys(cols).map(k => ({ c: cols[k], label: names[k], shape: 'ln' })));
      const p = C.plot(el, { w: 900, h: 340, x: [0.0002, 4.5], y: [0.08, 4], xlog: true, ylog: true, xt: D.rates, xf: v => String(v), yt: [0.1, 0.2, 0.5, 1, 2], yf: v => String(v), xl: 'learning rate (log scale)', yl: 'validation loss after 30 epochs (log scale)', tf: v => v.toFixed(3), label: 'Learning-rate sweep for three optimisers' });
      p.hline(Math.log(10), { c: '--axis', w: 1.5, dash: true }); p.text(0.012, Math.log(10), 'level of guessing: 2.30', { dy: -6, anchor: 'middle' });
      for (const k of Object.keys(cols)) { p.line(D.rates, D.sweep[k], { c: cols[k], w: 2.5, label: names[k] }); p.dots(D.rates, D.sweep[k], { c: cols[k], r: 4, tip: i => `<b>${names[k]}</b>, learning rate ${D.rates[i]}<br>validation loss <b>${D.sweep[k][i].toFixed(3)}</b>` }); const b = D.sweep[k].indexOf(Math.min(...D.sweep[k])); p.text(D.rates[b], D.sweep[k][b], D.sweep[k][b].toFixed(3), { dy: 18, anchor: 'middle' }); }
    },
    async reg(el) {
      const D = await C.data('u19'), K = Object.keys(D.curves), cols = ['--c2', '--c1', '--c3'], n = D.curves[K[0]].val.length, xs = ML.range(n, i => i + 1);
      C.legend(el, [...K.map((k, i) => ({ c: cols[i], label: 'validation loss, ' + k, shape: 'ln' })), { c: '--c2', label: 'training loss, no regularisation', shape: 'da' }]);
      const p = C.plot(el, { w: 900, h: 360, x: [0, 304], y: [0.01, 3], ylog: true, yt: [0.01, 0.03, 0.1, 0.3, 1], yf: v => String(v), xl: 'epoch', yl: 'cross-entropy loss (log scale)', tf: v => v.toFixed(3), label: 'Validation loss of a wide network with and without regularisation' });
      const smooth = v => v.map((_, i) => ML.mean(v.slice(Math.max(0, i - 4), i + 5)));
      p.line(xs, D.curves[K[0]].train.map(v => v < 0.0101 ? null : v), { c: '--c2', w: 1.5, dash: true });
      K.forEach((k, i) => p.line(xs, D.curves[k].val, { c: cols[i], w: 1, op: 0.35 }));
      K.forEach((k, i) => { const v = D.curves[k].val, b = v.indexOf(Math.min(...v)); p.line(xs, smooth(v), { c: cols[i], w: 2.4, label: k }); p.marker(b + 1, v[b], { r: 5.5 }); p.text(b + 1, v[b], `epoch ${b + 1}: ${v[b].toFixed(3)}`, { dy: i === 0 ? -12 : 18, dx: i === 0 ? 8 : 0, anchor: i === 0 ? 'start' : 'middle' }); });
    },
    async compare(el) {
      const S = (await C.data('u19')).scores, net = k => /network/.test(k);
      C.legend(el, [{ c: '--c1', label: 'neural network', shape: 'sq' }, { c: '--mute', label: 'classical model', shape: 'sq' }]);
      C.hbars(el, { items: Object.keys(S).map(k => ({ label: `${k}: accuracy ${S[k].toFixed(3)}`, v: Math.round((1 - S[k]) * 450), c: net(k) ? '--c1' : '--mute' })), xl: 'errors on 450 test images', left: 390, w: 860, fmt: v => String(v), rowH: 30 });
    }
  },
  quiz: [
    { q: 'A 10-class network reports a loss of 2.30 after 20 epochs, the same as at the start. What does the number tell you?', o: ['The network is 23% wrong', 'It is ln(10): the network still assigns about 10% to every class, so nothing has been learned', 'The network has converged', 'The validation set is too small'], a: 1, why: 'Cross-entropy for uniform guessing among K classes is ln K. A loss stuck there means the weights are not moving in a useful direction: the learning rate is far too small or far too large, or inputs and labels are mismatched. Sweep the rate and test whether the network can memorise one batch.' },
    { q: 'SGD trains your network well at a learning rate of 0.3. You switch to Adam and keep 0.3. The loss stays near the level of guessing. Why?', o: ['Adam is a worse optimiser', 'Adam rescales every step by the recent gradient size, so its useful rates are around 0.001 to 0.01; 0.3 is about a hundred times too large', 'Adam needs a larger batch', 'Adam cannot be used with ReLU'], a: 1, why: 'A learning rate has no meaning without its optimiser. In the sweep above SGD is best near 0.3 and Adam near 0.003. Repeat the sweep whenever the optimiser, the batch size or the architecture changes.' },
    { q: 'Training loss is 0.0001 and still falling. Validation loss reached its minimum 250 epochs ago and has risen since. What is the right move?', o: ['Train longer until validation follows', 'Raise the learning rate', 'Keep the weights from the epoch with the lowest validation loss, and add regularisation or data if you need a better minimum', 'Evaluate on the training set instead'], a: 2, why: 'The network is memorising the training images. Early stopping keeps the best epoch at no cost. Weight decay, dropout, augmentation or more data lower the validation minimum itself, as the wide-network figure shows.' },
    { q: 'In the first lab, gradient descent needs thousands of steps on the raw temperature and a dozen after standardising. What changed?', o: ['The data contain less noise', 'The minimum moved closer to the start', 'The loss surface changed from a narrow valley to a round bowl, so one learning rate suits every direction', 'Standardising makes the model non-linear'], a: 2, why: 'On the raw scale the curvature differs by a factor of about 1,455 between directions. The learning rate must be small enough for the steepest one and is then far too small for the flattest. Standardising equalises the curvatures. The same holds for the inputs of every network.' }
  ]
});
