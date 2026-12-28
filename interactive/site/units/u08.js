C.unit('08', {
  labs: {
    async gauss({ ctl, out }) {
      const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]), Xtr = ML.pick(raw, tr), ytr = ML.pick(D.y, tr);
      const emp = [0, 1, 2].map(k => ytr.filter(v => v === k).length / ytr.length), info = { nb: ['Gaussian naive Bayes', 12], lda: ['LDA', 9], qda: ['QDA', 15] };
      let kind = 'nb';
      C.seg(ctl, { label: 'Model', options: [['nb', 'Naive Bayes'], ['lda', 'LDA'], ['qda', 'QDA']], value: kind, on: v => { kind = v; draw(); } });
      const sP = C.slider(ctl, { label: 'Prior for Chinstrap', min: 0.02, max: 0.9, step: 0.01, value: Math.round(emp[1] * 100) / 100, fmt: v => C.pct(v, 0), on: draw, hint: 'share in the training data: ' + C.pct(emp[1], 0) });
      C.button(ctl, { label: 'Reset prior', on: () => { sP.set(Math.round(emp[1] * 100) / 100); draw(); } });
      const say = C.msg(ctl);
      C.legend(out, [...D.names.map((s, k) => ({ c: C.CLS[k], label: s })), { c: '--mute', label: 'training' }, { c: '--mute', label: 'test', shape: 'ho' }, { c: '--ink', label: '95% ellipse of each fitted class', shape: 'ln' }]);
      const p = C.plot(out, { w: 660, h: 400, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', grid: false, table: false, label: 'Gaussian class densities and the resulting decision map' }), fld = C.field(p);
      const st = C.stats(out, [['tr', 'Training accuracy'], ['te', 'Test accuracy'], ['np', 'Fitted parameters']]);
      function draw() {
        const pc = sP.value, rest = (1 - pc) / (emp[0] + emp[2]), pri = [emp[0] * rest, pc, emp[2] * rest], m = ML.gauss(Xtr, ytr, 3, kind, pri), acc = idx => ML.acc(idx.map(i => ML.argmax(m.proba(raw[i]))), ML.pick(D.y, idx));
        fld.draw((x, y) => m.proba([x, y])); p.clear(); p.dots(D.bl, D.bd, { c: i => C.CLS[D.y[i]], hollow: i => !!D.test[i], r: 3.4 });
        m.mu.forEach((mu, k) => { p.ellipse(mu, m.cov[k], 2.45, { c: '--ink', w: 2 }); p.marker(mu[0], mu[1], { r: 5 }); });
        st.set('tr', C.pct(acc(tr))); st.set('te', C.pct(acc(te))); st.set('np', String(info[kind][1]), 'means, variances, covariances');
        say(kind === 'nb' ? '<b>Naive Bayes:</b> independent features, so every ellipse is aligned with the axes.' : kind === 'lda' ? '<b>LDA:</b> one shared covariance. The three ellipses are copies of each other and the borders are straight.' : '<b>QDA:</b> each species has its own tilt and spread; the borders are curved.');
      }
      draw();
    },
    async spam({ ctl, out }) {
      const D = await C.data('u08'), $ = C.$, V = D.w.length, ix = new Map(D.w.map((w, i) => [w, i])), ts = ML.sum(D.s), th = ML.sum(D.h);
      const ex = ['Congratulations, you have won a free prize! Call now to claim', 'Are we still meeting for lunch tomorrow?', 'Call me when you are free tonight'];
      const ta = $('textarea', { id: 'u08msg', rows: 3, style: 'width:100%;font:16px/1.4 var(--text);padding:10px;border:1px solid var(--rule);border-radius:8px;background:var(--bg);color:var(--ink);resize:vertical', 'aria-label': 'Message to classify' }); ta.value = ex[0];
      const box = $('div', { class: 'ctlg', style: 'grid-column:1/-1' }, $('label', { for: 'u08msg', text: 'Message' }), ta, $('div', { class: 'seg' }, ex.map((e, i) => $('button', { type: 'button', text: 'Example ' + (i + 1), onclick() { ta.value = e; draw(); } })))); ctl.append(box);
      const sA = C.slider(ctl, { label: 'Smoothing α', min: -2, max: 1, step: 0.5, value: 1, log: true, fmt: v => String(+v.toPrecision(2)), on: draw });
      const st = C.stats(out, [['p', 'P(spam)'], ['l', 'Log-odds of spam'], ['k', 'Known words'], ['u', 'Ignored words']]), bars = $('div'), say = C.msg(out); out.insertBefore(bars, out.lastChild);
      ta.addEventListener('input', draw);
      function draw() {
        const a = sA.value, toks = (ta.value.toLowerCase().match(/\b\w\w+\b/g) || []), cnt = new Map(), unk = [];
        for (const t of toks) { if (ix.has(t)) cnt.set(t, (cnt.get(t) || 0) + 1); else if (!unk.includes(t)) unk.push(t); }
        const lr = w => { const i = ix.get(w); return Math.log((D.s[i] + a) / (ts + a * V)) - Math.log((D.h[i] + a) / (th + a * V)); }, prior = Math.log(D.nspam / D.nham);
        const items = [...cnt.entries()].map(([w, c]) => ({ label: c > 1 ? `${w} × ${c}` : w, v: c * lr(w) })).sort((x, y) => Math.abs(y.v) - Math.abs(x.v)), z = prior + ML.sum(items.map(i => i.v)), pr = 1 / (1 + Math.exp(-z));
        bars.replaceChildren(); C.hbars(bars, { items: [{ label: 'prior: 13% of messages are spam', v: prior, c: '--mute' }, ...items.slice(0, 14).map(i => ({ label: i.label, v: i.v, c: i.v > 0 ? '--c2' : '--c1' }))], xl: 'contribution to the log-odds of spam (right: towards spam, left: towards ham)', left: 230, w: 860, fmt: v => (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2) });
        st.set('p', pr > 0.9999 ? '> 0.9999' : pr < 0.0001 ? '< 0.0001' : pr.toFixed(4), pr >= 0.5 ? 'classified as spam' : 'classified as ham'); st.set('l', (z > 0 ? '+' : '−') + Math.abs(z).toFixed(2)); st.set('k', String(cnt.size)); st.set('u', String(unk.length), unk.slice(0, 4).join(', '));
        say(items.length > 14 ? `Showing the 14 strongest of ${items.length} words; the total uses all of them.` : toks.length ? '' : 'Type at least one word of two or more letters.');
      }
      draw();
    }
  },
  quiz: [
    { q: 'What is “naive” about naive Bayes?', o: ['It ignores the prior', 'It assumes the features are independent of each other within each class', 'It assumes all classes are equally likely', 'It uses a linear boundary'], a: 1, why: 'The class-conditional density is modelled as a product of one-dimensional densities. That removes every covariance from the model, which is rarely true and is the reason so few parameters are needed.' },
    { q: 'LDA and QDA both fit one Gaussian per class. Why are LDA\'s boundaries straight?', o: ['LDA uses fewer training rows', 'With a shared covariance the quadratic terms of the log-densities cancel between classes', 'LDA standardises the features', 'LDA ignores the priors'], a: 1, why: 'The log of a Gaussian density is quadratic in x. Subtracting two such expressions with the same covariance matrix removes the x²-terms and leaves a linear function, so the set where two posteriors are equal is a line.' },
    { q: 'A test message contains a word that never occurred in any ham training message. What happens without smoothing (α = 0)?', o: ['The word is ignored', 'P(word | ham) = 0, so the message can never be classified as ham, whatever its other words say', 'The model raises an error', 'The prior decides'], a: 1, why: 'A zero factor makes the whole product zero. Smoothing adds α pseudo-occurrences of every word to each class, so unseen words become unlikely but possible.' },
    { q: '“Call me when you are free tonight” contains two strong spam words and is still classified as ham with P(spam) = 0.007. Why?', o: ['The model reads the word order', 'Evidence adds up in log-odds: the prior and the ham-like words “me”, “when”, “you”, “are” outweigh “call” and “free”', 'Short messages are always ham', 'Smoothing removed the spam words'], a: 1, why: 'The model has no notion of context or order; it sums one number per word and adds the prior log-odds, which start out negative because only 13% of messages are spam. Here the sum of the everyday words is larger than the sum of the two spam words.' }
  ]
});
