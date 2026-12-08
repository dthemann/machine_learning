C.unit('20', {
  labs: {
    async lora({ ctl, out }) {
      const P = { unit: { name: 'The word-vector table of this unit', total: 334215, layers: 1, mats: { table: [[6651, 50]] }, sets: [['table', 'the vector table']] },
        bert: { name: 'An encoder of BERT-base size', total: 110e6, layers: 12, d: 768, ff: 3072 }, l7: { name: 'A 7-billion-weight language model', total: 6.74e9, layers: 32, d: 4096, ff: 11008 }, l70: { name: 'A 70-billion-weight language model', total: 69e9, layers: 80, d: 8192, ff: 28672 } };
      for (const k of ['bert', 'l7', 'l70']) { const m = P[k]; m.mats = { qv: [[m.d, m.d], [m.d, m.d]], attn: [[m.d, m.d], [m.d, m.d], [m.d, m.d], [m.d, m.d]], all: [[m.d, m.d], [m.d, m.d], [m.d, m.d], [m.d, m.d], [m.ff, m.d], [m.d, m.ff]] }; m.sets = [['qv', 'query + value'], ['attn', 'all four attention matrices'], ['all', 'attention + feed-forward']]; }
      let model = 'l7', set = 'qv', rank = 8; const ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256];
      C.seg(ctl, { label: 'Model', options: [['unit', 'this unit'], ['bert', '110 million'], ['l7', '7 billion'], ['l70', '70 billion']], value: model, on: v => { model = v; set = P[v].sets[0][0]; targets(); draw(); } });
      const tbox = C.$('div'); ctl.append(tbox);
      const targets = () => { tbox.replaceChildren(); C.seg(tbox, { label: 'Adapted matrices in every layer', options: P[model].sets, value: set, on: v => { set = v; draw(); } }); };
      C.slider(ctl, { label: 'Rank r', min: 0, max: 8, step: 1, value: 3, fmt: i => String(ranks[i]), on: i => { rank = ranks[i]; draw(); } });
      const say = C.msg(ctl), st = C.stats(out, [['w', 'Trainable adapter weights'], ['s', 'Share of the model'], ['f', 'Adapter file'], ['m', 'Model file']]), box = C.$('div'); out.append(box);
      const size = b => b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(b >= 1e7 ? 0 : 1) + ' MB' : Math.max(1, Math.round(b / 1e3)) + ' kB';
      function draw() {
        const m = P[model], mats = m.mats[set], per = ML.sum(mats.map(([o, i]) => Math.min(rank, o, i) * (o + i))), w = per * m.layers, full = ML.sum(mats.map(([o, i]) => o * i)) * m.layers;
        st.set('w', C.big(w), `${mats.length} matri${mats.length > 1 ? 'ces' : 'x'} × ${m.layers} layer${m.layers > 1 ? 's' : ''}`); st.set('s', (w / m.total * 100 < 0.1 ? (w / m.total * 100).toFixed(3) : (w / m.total * 100).toFixed(2)) + '%', 'of ' + C.big(m.total) + ' weights'); st.set('f', size(w * 2), '16 bits per weight'); st.set('m', size(m.total * 2), '16 bits per weight');
        box.replaceChildren(); C.hbars(box, { items: [{ label: 'full fine-tuning: every weight of the model', v: Math.log10(m.total), c: '--mute' }, { label: 'the adapted matrices themselves', v: Math.log10(full), c: '--mute' }, { label: `LoRA at rank ${rank}`, v: Math.log10(w), c: '--c1' }], xl: 'trainable weights (each step is a factor of ten)', left: 270, w: 640, fmt: v => C.big(Math.round(10 ** v)), tf: v => v >= 9 ? `${10 ** (v - 9)} bn` : v >= 6 ? `${10 ** (v - 6)} M` : v >= 3 ? `${10 ** (v - 3)} k` : String(10 ** v), domain: [0, 11.6], rowH: 32 });
        say(`<b>${m.name}.</b> Rank ${rank} trains ${C.big(w)} weights where full fine-tuning trains ${C.big(m.total)}: one weight in ${C.big(Math.round(m.total / w))}.` + (model === 'unit' ? ' This is the adapter of the experiment above.' : ' One base model can serve many tasks, each with its own small adapter file.'));
      }
      targets(); draw();
    },
    async score({ ctl, out }) {
      const REF = 'The medicine should be taken twice a day after meals.';
      // seven short pairs quoted from the English test set of the STS Benchmark (Cer and others, 2017), with the mean rating by people
      const EX = [['never', 'You should do it.', 'You should never do it.', 1], ['potato', 'The lady peeled the potatoe.', 'A woman is peeling a potato.', 4.75], ['worry', 'You do not need to worry.', 'You don\'t have to worry.', 5], ['harp', 'A man is playing a harp.', 'A man is playing a keyboard.', 1.5],
        ['ankle', 'One woman is measuring another woman\'s ankle.', 'A woman measures another woman\'s ankle.', 5], ['yellow car', 'A yellow car speeds along a snowy field.', 'A yellow car drives quickly in the snow.', 4.4], ['World Cup', 'World Cup live: France 0-0 Germany', 'World Cup live: Germany 0-0 Ghana', 1.4]]
        .map(([tag, a, b, h]) => ({ label: `Rated by people: “${tag}”`, a, b, h }))
        .concat([{ label: 'Constructed: a wrong dosing interval', a: REF, b: 'The medicine should be taken twice a week after meals.' }, { label: 'Constructed: a correct paraphrase', a: REF, b: 'Take the drug two times daily, following food.' }]);
      const sel = C.$('select', { 'aria-label': 'Example' }, EX.map((e, i) => C.$('option', { value: i, text: e.label }))), ta = C.$('textarea', { rows: 2, 'aria-label': 'Reference text' }), tb = C.$('textarea', { rows: 2, 'aria-label': 'Candidate text' });
      ctl.append(C.$('div', { class: 'ctlg' }, C.$('div', { class: 'row' }, C.$('span', { text: 'Example' })), sel), C.$('div', { class: 'ctlg' }, C.$('div', { class: 'row' }, C.$('span', { text: 'Reference' })), ta), C.$('div', { class: 'ctlg' }, C.$('div', { class: 'row' }, C.$('span', { text: 'Candidate' })), tb));
      const say = C.msg(ctl), view = C.$('div'), st = C.stats(out, [['f', 'Token F1'], ['r', 'ROUGE-L'], ['b', 'BLEU'], ['h', 'Rating by people']]); out.insertBefore(view, out.firstChild); const detail = C.$('p', { class: 'recipe-h' }); out.append(detail);
      let human = null;
      const marked = (text, other) => { const bag = ML.ngrams(ML.tok(other), 1), used = new Map(); return C.$('p', { class: 'toks' }, (text.match(/\S+/g) || []).map(w => { const k = ML.tok(w).join(' '), n = used.get(k) || 0, hit = k && n < (bag.get(k) || 0); if (hit) used.set(k, n + 1); return C.$('span', { class: hit ? 'hit' : '', text: w }); })); };
      function load(i) { const e = EX[i]; ta.value = e.a; tb.value = e.b; human = e.h ?? null; draw(); }
      function draw() {
        const a = ta.value, b = tb.value, f = ML.tokenF1(b, a), r = ML.rougeL(b, a), bl = ML.bleu(b, a), nc = ML.tok(b).length;
        view.replaceChildren(C.$('p', { class: 'toks-h', text: 'Reference' }), marked(a, b), C.$('p', { class: 'toks-h', text: 'Candidate' }), marked(b, a));
        st.set('f', f.f.toFixed(2), `precision ${f.p.toFixed(2)}, recall ${f.r.toFixed(2)}`); st.set('r', r.f.toFixed(2), `longest common subsequence: ${r.lcs} word${r.lcs === 1 ? '' : 's'}`); st.set('b', bl.score.toFixed(2), `brevity penalty ${bl.bp.toFixed(2)}`); st.set('h', human == null ? '–' : human.toFixed(2).replace(/\.?0+$/, '') + ' of 5', human == null ? 'no rating for this text' : 'mean of several raters');
        detail.textContent = nc ? 'Share of the candidate’s word sequences found in the reference: ' + bl.p.map((v, n) => `${n + 1}-word ${C.pct(v, 0)}`).join(' · ') : '';
        say(human == null ? 'Overlap metrics compare wording. Whether the meaning is preserved is a different question, and they cannot answer it.'
          : human >= 4 && f.f < 0.5 ? `<b>Same meaning, different words.</b> People rated the pair ${human} of 5. The overlap metrics see little in common.`
          : human <= 2 && f.f > 0.6 ? `<b>Same words, different meaning.</b> People rated the pair ${human} of 5. The overlap metrics see near-identical sentences.`
          : `People rated the pair ${human} of 5. Here the overlap metrics point the same way.`);
      }
      sel.addEventListener('change', () => load(+sel.value)); for (const el of [ta, tb]) el.addEventListener('input', () => { human = null; draw(); });
      load(0);
    },
    async sts({ ctl, out }) {
      // the sentence texts are optional: they come in data/u20_sts.json (tools/fetch_sts.py) or, in a hosted copy, inside data/u20.json
      const D = await C.data('u20'), S = D.sts, T = S.s1 ? S : await C.data('u20_sts').catch(() => null), n = S.human.length, K = { f1: ['Token F1', 'token F1'], rl: ['ROUGE-L', 'ROUGE-L'], bleu: ['BLEU', 'BLEU'] }; let key = 'f1';
      C.seg(ctl, { label: 'Metric', options: Object.keys(K).map(k => [k, K[k][0]]), value: key, on: v => { key = v; draw(); } });
      const say = C.msg(ctl), jit = ML.range(n, i => ((i * 7919) % 100) / 100 * 0.16 - 0.08);
      const p = C.plot(out, { w: 900, h: 420, x: [-0.25, 5.25], y: [-0.04, 1.04], xl: 'similarity rating by people (0 = unrelated, 5 = same meaning)', yl: 'metric score', xt: [0, 1, 2, 3, 4, 5], yt: [0, 0.25, 0.5, 0.75, 1], table: false, label: 'Metric score against human similarity rating for 1,379 sentence pairs' });
      const st = C.stats(out, [['r', 'Rank correlation with people'], ['a', 'Same meaning, low score'], ['b', 'Different meaning, high score']]);
      if (!T) out.append(C.$('p', { class: 'recipe-h', html: 'The sentence texts are not installed, so a dot shows its numbers only. Run <code>python tools/fetch_sts.py</code> once to see the two sentences as well.' }));
      function draw() {
        const v = S[key], lowhi = ML.range(n).filter(i => S.human[i] >= 4 && v[i] < 0.5).length, hilow = ML.range(n).filter(i => S.human[i] <= 1.5 && v[i] >= 0.6).length, nh = S.human.filter(h => h >= 4).length, nl = S.human.filter(h => h <= 1.5).length;
        p.clear(); p.rect(3.9, -0.04, 5.25, 0.5, { c: '--c2', op: 0.07 }); p.rect(-0.25, 0.6, 1.6, 1.04, { c: '--c2', op: 0.07 });
        p.dots(S.human.map((h, i) => h + jit[i]), v, { c: '--c1', r: 2.6, ring: 0, op: 0.45, tip: i => (T ? `<b>${C.esc(T.s1[i])}</b><br><b>${C.esc(T.s2[i])}</b><br>` : '') + `people: ${S.human[i]} of 5 · ${K[key][1]}: ${v[i].toFixed(2)}` });
        const bins = ML.range(10, b => b * 0.5), med = bins.map(b => { const g = ML.range(n).filter(i => S.human[i] >= b && S.human[i] < b + 0.5 + (b === 4.5 ? 0.01 : 0)).map(i => v[i]); return g.length ? ML.quantile(g, 0.5) : null; });
        p.line(bins.map(b => b + 0.25), med, { c: '--ink', w: 2.5 }); p.text(4.75, med[9], 'median', { dy: -10, anchor: 'middle' });
        p.text(4.55, 0.02, 'same meaning, low score', { anchor: 'middle', dy: 4 }); p.text(0.65, 1.0, 'different meaning, high score', { anchor: 'middle', dy: 4 });
        st.set('r', D.sts.rho[{ f1: 'token F1', rl: 'ROUGE-L', bleu: 'BLEU' }[key]].toFixed(2), '1 would be perfect agreement'); st.set('a', C.pct(lowhi / nh, 0), `${lowhi} of the ${nh} pairs rated 4 or higher score below 0.5`); st.set('b', C.pct(hilow / nl, 0), `${hilow} of the ${nl} pairs rated 1.5 or lower score 0.6 or more`);
        say(`<b>${K[key][0]}.</b> The median rises with the human rating, and single pairs scatter widely around it. A score for one output says little; an average over many outputs says more.`);
      }
      draw();
    }
  },
  figs: {
    async curve(el) {
      const D = await C.data('u20'), cols = { 'TF-IDF + logistic regression': '--mute', scratch: '--c2', probe: '--c3', finetune: '--c1', lora: '--c5' }, names = { 'TF-IDF + logistic regression': 'classical baseline: TF-IDF + logistic regression', scratch: 'network from scratch', probe: 'linear probe on frozen pretrained vectors', finetune: 'full fine-tuning', lora: 'LoRA, rank ' + D.best_rank };
      C.legend(el, D.methods.map(m => ({ c: cols[m], label: names[m], shape: m[0] === 'T' ? 'da' : 'ln' })));
      const p = C.plot(el, { w: 900, h: 380, x: [42, 4000], y: [0.66, 1], xlog: true, xt: D.sizes, xf: v => C.big(v), xl: 'labelled messages used for training (log scale)', yl: 'average precision on the test messages', yt: [0.7, 0.8, 0.9, 1], tf: v => v.toFixed(3), label: 'Average precision by number of labelled messages for five strategies' });
      for (const m of D.methods) { p.line(D.sizes, D.mean[m], { c: cols[m], w: m[0] === 'T' ? 2 : 2.5, dash: m[0] === 'T', label: names[m] }); p.dots(D.sizes, D.mean[m], { c: cols[m], r: 4, tip: i => `<b>${names[m]}</b><br>${C.big(D.sizes[i])} labelled messages<br>average precision <b>${D.mean[m][i].toFixed(3)}</b>` + (D.lo[m][i] !== D.hi[m][i] ? `<br>five draws: ${D.lo[m][i].toFixed(3)} to ${D.hi[m][i].toFixed(3)}` : '') }); }
    },
    async knobs(el) {
      const D = await C.data('u20'), row = C.$('div', { class: 'two' }), cap = el.querySelector('figcaption'), a = C.$('div'), b = C.$('div'); el.insertBefore(row, cap); row.append(a, b);
      const rates = Object.keys(D.rate_sweep).map(Number), rv = Object.values(D.rate_sweep), ranks = Object.keys(D.rank_sweep).map(Number), kv = Object.values(D.rank_sweep);
      const p = C.plot(a, { w: 450, h: 300, x: [0.00005, 0.2], y: [0.85, 0.93], xlog: true, xt: rates, xf: v => String(v), yt: [0.86, 0.88, 0.9, 0.92], xl: 'learning rate of the pretrained vectors', yl: 'validation average precision', table: false, minw: 260, label: 'Full fine-tuning: learning-rate sweep' });
      p.line(rates, rv, { c: '--c1', w: 2.5 }); p.dots(rates, rv, { c: '--c1', r: 4.5, tip: i => `learning rate <b>${rates[i]}</b><br>average precision <b>${rv[i].toFixed(3)}</b>` }); rv.forEach((v, i) => p.text(rates[i], v, v.toFixed(3), { dy: -11, anchor: 'middle' })); p.text(null, null, 'Full fine-tuning', { px: p.m.l + p.pw - 8, py: p.m.t + 14, cls: 'ttl', anchor: 'end' });
      const q = C.plot(b, { w: 450, h: 300, x: [0.8, 20], y: [0.85, 0.93], xlog: true, xt: ranks, xf: v => String(v), yt: [0.86, 0.88, 0.9, 0.92], xl: 'LoRA rank r', yl: 'validation average precision', table: false, minw: 260, label: 'LoRA: rank sweep' });
      q.line(ranks, kv, { c: '--c5', w: 2.5 }); q.dots(ranks, kv, { c: '--c5', r: 4.5, tip: i => `rank <b>${ranks[i]}</b>: ${C.big(ranks[i] * (D.vocab + 50))} adapter weights<br>average precision <b>${kv[i].toFixed(3)}</b>` }); kv.forEach((v, i) => q.text(ranks[i], v, v.toFixed(3), { dy: -11, anchor: 'middle' })); q.text(null, null, 'LoRA', { px: q.m.l + q.pw - 8, py: q.m.t + 14, cls: 'ttl', anchor: 'end' });
    },
    async rho(el) {
      const R = (await C.data('u20')).sts.rho, mine = [['BLEU', R['BLEU']], ['pretrained word vectors (50 dimensions), mean, cosine', R['pretrained word vectors, cosine']], ['ROUGE-L', R['ROUGE-L']], ['token F1', R['token F1']], ['TF-IDF cosine', R['TF-IDF cosine']]].sort((a, b) => a[1] - b[1]);
      const pub = [['published: mean of 300-dimensional GloVe vectors', 0.580], ['published: sentence encoder trained on other data (SBERT-NLI-large)', 0.792], ['published: fine-tuned on this benchmark (SBERT-STSb-base)', 0.847]];
      C.legend(el, [{ c: '--c1', label: 'computed in this unit', shape: 'sq' }, { c: '--mute', label: 'published by Reimers and Gurevych (2019), not run here', shape: 'ho' }]);
      const root = C.hbars(el, { items: [...mine.map(([l, v]) => ({ label: l, v, c: '--c1' })), ...pub.map(([l, v]) => ({ label: l, v, c: '--mute' }))], xl: 'rank correlation with the human rating (Spearman)', left: 440, w: 900, fmt: v => v.toFixed(2), domain: [0, 1], rowH: 28 });
      const paths = root.querySelectorAll('path'); pub.forEach((_, k) => { const e = paths[mine.length + k]; if (e) { e.style.fill = 'var(--pan)'; e.style.stroke = 'var(--mute)'; e.style.strokeWidth = '2px'; } });
    }
  },
  quiz: [
    { q: 'You have 60 labelled examples for a text classification task and a pretrained model. Which plan is the most sensible first step?', o: ['Train the same architecture from scratch on the 60 examples', 'Freeze the pretrained model, train a small head on its features, and compare with a classical baseline', 'Fully fine-tune all weights with a large learning rate', 'Collect 100,000 labels before trying anything'], a: 1, why: 'With few labels, pretrained features carry most of the information: in the experiment, 50 labels gave 0.70 from scratch and 0.80 to 0.87 with the pretrained vectors. A frozen probe is cheap and hard to get wrong. LoRA is the next step when the probe stops improving. The classical baseline tells you whether any of it is needed.' },
    { q: 'During full fine-tuning the validation score first rises, then collapses below the score of the frozen probe. What is the most likely cause?', o: ['The head is too small', 'The learning rate for the pretrained weights is too large: they are overwritten faster than the few labels can guide them', 'The model needs more epochs', 'The validation set is too large'], a: 1, why: 'Pretrained weights encode what was learned from far more data than the new task provides. Large steps destroy that structure. Use a rate 10 to 100 times smaller than for training from scratch, stop early, or keep the base frozen and train LoRA adapters.' },
    { q: 'A LoRA adapter of rank 8 is added to one 4,096 × 4,096 weight matrix. How many weights are trained, compared with the matrix itself?', o: ['8 against 16.8 million', '65,536 against 16.8 million: about 0.4%', '32,768 against 4,096', '16.8 million: LoRA trains the full matrix'], a: 1, why: 'A has 8 × 4,096 weights and B has 4,096 × 8: together 8 × (4,096 + 4,096) = 65,536. The matrix has 4,096² = 16,777,216. The lab scales this to whole models: rank 8 on two matrices in each of 32 layers gives 4.2 million weights for a 7-billion-weight model.' },
    { q: '“You should never do it” scores a token F1 of 0.89 against the reference “You should do it”. People rated the pair 1 of 5. What follows for evaluating a text generator?', o: ['Token F1 should be replaced by BLEU', 'Overlap metrics measure shared wording; where meaning matters, validate the metric against human ratings and add checks for negations and numbers', 'The human raters were wrong', 'The reference should be longer'], a: 1, why: 'BLEU and ROUGE have the same blind spot: all three count shared words. On 1,379 rated pairs their rank correlation with people is 0.38 to 0.56. They are useful as cheap regression tests on averages, not as the judge of a single answer. For meaning, use a validated model judge or people.' }
  ]
});
