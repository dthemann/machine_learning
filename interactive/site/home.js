/* Home page: the hero map, the unit index with drawn glyphs, the study plan and the data table. */
(function () {
'use strict';
const C = window.C, $ = C.$, ML = window.ML;

/* one small drawing per unit; ink strokes, one highlighted element */
const G = {
  '01': '<rect x="4" y="16" width="30" height="12" rx="2" class="s"/><rect x="36" y="16" width="11" height="12" rx="2" class="s"/><rect x="49" y="16" width="11" height="12" rx="2" class="h"/>',
  '02': '<path d="M6 8h20v8H6zM6 20h20v8H6zM6 32h20v8H6z" class="s"/><path d="M34 24h10m-4-4 4 4-4 4" class="s"/><rect x="48" y="8" width="12" height="8" class="s"/><rect x="48" y="20" width="12" height="8" class="h"/><rect x="48" y="32" width="12" height="8" class="s"/>',
  '03': '<path d="M6 38 58 10" class="h2"/><g class="d"><circle cx="12" cy="33"/><circle cx="20" cy="34"/><circle cx="27" cy="24"/><circle cx="35" cy="26"/><circle cx="43" cy="15"/><circle cx="52" cy="17"/></g>',
  '04': '<path d="M6 10C20 44 40 44 58 12" class="s"/><path d="M32 6v36" class="h2"/>',
  '05': '<path d="M4 38c22 0 22-30 56-30" class="s"/><path d="M32 6v36" class="h2"/>',
  '06': '<g class="s"><path d="M6 10h52M6 19h52M6 28h52M6 37h52"/></g><g class="h2"><path d="M6 10h13M19 19h13M32 28h13M45 37h13"/></g>',
  '07': '<circle cx="32" cy="24" r="15" class="s"/><g class="d"><circle cx="24" cy="18"/><circle cx="40" cy="28"/><circle cx="28" cy="33"/><circle cx="54" cy="10"/><circle cx="8" cy="38"/></g><circle cx="32" cy="24" r="4" class="h"/>',
  '08': '<path d="M4 40c10 0 10-30 18-30s8 30 18 30" class="s"/><path d="M24 40c10 0 10-30 18-30s8 30 18 30" class="h2"/>',
  '09': '<path d="M12 44 44 4M22 44 54 4" class="s" stroke-dasharray="3 3"/><path d="M17 44 49 4" class="h2"/><g class="d"><circle cx="12" cy="18"/><circle cx="20" cy="10"/><circle cx="48" cy="34"/><circle cx="54" cy="24"/></g>',
  '10': '<path d="M32 8 16 22M32 8l16 14M16 22 8 38M16 22l8 16M48 22l-8 16M48 22l8 16" class="s"/><circle cx="32" cy="8" r="4" class="h"/>',
  '11': '<g class="s"><path d="M12 12 6 24M12 12l6 12M12 12v-6M32 16l-6 12M32 16l6 12M32 16v-8M52 12l-6 12M52 12l6 12M52 12v-6"/></g><path d="M6 38h52" class="h2"/>',
  '12': '<path d="M6 40h10v-8h10v-8h10v-8h10v-8h12" class="s"/><path d="M6 44C24 40 40 26 58 6" class="h2"/>',
  '13': '<g class="d"><circle cx="10" cy="10"/><circle cx="24" cy="10"/><circle cx="38" cy="10"/><circle cx="52" cy="10"/><circle cx="10" cy="24"/><circle cx="24" cy="24"/><circle cx="52" cy="24"/><circle cx="10" cy="38"/><circle cx="24" cy="38"/><circle cx="38" cy="38"/><circle cx="52" cy="38"/></g><circle cx="38" cy="24" r="5" class="h"/>',
  '14': '<g class="s"><path d="M8 42V30M16 42V18M24 42V10M32 42V16M40 42V30"/></g><path d="M48 42V34M56 42V38" class="h2"/><path d="M44 6v38" class="s" stroke-dasharray="3 3"/>',
  '15': '<path d="M8 10h44M8 20h30M8 30h18" class="s" stroke-width="5"/><path d="M8 40h8" class="h2" stroke-width="5"/>',
  '16': '<g class="d"><circle cx="12" cy="12"/><circle cx="18" cy="18"/><circle cx="10" cy="20"/><circle cx="46" cy="10"/><circle cx="54" cy="14"/><circle cx="50" cy="20"/></g><g class="h"><circle cx="28" cy="36" r="3"/><circle cx="36" cy="40" r="3"/><circle cx="34" cy="32" r="3"/></g>',
  '17': '<path d="M8 42V6M8 42h50" class="s"/><path d="M12 38 54 10" class="h2"/><g class="d"><circle cx="22" cy="22"/><circle cx="36" cy="30"/><circle cx="40" cy="12"/></g>',
  '18': '<path d="M4 34l8-10 8 6 8-14 8 8" class="s"/><path d="M36 24l8-12 8 6 8-10" class="h2" stroke-dasharray="4 3"/>',
  '19': '<g class="s"><path d="M10 12 32 8M10 12l22 16M10 12l22 28M10 36 32 8M10 36l22-8M10 36l22 4M32 8l22 16M32 28l22-4M32 40 54 24"/></g><g class="d"><circle cx="10" cy="12"/><circle cx="10" cy="36"/><circle cx="32" cy="8"/><circle cx="32" cy="28"/><circle cx="32" cy="40"/></g><circle cx="54" cy="24" r="4" class="h"/>',
  '20': '<rect x="10" y="30" width="44" height="9" rx="2" class="s"/><rect x="10" y="18" width="44" height="9" rx="2" class="s"/><rect x="10" y="6" width="44" height="9" rx="2" class="h"/>',
  '21': '<path d="M6 40h52M6 40V6" class="s"/><path d="M8 30l8-2 8 1 8-3" class="s"/><path d="M32 26l8-8 8-6 8-4" class="h2"/><path d="M32 6v34" class="s" stroke-dasharray="3 3"/>',
  '22': '<path d="M32 6v34M14 14h36M22 40h20" class="s"/><path d="M14 14 6 28h16z" class="s"/><path d="M50 14l-8 14h16z" class="h"/>',
  '23': '<path d="M8 38h10l6-10h10l6-10h10l6-10" class="s"/><circle cx="8" cy="38" r="3" class="h"/><circle cx="56" cy="8" r="4" class="h"/><path d="M16 44h40" class="h2"/>'
};
const glyph = id => `<svg viewBox="0 0 64 48" aria-hidden="true"><style>.s{fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.h{fill:var(--hi);stroke:currentColor;stroke-width:2}.h2{fill:none;stroke:var(--hi);stroke-width:3.5;stroke-linecap:round}.d circle{r:2.6px;fill:currentColor}</style>${G[id]}</svg>`;
const hm = m => `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')}`;

let built = false, heroState = null;
function index() {
  const done = new Set(C.done()), box = document.getElementById('parts'); box.replaceChildren();
  C.PARTS.forEach((name, pi) => {
    const us = C.UNITS.filter(u => u.part === pi), min = us.reduce((s, u) => s + u.min, 0);
    box.append($('div', { class: 'part' }, $('h3', null, $('i', { text: 'PART ' + 'I II III IV V VI'.split(' ')[pi] }), name, $('small', { text: `${us.length} units · ${hm(min)}` })),
      $('div', { class: 'cards' }, us.map(u => $('a', { class: 'card' + (done.has(u.id) ? ' dn' : '') + (+u.id > C.READY ? ' soon' : ''), href: '#unit-' + u.id, html: glyph(u.id) }, $('b', { text: `${+u.id}. ${u.t}` }), $('p', { text: u.s }), $('span', { class: 'mt' }, $('span', { text: u.min + ' min' }), $('span', { text: +u.id > C.READY ? 'in preparation' : u.data })), $('span', { class: 'ck', 'aria-label': done.has(u.id) ? 'completed' : 'not yet completed' }))))));
  });
  const next = C.UNITS.find(u => !done.has(u.id)), res = document.getElementById('resume');
  if (next && done.size) { res.href = '#unit-' + next.id; res.textContent = `Continue with unit ${+next.id}`; } else if (!next) { res.href = '#index'; res.textContent = 'All units complete'; }
}
function plan() {
  const weeks = [['Week 1', '01', '05'], ['Week 2', '06', '10'], ['Week 3', '11', '15'], ['Week 4', '16', '19'], ['Week 5', '20', '23']], tb = document.getElementById('planTab');
  tb.replaceChildren($('tr', null, $('th', { text: 'Week' }), $('th', { text: 'Units' }), $('th', { text: 'What you can do afterwards' }), $('th', { class: 'n', text: 'Core time' })));
  const after = ['Frame a prediction problem, prepare data safely, fit linear and logistic models, and read their metrics.', 'Validate properly and say how sure a score is. Use k-NN, naive Bayes, support vector machines and decision trees.', 'Use forests and boosting, tune them systematically, set decision thresholds on calibrated probabilities, and explain a model.', 'Find groups and unusual points without labels, reduce dimensions, forecast with honest backtests, and train a small network.', 'Fine-tune a pretrained model, watch a model in production, check it for fairness, and carry one case from the question to the monitoring plan.'];
  weeks.forEach(([w, a, b], i) => { const us = C.UNITS.filter(u => u.id >= a && u.id <= b); tb.append($('tr', null, $('td', { text: w }), $('td', { text: `${+a}–${+b}: ` + us.map(u => u.t.split(':')[0]).join(' · ') }), $('td', { text: after[i] }), $('td', { class: 'n', text: hm(us.reduce((s, u) => s + u.min, 0)) }))); });
  tb.append($('tr', null, $('td', { text: 'Total' }), $('td'), $('td'), $('td', { class: 'n', text: hm(C.UNITS.reduce((s, u) => s + u.min, 0)) })));
}
function dataTable() {
  const rows = [
    ['Palmer penguins', 'one penguin: species, bill, flipper, body mass', '344 (333 complete)', '1, 2, 5, 7, 8, 10, 11, 16', 'Gorman, Williams & Fraser 2014; palmerpenguins (CC0)'],
    ['California housing', 'one 1990 census block group: location, rooms, income, median house value', '20,640', '2, 12, 13, 15, 16', 'Pace & Barry 1997, StatLib'],
    ['Handwritten digits', 'one 8×8 grey-scale image of a digit', '1,797', '17, 19', 'Alpaydin & Kaynak, UCI (bundled with scikit-learn)'],
    ['Breast-cancer diagnostics', 'one tumour: 30 measurements of cell nuclei, benign or malignant', '569', '2, 5, 9, 16, 17', 'Wolberg, Street & Mangasarian, UCI Wisconsin Diagnostic'],
    ['Diabetes progression', 'one patient: age, sex, BMI, blood pressure, six serum values, progression after a year', '442', '3, 4', 'Efron, Hastie, Johnstone & Tibshirani 2004'],
    ['ESOL solubility', 'one molecule: structure descriptors and measured log solubility', '1,128', '6, 7, 11', 'Delaney 2004, via MoleculeNet'],
    ['Telco churn', 'one telecom customer: contract, services, charges, churned or not', '7,043', '10, 11, 15, 23', 'IBM sample data'],
    ['Bank marketing', 'one phone contact in a term-deposit campaign, subscribed or not', '45,211', '2, 6, 14, 21', 'Moro, Cortez & Rita 2014, UCI'],
    ['Bike sharing', 'one day in Washington DC: weather, calendar, rentals', '731', '4, 12, 18, 19', 'Fanaee-T & Gama 2013, UCI'],
    ['Airline passengers', 'one month 1949–1960: international passengers', '144', '18', 'Box & Jenkins 1976'],
    ['SMS spam', 'one text message, spam or not', '5,574', '8, 20', 'Almeida, Gómez Hidalgo & Yamakami 2011, UCI'],
    ['Rated sentence pairs', 'two English sentences with a similarity rating by people, 0 to 5', '8,628 (1,379 for testing)', '20', 'STS Benchmark: Cer and others 2017'],
    ['Pretrained word vectors', 'one English word as 50 numbers, learned from 6 billion words of text', '6,650 and 14,017 words', '20', 'GloVe: Pennington, Socher & Manning 2014'],
    ['Loan applications (simulated)', 'one loan application: income, debt, credit history, postcode area, group, past decision and repayment', '6,000', '22', 'simulated by data/make_datasets.py of this repository, with a documented bias']];
  const tb = document.getElementById('dataTab');
  const pad = i => i === 3 ? 'padding-left:22px' : null;
  tb.replaceChildren($('tr', null, ...['Dataset', 'One row is', 'Rows', 'Used in units', 'Source'].map((h, i) => $('th', { text: h, class: i === 2 ? 'n' : '', style: pad(i) }))), ...rows.map(r => $('tr', null, ...r.map((c, i) => $('td', { text: c, class: i === 2 ? 'n' : '', style: pad(i) })))));
}

/* hero: eight models on the penguin plane */
const MODELS = [
  ['knn', 'k-NN', '07', 'votes among the 7 nearest birds, so the border follows the data point by point.'],
  ['log', 'Logistic', '05', 'one straight border between each pair of species.'],
  ['nb', 'Naive Bayes', '08', 'one bell-shaped density per species; borders are gentle curves.'],
  ['svm', 'SVM', '09', 'the widest possible margin, bent by an RBF kernel.'],
  ['tree', 'Tree', '10', 'axis-parallel cuts, one feature at a time.'],
  ['rf', 'Forest', '11', 'the average of 100 trees, each grown on a resampled copy of the data.'],
  ['gb', 'Boosting', '12', '60 rounds of small trees, each correcting the errors left by the others.'],
  ['nn', 'Network', '19', 'two hidden layers of 16 units that learn a smooth border.']
];
async function hero() {
  const box = document.getElementById('heroMap'); [...box.querySelectorAll(':scope > :not(.mh)')].forEach(e => e.remove());
  const D = await C.data('penguins'), n = D.y.length, raw = ML.range(n, i => [D.bl[i], D.bd[i]]), tr = ML.range(n).filter(i => !D.test[i]), te = ML.range(n).filter(i => D.test[i]);
  const sc = ML.scaler(ML.pick(raw, tr)), X = sc.all(raw), Xtr = ML.pick(X, tr), ytr = ML.pick(D.y, tr);
  heroState = heroState || { sel: 'knn', fit: {} };
  const fit = {
    knn: () => { const m = ML.knn(Xtr, ytr, 3); return x => m.proba(x, 7); },
    log: () => ML.logreg(Xtr, ytr, 3, 1).proba,
    nb: () => ML.gauss(Xtr, ytr, 3, 'nb').proba,
    svm: () => { const ms = [0, 1, 2].map(k => ML.svm(Xtr, ytr.map(v => v === k ? 1 : -1), { C: 1, gamma: 1 })); return x => ML.softmax(ms.map(m => 2 * m.f(x))); },
    tree: () => ML.tree(Xtr, ytr, { K: 3, depth: 4 }).predict,
    rf: () => { const m = ML.forest(Xtr, ytr, { K: 3, n: 100, maxFeat: 1, seed: 4 }); return x => m.proba(x); },
    gb: () => { const m = ML.gbc(Xtr, ytr, { K: 3, n: 60, lr: 0.1, depth: 2 }); return x => m.proba(x); },
    nn: () => { const net = ML.mlp([2, 16, 16, 3], { seed: 3 }), rnd = ML.rng(9); for (let ep = 0; ep < 220; ep++) { const p = ML.perm(Xtr.length, rnd); for (let i = 0; i < p.length; i += 32) net.step(Xtr, ytr, p.slice(i, i + 32), { lr: 0.01, opt: 'adam' }); } return net.proba; }
  };
  const seg = C.seg(box, { label: '', options: MODELS.map(m => [m[0], m[1]]), value: heroState.sel, on: v => { heroState.sel = v; draw(); } });
  C.legend(box, [...D.names.map((s, k) => ({ c: C.CLS[k], label: s })), { c: '--mute', label: 'training', shape: '' }, { c: '--mute', label: 'held-out test', shape: 'ho' }]);
  const p = C.plot(box, { w: 600, h: 372, x: [31, 61], y: [12.6, 22], xl: 'bill length, mm', yl: 'bill depth, mm', table: false, grid: false, label: 'Decision map of penguin species by bill length and bill depth' }), fld = C.field(p, { res: 5 });
  const tip = i => `<b>${D.names[D.y[i]]}</b> ${D.test[i] ? 'test' : 'training'} bird<br>bill ${D.bl[i]} × ${D.bd[i]} mm`;
  p.dots(D.bl, D.bd, { c: i => C.CLS[D.y[i]], hollow: i => !!D.test[i], r: 3.6, tip });
  const a1 = $('b'), a2 = $('b'), say = $('p'); box.append($('div', { class: 'mr' }, $('div', null, a1, $('span', { text: 'training accuracy' })), $('div', null, a2, $('span', { text: 'test accuracy, 84 birds' })), say));
  function draw() {
    const m = MODELS.find(x => x[0] === heroState.sel), f = heroState.fit[m[0]] || (heroState.fit[m[0]] = fit[m[0]]()), g = x => f(sc.f(x));
    fld.draw((x, y) => g([x, y]));
    const acc = idx => ML.acc(idx.map(i => ML.argmax(f(X[i]))), ML.pick(D.y, idx));
    a1.textContent = C.pct(acc(tr)); a2.textContent = C.pct(acc(te));
    say.innerHTML = `<b>${m[1]}</b> ${m[3]} <a href="#unit-${m[2]}">Unit ${+m[2]}</a>`;
  }
  draw();
}

C.home = () => {
  index();
  if (!built) { built = true; plan(); dataTable(); }
  hero().catch(e => { console.error(e); document.getElementById('heroMap').append($('div', { class: 'err', text: 'The map could not load its data. Reload the page to try again.' })); });
};
C.start();
})();
