// node test/test_ml.js  — compares site/ml.js against scikit-learn reference values (test/ref.json)
require('../site/ml.js');
const ML = globalThis.ML, R = require('./ref.json');
let fails = 0;
const ok = (name, cond, info = '') => { if (!cond) fails++; console.log((cond ? 'PASS ' : 'FAIL ') + name + (info ? '  ' + info : '')); };
const maxdiff = (a, b) => Math.max(...a.flat(9).map((v, i) => Math.abs(v - b.flat(9)[i])));

// linear models
{ const { X, y, ridge, lasso } = R.diab;
  ok('ridge', maxdiff(ML.ridge(X, y, 0.5).w, ridge) < 1e-4, maxdiff(ML.ridge(X, y, 0.5).w, ridge).toExponential(2));
  ok('lasso', maxdiff(ML.lasso(X, y, 0.5, null, 20000).w, lasso) < 1e-3, maxdiff(ML.lasso(X, y, 0.5, null, 20000).w, lasso).toExponential(2)); }
const B = R.bc, P = R.peng, Xtr = ML.pick(P.X, P.tr), ytr = ML.pick(P.y, P.tr), Xte = ML.pick(P.X, P.te), yte = ML.pick(P.y, P.te);
{ const m = ML.logreg(B.X, B.y, 2, 1); const w = m.W[1].map((v, j) => v - m.W[0][j]), b = m.b[1] - m.b[0];
  ok('logreg binary', maxdiff([...w, b], [...B.lr_w, B.lr_b]) < 1e-3, [...w, b].map(v => v.toFixed(4)) + ' vs ' + [...B.lr_w, B.lr_b].map(v => v.toFixed(4)));
  const mm = ML.logreg(Xtr, ytr, 3, 1); ok('logreg softmax', maxdiff(Xte.slice(0, 20).map(mm.proba), P.lr_proba) < 2e-3, maxdiff(Xte.slice(0, 20).map(mm.proba), P.lr_proba).toExponential(2)); }
// kNN
{ const kn = ML.knn(Xtr, ytr, 3), sc = (k, w, p) => ML.acc(Xte.map(x => ML.argmax(kn.proba(x, k, w, p))), yte);
  ok('knn k=5', Math.abs(sc(5) - P.knn5) < 1e-9, sc(5) + ' vs ' + P.knn5);
  ok('knn k=15 distance', Math.abs(sc(15, 'distance') - P.knn15d) < 1e-9, sc(15, 'distance') + ' vs ' + P.knn15d);
  ok('knn k=9 manhattan', Math.abs(sc(9, 'uniform', 1) - P.knn9m) < 0.013, sc(9, 'uniform', 1) + ' vs ' + P.knn9m); }
// trees
{ const t = ML.tree(Xtr, ytr, { K: 3, depth: 3 }), pred = P.X.map(x => ML.argmax(t.predict(x))), agree = ML.acc(pred, P.tree3_pred);
  ok('tree depth 3', agree > 0.985 && t.nLeaves === P.tree3_leaves, 'agreement ' + agree.toFixed(4) + ' leaves ' + t.nLeaves + ' vs ' + P.tree3_leaves);
  const e = ML.tree(Xtr, ytr, { K: 3, minLeaf: 3, crit: 'entropy' }), ag = ML.acc(P.X.map(x => ML.argmax(e.predict(x))), P.treeE_pred);
  ok('tree entropy minLeaf 3', ag > 0.97, 'agreement ' + ag.toFixed(4) + ' leaves ' + e.nLeaves + ' vs ' + P.treeE_leaves); }
{ const f = ML.forest(Xtr, ytr, { K: 3, n: 200, maxFeat: 1, seed: 3 }), a = ML.acc(Xte.map(x => ML.argmax(f.proba(x))), yte), oob = f.oobCurve();
  ok('forest', Math.abs(a - P.rf_acc) < 0.04 && Math.abs(oob[199] - P.rf_oob) < 0.04, `acc ${a.toFixed(3)} vs ${P.rf_acc.toFixed(3)}, oob ${oob[199].toFixed(3)} vs ${P.rf_oob.toFixed(3)}`); }
{ const g = ML.gbc(Xtr, ytr, { K: 3, n: 40, lr: 0.1, depth: 2 }), d = maxdiff(Xte.slice(0, 20).map(x => g.proba(x)), P.gbc_proba);
  ok('gb classifier', d < 0.02, 'max proba diff ' + d.toExponential(2) + ' acc ' + ML.acc(Xte.map(x => ML.argmax(g.proba(x))), yte).toFixed(3) + ' vs ' + P.gbc_acc.toFixed(3)); }
{ const K = R.bike, g = ML.gbr(K.x.map(v => [v]), K.y, { n: 50, lr: 0.1, depth: 2 });
  const d = maxdiff(K.grid.map(v => g.predict([v])), K.gbr), d10 = maxdiff(K.grid.map(v => g.predict([v], 10)), K.gbr10);
  ok('gb regressor', d < 1e-6 * 5000 && d10 < 1e-6 * 5000, `max diff ${d.toExponential(2)} (50 trees), ${d10.toExponential(2)} (10 trees)`); }
// Gaussian classifiers
for (const k of ['nb', 'lda', 'qda']) { const m = ML.gauss(Xtr, ytr, 3, k), d = maxdiff(Xte.slice(0, 20).map(m.proba), P[k]); ok('gauss ' + k, d < 2e-3, d.toExponential(2)); }
// SVM
{ const y = B.y.map(v => v ? 1 : -1);
  const s = ML.svm(B.X, y, { C: 1, kernel: 'rbf', gamma: 0.5, tol: 1e-4 }), d = maxdiff(B.X.slice(0, 40).map(s.f), B.svm_rbf);
  ok('svm rbf', d < 2e-2 && Math.abs(s.sv.length - B.svm_rbf_nsv) <= 2, `decision diff ${d.toExponential(2)}, SVs ${s.sv.length} vs ${B.svm_rbf_nsv}, iters ${s.iters}`);
  const l = ML.svm(B.X, y, { C: 1, kernel: 'linear', tol: 1e-4 }), dl = maxdiff(B.X.slice(0, 40).map(l.f), B.svm_lin);
  ok('svm linear', dl < 2e-2 && Math.abs(l.sv.length - B.svm_lin_nsv) <= 2, `decision diff ${dl.toExponential(2)}, SVs ${l.sv.length} vs ${B.svm_lin_nsv}, iters ${l.iters}`); }
// clustering
{ let best = Infinity; for (let s = 1; s <= 20; s++) best = Math.min(best, ML.kmeans(P.X, 3, s).inertia);
  ok('kmeans inertia', Math.abs(best - P.km_inertia) < 1e-6 * P.km_inertia + 1e-6, best.toFixed(4) + ' vs ' + P.km_inertia.toFixed(4));
  ok('silhouette', Math.abs(ML.silhouette(P.X, P.km_lab).mean - P.sil) < 1e-6, ML.silhouette(P.X, P.km_lab).mean.toFixed(6));
  ok('ari', Math.abs(ML.ari(P.y, P.km_lab) - P.ari) < 1e-9, ML.ari(P.y, P.km_lab).toFixed(6));
  const db = ML.dbscan(P.X, 0.3, 6), core = db.core.map((c, i) => c ? i : -1).filter(i => i >= 0);
  ok('dbscan', core.length === P.db_core.length && db.k === new Set(P.db_lab.filter(l => l >= 0)).size && ML.ari(ML.pick(db.lab, core), ML.pick(P.db_lab, core)) === 1 && db.lab.filter(l => l < 0).length === P.db_lab.filter(l => l < 0).length, `clusters ${db.k}, core ${core.length}, noise ${db.lab.filter(l => l < 0).length} vs ${P.db_lab.filter(l => l < 0).length}`); }
// DBSCAN on the sphere against scikit-learn (metric='haversine') on the 3,000-district map sample of unit 16
{ const M = require('../site/data/u16.json').map; let bad = [], ms = 0; for (const r of M.ref) { const t0 = Date.now(), d = ML.dbscanGeo(M.lat, M.lon, r.eps, r.min); ms = Math.max(ms, Date.now() - t0); const noise = d.lab.filter(l => l < 0).length, sizes = Array(d.k).fill(0); d.lab.forEach(l => { if (l >= 0) sizes[l]++; });
    if (d.k !== r.clusters || noise !== r.noise || Math.abs(Math.max(...sizes) - r.largest) > 8) bad.push(`${r.eps}/${r.min}: ${d.k} vs ${r.clusters} clusters, noise ${noise} vs ${r.noise}, largest ${Math.max(...sizes)} vs ${r.largest}`); }
  ok('dbscanGeo vs sklearn haversine', bad.length === 0, bad.length ? bad.join('; ') : `${M.ref.length} settings identical, slowest ${ms} ms`); }
// ranking metrics
{ const c = ML.curves(B.scores, B.y); ok('roc auc / ap', Math.abs(c.auc - B.auc) < 1e-9 && Math.abs(c.ap - B.ap) < 1e-9, c.auc.toFixed(6) + ' ' + c.ap.toFixed(6)); }
// MLP gradient check (numeric vs analytic through one SGD step with lr=1 on a single sample)
{ const mk = () => ML.mlp([2, 5, 4, 3], { seed: 7, act: 'tanh' }), X = [[0.3, -1.2], [1.1, 0.4]], y = [2, 0];
  const lossOf = net => net.eval(X, y).loss * X.length; const a = mk(), b = mk(); a.step(X, y, [0, 1], { lr: 1, opt: 'sgd' });
  let worst = 0; for (let l = 0; l < 3; l++) for (let i = 0; i < b.W[l].length; i += 3) { const g = (b.W[l][i] - a.W[l][i]) * 2; const c = mk(), e = 1e-6; c.W[l][i] += e; const lp = lossOf(c); c.W[l][i] -= 2 * e; const lm = lossOf(c); worst = Math.max(worst, Math.abs(g - (lp - lm) / (2 * e))); }
  ok('mlp backprop', worst < 1e-6, 'max grad error ' + worst.toExponential(2)); }
{ const net = ML.mlp([2, 16, 3], { seed: 2 }), rnd = ML.rng(5); for (let ep = 0; ep < 150; ep++) { const p = ML.perm(Xtr.length, rnd); for (let i = 0; i < p.length; i += 32) net.step(Xtr, ytr, p.slice(i, i + 32), { lr: 0.01, opt: 'adam' }); }
  const e = net.eval(Xte, yte); ok('mlp trains', e.acc > 0.9, 'test acc ' + e.acc.toFixed(3) + ' loss ' + e.loss.toFixed(3)); }
// polynomial ridge by QR against sklearn's PolynomialFeatures + StandardScaler + LinearRegression/Ridge
{ const Q = require('./ref_poly.json'); for (const key of Object.keys(Q.ref)) { const [d, a] = key.split('|').map(Number), m = ML.polyRidge(Q.t, Q.y, d, a), diff = maxdiff(Q.grid.map(m.predict), Q.ref[key]); ok(`polyRidge degree ${d} alpha ${a}`, diff < (d >= 12 && a === 0 ? 400 : 5), 'max diff ' + diff.toFixed(3) + ' rentals'); } }
// text metrics
{ const b = ML.bleu('the cat sat on the mat', 'the cat sat on the mat'); ok('bleu identical', Math.abs(b.score - 1) < 1e-12);
  const b2 = ML.bleu('the cat the cat on the mat', 'the cat is on the mat'); ok('bleu clipped precision', Math.abs(b2.p[0] - 5 / 7) < 1e-12 && Math.abs(b2.p[1] - 3 / 6) < 1e-12, b2.p.map(v => v.toFixed(3)).join(' '));
  const r = ML.rougeL('police killed the gunman', 'police kill the gunman'); ok('rouge-L', r.lcs === 3 && Math.abs(r.f - 0.75) < 1e-12, 'lcs ' + r.lcs + ' f ' + r.f); }
{ const S = require('../site/data/u20.json').sts; let T = null; try { T = require('../site/data/u20_sts.json'); } catch (e) { console.log('skip  text metrics vs the Python cell: the sentence texts are not installed (python tools/fetch_sts.py)'); }
  if (T) { let worst = 0; for (let i = 0; i < S.human.length; i++) worst = Math.max(worst, Math.abs(ML.tokenF1(T.s2[i], T.s1[i]).f - S.f1[i]), Math.abs(ML.rougeL(T.s2[i], T.s1[i]).f - S.rl[i]), Math.abs(ML.bleu(T.s2[i], T.s1[i]).score - S.bleu[i]));
    ok('text metrics vs the Python cell on ' + S.human.length + ' sentence pairs', worst < 6e-4, 'max diff ' + worst.toExponential(2)); } }
console.log(fails ? `\n${fails} FAILED` : '\nall passed'); process.exit(fails ? 1 : 0);
