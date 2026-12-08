/* Small, dependency-free implementations of the models the labs run live.
   Written for clarity on a few hundred points; each is checked against scikit-learn (see test/). */
(function () {
'use strict';
const ML = {};

/* ---------- utilities ---------- */
ML.rng = function (seed) { let a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
ML.randn = rnd => { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); };
ML.perm = (n, rnd) => { const p = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); const t = p[i]; p[i] = p[j]; p[j] = t; } return p; };
ML.range = (n, f) => Array.from({ length: n }, (_, i) => f ? f(i) : i);
ML.lin = (a, b, n) => ML.range(n, i => a + (b - a) * i / (n - 1));
ML.sum = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
ML.mean = a => ML.sum(a) / a.length;
ML.sd = a => { const m = ML.mean(a); let s = 0; for (const v of a) s += (v - m) * (v - m); return Math.sqrt(s / a.length); };
ML.quantile = (a, q) => { const s = [...a].sort((x, y) => x - y), p = (s.length - 1) * q, lo = Math.floor(p); return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (p - lo); };
ML.argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
ML.pick = (a, idx) => idx.map(i => a[i]);
ML.scaler = X => { const d = X[0].length, mu = [], sd = []; for (let j = 0; j < d; j++) { const c = X.map(r => r[j]); mu.push(ML.mean(c)); sd.push(ML.sd(c) || 1); } return { mu, sd, f: x => x.map((v, j) => (v - mu[j]) / sd[j]), all: Xs => Xs.map(x => x.map((v, j) => (v - mu[j]) / sd[j])) }; };
ML.acc = (pred, y) => { let c = 0; for (let i = 0; i < y.length; i++) if (pred[i] === y[i]) c++; return c / y.length; };
ML.softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = ML.sum(e); return e.map(v => v / s); };

/* ---------- linear algebra (small systems) ---------- */
ML.solve = (A, b) => {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) {
    let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
    const t = M[i]; M[i] = M[p]; M[p] = t;
    const d = M[i][i] || 1e-12;
    for (let r = i + 1; r < n; r++) { const f = M[r][i] / d; if (f) for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c]; }
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = M[i][n]; for (let c = i + 1; c < n; c++) s -= M[i][c] * x[c]; x[i] = s / (M[i][i] || 1e-12); }
  return x;
};
ML.inv = A => { const n = A.length; const cols = ML.range(n, j => ML.solve(A, ML.range(n, i => i === j ? 1 : 0))); return ML.range(n, i => ML.range(n, j => cols[j][i])); };
ML.det = A => { const n = A.length, M = A.map(r => [...r]); let d = 1; for (let i = 0; i < n; i++) { let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r; if (p !== i) { const t = M[i]; M[i] = M[p]; M[p] = t; d = -d; } d *= M[i][i]; if (!M[i][i]) return 0; for (let r = i + 1; r < n; r++) { const f = M[r][i] / M[i][i]; for (let c = i; c < n; c++) M[r][c] -= f * M[i][c]; } } return d; };

/* ---------- linear models ---------- */
// Ridge: min ||y - Xw - b||^2 + lam ||w||^2   (same objective as sklearn Ridge(alpha=lam))
ML.ridge = (X, y, lam = 0) => {
  const n = X.length, d = X[0].length, mu = ML.range(d, j => ML.mean(X.map(r => r[j]))), my = ML.mean(y);
  const A = ML.range(d, () => Array(d).fill(0)), b = Array(d).fill(0);
  for (let i = 0; i < n; i++) { const r = X[i], yi = y[i] - my; for (let j = 0; j < d; j++) { const xj = r[j] - mu[j]; b[j] += xj * yi; for (let k = j; k < d; k++) A[j][k] += xj * (r[k] - mu[k]); } }
  for (let j = 0; j < d; j++) { A[j][j] += lam; for (let k = 0; k < j; k++) A[j][k] = A[k][j]; }
  const w = ML.solve(A, b), b0 = my - ML.sum(w.map((v, j) => v * mu[j]));
  return { w, b: b0, predict: x => b0 + ML.sum(w.map((v, j) => v * x[j])) };
};
// Lasso by coordinate descent: min (1/2n)||y - Xw - b||^2 + alpha ||w||_1   (sklearn Lasso objective)
ML.lasso = (X, y, alpha, w0, iters = 400) => {
  const n = X.length, d = X[0].length, mu = ML.range(d, j => ML.mean(X.map(r => r[j]))), my = ML.mean(y);
  const Xc = X.map(r => r.map((v, j) => v - mu[j])), w = w0 ? [...w0] : Array(d).fill(0), r = y.map((v, i) => v - my - ML.sum(Xc[i].map((x, j) => x * w[j])));
  const ss = ML.range(d, j => ML.sum(Xc.map(x => x[j] * x[j])) / n);
  for (let it = 0; it < iters; it++) {
    let dmax = 0;
    for (let j = 0; j < d; j++) {
      let rho = 0; for (let i = 0; i < n; i++) rho += Xc[i][j] * (r[i] + w[j] * Xc[i][j]); rho /= n;
      const nw = Math.sign(rho) * Math.max(Math.abs(rho) - alpha, 0) / ss[j], dw = nw - w[j];
      if (dw) { for (let i = 0; i < n; i++) r[i] -= dw * Xc[i][j]; w[j] = nw; dmax = Math.max(dmax, Math.abs(dw)); }
    }
    if (dmax < 1e-9) break;
  }
  const b0 = my - ML.sum(w.map((v, j) => v * mu[j]));
  return { w, b: b0, predict: x => b0 + ML.sum(w.map((v, j) => v * x[j])) };
};
ML.poly = (x, deg) => ML.range(deg, k => Math.pow(x, k + 1));
// Least squares min ||A x - b|| by Householder QR (stable where the normal equations are not)
ML.lstsq = (A, b) => {
  const m = A.length, n = A[0].length, R = A.map(r => Float64Array.from(r)), y = Float64Array.from(b);
  for (let k = 0; k < n; k++) {
    let norm = 0; for (let i = k; i < m; i++) norm += R[i][k] * R[i][k]; norm = Math.sqrt(norm); if (!norm) continue;
    const al = R[k][k] > 0 ? -norm : norm, v = new Float64Array(m - k); v[0] = R[k][k] - al; for (let i = k + 1; i < m; i++) v[i - k] = R[i][k];
    let vv = 0; for (let i = 0; i < v.length; i++) vv += v[i] * v[i]; if (!vv) continue;
    for (let j = k; j < n; j++) { let s = 0; for (let i = k; i < m; i++) s += v[i - k] * R[i][j]; s = 2 * s / vv; for (let i = k; i < m; i++) R[i][j] -= s * v[i - k]; }
    let s = 0; for (let i = k; i < m; i++) s += v[i - k] * y[i]; s = 2 * s / vv; for (let i = k; i < m; i++) y[i] -= s * v[i - k];
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let j = i + 1; j < n; j++) s -= R[i][j] * x[j]; x[i] = Math.abs(R[i][i]) > 1e-13 ? s / R[i][i] : 0; }
  return x;
};
// Polynomial ridge as in unit 4's code: powers of t, standardised columns, penalty lam on the standardised coefficients
ML.polyRidge = (t, y, deg, lam = 0) => {
  const P = t.map(v => ML.poly(v, deg)), mu = ML.range(deg, j => ML.mean(P.map(r => r[j]))), sd = ML.range(deg, j => ML.sd(P.map(r => r[j])) || 1), my = ML.mean(y);
  const A = P.map(r => r.map((v, j) => (v - mu[j]) / sd[j])), b = y.map(v => v - my);
  if (lam > 0) { const s = Math.sqrt(lam); for (let j = 0; j < deg; j++) { A.push(ML.range(deg, k => k === j ? s : 0)); b.push(0); } }
  const w = ML.lstsq(A, b);
  return { w, predict: v => { let s = my, pw = 1; for (let j = 0; j < deg; j++) { pw *= v; s += w[j] * (pw - mu[j]) / sd[j]; } return s; } };
};
// Softmax (multinomial) logistic regression with L2, Newton's method. Matches sklearn LogisticRegression(C=C).
ML.logreg = (X, y, K, C = 1) => {
  const n = X.length, d = X[0].length, D = d + 1, P = K * D, lam = (K === 2 ? 2 : 1) / C;
  let th = Array(P).fill(0);
  const probs = t => X.map(x => { const z = ML.range(K, k => { let s = t[k * D + d]; for (let j = 0; j < d; j++) s += t[k * D + j] * x[j]; return s; }); return ML.softmax(z); });
  const loss = (t, p) => { let L = 0; for (let i = 0; i < n; i++) L -= Math.log(Math.max(p[i][y[i]], 1e-300)); for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) L += 0.5 * lam * t[k * D + j] ** 2; return L; };
  let p = probs(th), L = loss(th, p);
  for (let it = 0; it < 60; it++) {
    const g = Array(P).fill(0), H = ML.range(P, () => Array(P).fill(0));
    for (let i = 0; i < n; i++) {
      const xt = [...X[i], 1];
      for (let k = 0; k < K; k++) {
        const e = p[i][k] - (y[i] === k ? 1 : 0);
        for (let a = 0; a < D; a++) g[k * D + a] += e * xt[a];
        for (let l = k; l < K; l++) { const h = p[i][k] * ((k === l ? 1 : 0) - p[i][l]); if (!h) continue; for (let a = 0; a < D; a++) { const ha = h * xt[a]; for (let b = 0; b < D; b++) H[k * D + a][l * D + b] += ha * xt[b]; } }
      }
    }
    for (let k = 0; k < K; k++) for (let l = 0; l < k; l++) for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) H[k * D + a][l * D + b] = H[l * D + b][k * D + a];
    for (let k = 0; k < K; k++) { for (let j = 0; j < d; j++) { g[k * D + j] += lam * th[k * D + j]; H[k * D + j][k * D + j] += lam; } H[k * D + d][k * D + d] += 1e-8; }
    const step = ML.solve(H, g); let s = 1, nt, np, nL;
    for (let h = 0; h < 30; h++) { nt = th.map((v, i) => v - s * step[i]); np = probs(nt); nL = loss(nt, np); if (nL <= L + 1e-12) break; s /= 2; }
    const done = Math.abs(L - nL) < 1e-10; th = nt; p = np; L = nL; if (done) break;
  }
  const W = ML.range(K, k => th.slice(k * D, k * D + d)), b = ML.range(K, k => th[k * D + d]);
  const proba = x => ML.softmax(ML.range(K, k => { let s = b[k]; for (let j = 0; j < d; j++) s += W[k][j] * x[j]; return s; }));
  return { W, b, proba, loss: L };
};

/* ---------- k-nearest neighbours ---------- */
ML.knn = (X, y, K) => {
  const n = X.length, d = X[0].length, dist = new Float64Array(n), idx = new Int32Array(n);
  return {
    // p: 1 = Manhattan, 2 = Euclidean; weights: 'uniform' | 'distance'
    neighbours(x, k, p = 2) {
      for (let i = 0; i < n; i++) { let s = 0; const r = X[i]; if (p === 1) for (let j = 0; j < d; j++) s += Math.abs(r[j] - x[j]); else for (let j = 0; j < d; j++) { const t = r[j] - x[j]; s += t * t; } dist[i] = s; idx[i] = i; }
      const out = [];
      for (let m = 0; m < Math.min(k, n); m++) { let b = m; for (let i = m + 1; i < n; i++) if (dist[idx[i]] < dist[idx[b]]) b = i; const t = idx[m]; idx[m] = idx[b]; idx[b] = t; out.push([idx[m], p === 1 ? dist[idx[m]] : Math.sqrt(dist[idx[m]])]); }
      return out;
    },
    proba(x, k, weights = 'uniform', p = 2) {
      const nb = this.neighbours(x, k, p), v = Array(K).fill(0);
      if (weights === 'distance') { const z = nb.filter(e => e[1] === 0); if (z.length) { for (const e of z) v[y[e[0]]] += 1; } else for (const e of nb) v[y[e[0]]] += 1 / e[1]; }
      else for (const e of nb) v[y[e[0]]] += 1;
      const s = ML.sum(v); return v.map(a => a / s);
    }
  };
};

/* ---------- decision trees (CART, exact splits) ---------- */
// opts: K (classes) or reg:true; depth, minLeaf, minSplit, maxFeat, rnd, crit ('gini'|'entropy'), leaf(idx) for custom leaf values
ML.tree = (X, y, opts = {}) => {
  const { K, reg = false, depth = 99, minLeaf = 1, minSplit = 2, maxFeat, rnd, crit = 'gini', leaf } = opts;
  const d = X[0].length, idx0 = opts.idx || ML.range(X.length);
  const imp = (cnt, n) => { let s = 0; if (crit === 'entropy') { for (const c of cnt) if (c) s -= c / n * Math.log2(c / n); return s; } for (const c of cnt) s += (c / n) * (c / n); return 1 - s; };
  let nNodes = 0, nLeaves = 0;
  const build = (idx, dep) => {
    const n = idx.length, node = { n, id: nNodes++ };
    let cnt, sum = 0, sq = 0;
    if (reg) { for (const i of idx) { sum += y[i]; sq += y[i] * y[i]; } node.value = sum / n; node.imp = sq / n - node.value * node.value; }
    else { cnt = Array(K).fill(0); for (const i of idx) cnt[y[i]]++; node.cnt = cnt; node.value = cnt.map(c => c / n); node.imp = imp(cnt, n); }
    if (leaf) node.out = leaf(idx);
    if (dep >= depth || n < minSplit || n < 2 * minLeaf || node.imp < 1e-12) { nLeaves++; return node; }
    let feats = ML.range(d); if (maxFeat && maxFeat < d) feats = ML.perm(d, rnd).slice(0, maxFeat);
    let best = null;
    for (const f of feats) {
      const s = [...idx].sort((a, b) => X[a][f] - X[b][f]);
      if (reg) {
        let ls = 0, lq = 0;
        for (let m = 0; m < n - 1; m++) {
          const v = y[s[m]]; ls += v; lq += v * v;
          if (X[s[m]][f] === X[s[m + 1]][f] || m + 1 < minLeaf || n - m - 1 < minLeaf) continue;
          const nl = m + 1, nr = n - nl, rs = sum - ls, rq = sq - lq;
          const w = (lq - ls * ls / nl) + (rq - rs * rs / nr);
          if (!best || w < best.w - 1e-12) best = { w, f, thr: (X[s[m]][f] + X[s[m + 1]][f]) / 2, m, s };
        }
      } else {
        const lc = Array(K).fill(0), rc = [...cnt];
        for (let m = 0; m < n - 1; m++) {
          const c = y[s[m]]; lc[c]++; rc[c]--;
          if (X[s[m]][f] === X[s[m + 1]][f] || m + 1 < minLeaf || n - m - 1 < minLeaf) continue;
          const nl = m + 1, nr = n - nl, w = (nl * imp(lc, nl) + nr * imp(rc, nr)) / n;
          if (!best || w < best.w - 1e-12) best = { w, f, thr: (X[s[m]][f] + X[s[m + 1]][f]) / 2, m, s };
        }
      }
    }
    if (!best) { nLeaves++; return node; }
    node.f = best.f; node.thr = best.thr; node.gain = reg ? node.imp - best.w / n : node.imp - best.w;
    node.L = build(best.s.slice(0, best.m + 1), dep + 1); node.R = build(best.s.slice(best.m + 1), dep + 1);
    return node;
  };
  const root = build(idx0, 0);
  const leafOf = x => { let t = root; while (t.L) t = x[t.f] <= t.thr ? t.L : t.R; return t; };
  return { root, nNodes, nLeaves, leafOf, predict: x => { const t = leafOf(x); return t.out !== undefined ? t.out : t.value; } };
};
ML.treeDepth = t => t.L ? 1 + Math.max(ML.treeDepth(t.L), ML.treeDepth(t.R)) : 0;

/* ---------- bagging / random forest ---------- */
ML.forest = (X, y, { K, n = 100, depth = 99, minLeaf = 1, maxFeat, bootstrap = true, seed = 1 } = {}) => {
  const rnd = ML.rng(seed), N = X.length, trees = [], inbag = [];
  for (let t = 0; t < n; t++) {
    let idx, bag = null;
    if (bootstrap) { idx = ML.range(N, () => Math.floor(rnd() * N)); bag = new Uint8Array(N); for (const i of idx) bag[i] = 1; } else idx = ML.range(N);
    trees.push(ML.tree(X, y, { K, depth, minLeaf, maxFeat, rnd, idx })); inbag.push(bag);
  }
  return {
    trees,
    proba(x, m = n) { const v = Array(K).fill(0); for (let t = 0; t < m; t++) { const p = trees[t].predict(x); for (let k = 0; k < K; k++) v[k] += p[k]; } return v.map(a => a / m); },
    // out-of-bag error after each number of trees
    oobCurve() { if (!bootstrap) return null; const votes = ML.range(N, () => Array(K).fill(0)), out = []; for (let t = 0; t < n; t++) { for (let i = 0; i < N; i++) if (!inbag[t][i]) { const p = trees[t].predict(X[i]); for (let k = 0; k < K; k++) votes[i][k] += p[k]; } let err = 0, cnt = 0; for (let i = 0; i < N; i++) { if (ML.sum(votes[i]) > 0) { cnt++; if (ML.argmax(votes[i]) !== y[i]) err++; } } out.push(cnt ? err / cnt : NaN); } return out; }
  };
};

/* ---------- gradient boosting ---------- */
// Regression with squared loss: each tree fits the current residuals.
ML.gbr = (X, y, { n = 100, lr = 0.1, depth = 2, minLeaf = 1 } = {}) => {
  const f0 = ML.mean(y), F = y.map(() => f0), trees = [];
  for (let m = 0; m < n; m++) { const r = y.map((v, i) => v - F[i]), t = ML.tree(X, r, { reg: true, depth, minLeaf }); trees.push(t); for (let i = 0; i < y.length; i++) F[i] += lr * t.predict(X[i]); }
  return { f0, trees, lr, predict(x, m = n) { let s = f0; for (let t = 0; t < m; t++) s += lr * trees[t].predict(x); return s; } };
};
// Multi-class classification with the multinomial deviance (Friedman's leaf update).
ML.gbc = (X, y, { K, n = 60, lr = 0.1, depth = 2, minLeaf = 1 } = {}) => {
  const N = X.length, pri = ML.range(K, k => Math.log(Math.max(y.filter(v => v === k).length / N, 1e-9))), F = ML.range(N, () => [...pri]), rounds = [];
  for (let m = 0; m < n; m++) {
    const P = F.map(ML.softmax), ts = [];
    for (let k = 0; k < K; k++) {
      const r = y.map((v, i) => (v === k ? 1 : 0) - P[i][k]);
      const t = ML.tree(X, r, { reg: true, depth, minLeaf, leaf: idx => { let a = 0, b = 0; for (const i of idx) { a += r[i]; b += Math.abs(r[i]) * (1 - Math.abs(r[i])); } return b < 1e-12 ? 0 : (K - 1) / K * a / b; } });
      ts.push(t);
    }
    for (let i = 0; i < N; i++) for (let k = 0; k < K; k++) F[i][k] += lr * ts[k].predict(X[i]);
    rounds.push(ts);
  }
  return { rounds, proba(x, m = n) { const f = [...pri]; for (let t = 0; t < m; t++) for (let k = 0; k < K; k++) f[k] += lr * rounds[t][k].predict(x); return ML.softmax(f); } };
};

/* ---------- Gaussian generative classifiers ---------- */
// kind: 'nb' (diagonal covariance per class), 'lda' (one shared covariance), 'qda' (full covariance per class).
// Maximum-likelihood covariances (divide by n), which is what scikit-learn 1.9 uses.
ML.gauss = (X, y, K, kind = 'qda', priors) => {
  const n = X.length, d = X[0].length, cls = ML.range(K, k => X.filter((_, i) => y[i] === k));
  const pri = priors || cls.map(c => c.length / n), mu = cls.map(c => ML.range(d, j => ML.mean(c.map(r => r[j]))));
  const scat = (c, m) => { const S = ML.range(d, () => Array(d).fill(0)); for (const r of c) for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) S[a][b] += (r[a] - m[a]) * (r[b] - m[b]); return S; };
  let cov;
  if (kind === 'lda') { const S = ML.range(d, () => Array(d).fill(0)); cls.forEach((c, k) => { const s = scat(c, mu[k]); for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) S[a][b] += s[a][b] / n; }); cov = cls.map(() => S); }
  else cov = cls.map((c, k) => { const s = scat(c, mu[k]), den = c.length; return s.map((r, a) => r.map((v, b) => kind === 'nb' && a !== b ? 0 : v / den)); });
  const inv = cov.map(ML.inv), ld = cov.map(c => Math.log(ML.det(c)));
  const proba = x => ML.softmax(ML.range(K, k => { let q = 0; for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) q += (x[a] - mu[k][a]) * inv[k][a][b] * (x[b] - mu[k][b]); return Math.log(pri[k]) - 0.5 * ld[k] - 0.5 * q; }));
  return { mu, cov, pri, proba };
};

/* ---------- support vector machine (binary, SMO with maximal-violating-pair selection) ---------- */
ML.kern = (kernel, gamma) => kernel === 'linear' ? (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; } : (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) { const t = a[j] - b[j]; s += t * t; } return Math.exp(-gamma * s); };
ML.svm = (X, y, { C = 1, kernel = 'rbf', gamma = 1, tol = 1e-3, maxIter = 100000 } = {}) => {
  const n = X.length, kf = ML.kern(kernel, gamma), Kmat = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) Kmat[i * n + j] = Kmat[j * n + i] = kf(X[i], X[j]);
  const a = new Float64Array(n), G = new Float64Array(n).fill(-1);
  let it = 0, m = 0, M = 0;
  for (; it < maxIter; it++) {
    let i = -1, j = -1; m = -Infinity; M = Infinity;
    for (let t = 0; t < n; t++) {
      const v = -y[t] * G[t];
      if ((y[t] > 0 ? a[t] < C : a[t] > 0) && v > m) { m = v; i = t; }
      if ((y[t] > 0 ? a[t] > 0 : a[t] < C) && v < M) { M = v; j = t; }
    }
    if (m - M < tol || i < 0 || j < 0) break;
    const q = Math.max(Kmat[i * n + i] + Kmat[j * n + j] - 2 * Kmat[i * n + j], 1e-12);
    let t = (m - M) / q;
    t = Math.min(t, y[i] > 0 ? C - a[i] : a[i], y[j] > 0 ? a[j] : C - a[j]);
    a[i] += y[i] * t; a[j] -= y[j] * t;
    for (let k = 0; k < n; k++) G[k] += y[k] * t * (Kmat[k * n + i] - Kmat[k * n + j]);
  }
  const b = (m + M) / 2, sv = []; for (let i = 0; i < n; i++) if (a[i] > 1e-8) sv.push(i);
  const coef = sv.map(i => a[i] * y[i]), Xs = sv.map(i => X[i]);
  const f = x => { let s = b; for (let i = 0; i < Xs.length; i++) s += coef[i] * kf(Xs[i], x); return s; };
  let w = null; if (kernel === 'linear') { w = Array(X[0].length).fill(0); Xs.forEach((x, i) => x.forEach((v, j) => w[j] += coef[i] * v)); }
  return { alpha: a, b, sv, f, w, iters: it };
};

/* ---------- clustering ---------- */
ML.d2 = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) { const t = a[j] - b[j]; s += t * t; } return s; };
ML.kmeansInit = (X, k, rnd) => { const c = [X[Math.floor(rnd() * X.length)]]; while (c.length < k) { const d = X.map(x => Math.min(...c.map(m => ML.d2(x, m)))), tot = ML.sum(d); let r = rnd() * tot, i = 0; while (i < X.length - 1 && (r -= d[i]) > 0) i++; c.push(X[i]); } return c.map(v => [...v]); };
ML.kmeansAssign = (X, cen) => X.map(x => { let b = 0, bd = Infinity; cen.forEach((c, k) => { const d = ML.d2(x, c); if (d < bd) { bd = d; b = k; } }); return b; });
ML.kmeansUpdate = (X, lab, cen) => cen.map((c, k) => { const m = X.filter((_, i) => lab[i] === k); return m.length ? ML.range(c.length, j => ML.mean(m.map(r => r[j]))) : c; });
ML.inertia = (X, lab, cen) => ML.sum(X.map((x, i) => ML.d2(x, cen[lab[i]])));
ML.kmeans = (X, k, seed = 1, maxIter = 100) => { let cen = ML.kmeansInit(X, k, ML.rng(seed)), lab = ML.kmeansAssign(X, cen), it = 0; for (; it < maxIter; it++) { cen = ML.kmeansUpdate(X, lab, cen); const nl = ML.kmeansAssign(X, cen); if (nl.every((v, i) => v === lab[i])) break; lab = nl; } return { cen, lab, inertia: ML.inertia(X, lab, cen), iters: it }; };
ML.silhouette = (X, lab) => {
  const n = X.length, ks = [...new Set(lab.filter(l => l >= 0))]; if (ks.length < 2) return { mean: NaN, s: [] };
  const s = Array(n).fill(0); let tot = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    if (lab[i] < 0) continue;
    const sum = {}, num = {}; for (const k of ks) { sum[k] = 0; num[k] = 0; }
    for (let j = 0; j < n; j++) if (j !== i && lab[j] >= 0) { sum[lab[j]] += Math.sqrt(ML.d2(X[i], X[j])); num[lab[j]]++; }
    if (!num[lab[i]]) { s[i] = 0; cnt++; continue; }
    const a = sum[lab[i]] / num[lab[i]]; let b = Infinity; for (const k of ks) if (k !== lab[i] && num[k]) b = Math.min(b, sum[k] / num[k]);
    s[i] = (b - a) / Math.max(a, b); tot += s[i]; cnt++;
  }
  return { mean: tot / cnt, s };
};
ML.dbscan = (X, eps, minPts) => {
  const n = X.length, e2 = eps * eps, nb = ML.range(n, () => []);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) if (ML.d2(X[i], X[j]) <= e2) { nb[i].push(j); if (i !== j) nb[j].push(i); }
  const lab = Array(n).fill(-2), core = nb.map(a => a.length >= minPts); let c = 0;
  for (let i = 0; i < n; i++) { if (lab[i] !== -2 || !core[i]) continue; lab[i] = c; const st = [i]; while (st.length) { const p = st.pop(); for (const q of nb[p]) if (lab[q] === -2 || lab[q] === -1) { lab[q] = c; if (core[q]) st.push(q); } } c++; }
  for (let i = 0; i < n; i++) if (lab[i] === -2) lab[i] = -1;
  return { lab, k: c, core };
};
/* DBSCAN on the sphere: lat/lon in degrees, radius in km (same results as scikit-learn with metric='haversine'); two O(n^2) passes, no neighbour lists */
ML.dbscanGeo = (lat, lon, epsKm, minPts) => {
  const n = lat.length, q = Math.PI / 180, vx = new Float64Array(n), vy = new Float64Array(n), vz = new Float64Array(n);
  for (let i = 0; i < n; i++) { const a = lat[i] * q, b = lon[i] * q; vx[i] = Math.cos(a) * Math.cos(b); vy[i] = Math.cos(a) * Math.sin(b); vz[i] = Math.sin(a); }
  const ch = 2 * Math.sin(epsKm / 6371 / 2), t2 = ch * ch, cnt = new Int32Array(n).fill(1);
  for (let i = 0; i < n; i++) { const x = vx[i], y = vy[i], z = vz[i]; for (let j = i + 1; j < n; j++) { const dx = x - vx[j], dy = y - vy[j], dz = z - vz[j]; if (dx * dx + dy * dy + dz * dz <= t2) { cnt[i]++; cnt[j]++; } } }
  const core = Array.from(cnt, c => c >= minPts), par = Int32Array.from({ length: n }, (_, i) => i), find = i => { while (par[i] !== i) { par[i] = par[par[i]]; i = par[i]; } return i; }, host = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) { const x = vx[i], y = vy[i], z = vz[i], ci = core[i]; for (let j = i + 1; j < n; j++) { if (!ci && !core[j]) continue; const dx = x - vx[j], dy = y - vy[j], dz = z - vz[j]; if (dx * dx + dy * dy + dz * dz > t2) continue;
    if (ci && core[j]) { const a = find(i), b = find(j); if (a !== b) par[a] = b; } else if (ci) { if (host[j] < 0) host[j] = i; } else if (host[i] < 0) host[i] = j; } }
  const lab = new Array(n).fill(-1), ids = new Map();
  for (let i = 0; i < n; i++) { const c = core[i] ? i : host[i]; if (c < 0) continue; const r = find(c); if (!ids.has(r)) ids.set(r, ids.size); lab[i] = ids.get(r); }
  return { lab, k: ids.size, core };
};
ML.ari = (a, b) => {
  const n = a.length, m = new Map(), ra = new Map(), rb = new Map(), c2 = v => v * (v - 1) / 2;
  for (let i = 0; i < n; i++) { const k = a[i] + '|' + b[i]; m.set(k, (m.get(k) || 0) + 1); ra.set(a[i], (ra.get(a[i]) || 0) + 1); rb.set(b[i], (rb.get(b[i]) || 0) + 1); }
  let s = 0, sa = 0, sb = 0; for (const v of m.values()) s += c2(v); for (const v of ra.values()) sa += c2(v); for (const v of rb.values()) sb += c2(v);
  const e = sa * sb / c2(n), mx = (sa + sb) / 2; return mx === e ? 1 : (s - e) / (mx - e);
};

/* ---------- small multilayer perceptron (softmax output, cross-entropy) ---------- */
ML.mlp = (sizes, { seed = 1, act = 'relu' } = {}) => {
  const rnd = ML.rng(seed), L = sizes.length - 1, W = [], B = [], st = [];
  for (let l = 0; l < L; l++) { const fi = sizes[l], fo = sizes[l + 1], w = new Float64Array(fi * fo), s = Math.sqrt((act === 'relu' ? 2 : 1) / fi); for (let i = 0; i < w.length; i++) w[i] = ML.randn(rnd) * s; W.push(w); B.push(new Float64Array(fo)); st.push({ mw: new Float64Array(fi * fo), vw: new Float64Array(fi * fo), mb: new Float64Array(fo), vb: new Float64Array(fo) }); }
  const g = act === 'relu' ? v => v > 0 ? v : 0 : Math.tanh, dg = act === 'relu' ? a => a > 0 ? 1 : 0 : a => 1 - a * a;
  const net = { sizes, W, B, t: 0 };
  net.forward = x => { const A = [x]; for (let l = 0; l < L; l++) { const fi = sizes[l], fo = sizes[l + 1], a = A[l], z = new Float64Array(fo), w = W[l]; for (let o = 0; o < fo; o++) { let s = B[l][o]; const off = o * fi; for (let i = 0; i < fi; i++) s += w[off + i] * a[i]; z[o] = l < L - 1 ? g(s) : s; } A.push(z); } return A; };
  net.proba = x => ML.softmax(Array.from(net.forward(x)[L]));
  net.eval = (X, y) => { let loss = 0, ok = 0; for (let i = 0; i < X.length; i++) { const p = net.proba(X[i]); loss -= Math.log(Math.max(p[y[i]], 1e-12)); if (ML.argmax(p) === y[i]) ok++; } return { loss: loss / X.length, acc: ok / X.length }; };
  // one mini-batch step; opt: {lr, opt:'sgd'|'momentum'|'adam', wd (L2 weight decay), mom}
  net.step = (X, y, batch, { lr = 0.01, opt = 'adam', wd = 0, mom = 0.9 } = {}) => {
    const gW = W.map(w => new Float64Array(w.length)), gB = B.map(b => new Float64Array(b.length));
    for (const i of batch) {
      const A = net.forward(X[i]); let delta = Float64Array.from(ML.softmax(Array.from(A[L]))); delta[y[i]] -= 1;
      for (let l = L - 1; l >= 0; l--) {
        const fi = sizes[l], fo = sizes[l + 1], a = A[l], w = W[l], nd = l > 0 ? new Float64Array(fi) : null;
        for (let o = 0; o < fo; o++) { const dl = delta[o]; if (!dl) continue; gB[l][o] += dl; const off = o * fi; for (let k = 0; k < fi; k++) { gW[l][off + k] += dl * a[k]; if (nd) nd[k] += dl * w[off + k]; } }
        if (nd) { for (let k = 0; k < fi; k++) nd[k] *= dg(a[k]); delta = nd; }
      }
    }
    net.t++; const bs = batch.length, b1 = 0.9, b2 = 0.999;
    const upd = (p, gr, m, v, decay) => { for (let i = 0; i < p.length; i++) { const gi = gr[i] / bs + (decay ? wd * p[i] : 0); if (opt === 'adam') { m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi; p[i] -= lr * (m[i] / (1 - Math.pow(b1, net.t))) / (Math.sqrt(v[i] / (1 - Math.pow(b2, net.t))) + 1e-8); } else if (opt === 'momentum') { m[i] = mom * m[i] + gi; p[i] -= lr * m[i]; } else p[i] -= lr * gi; } };
    for (let l = 0; l < L; l++) { upd(W[l], gW[l], st[l].mw, st[l].vw, true); upd(B[l], gB[l], st[l].mb, st[l].vb, false); }
  };
  return net;
};

/* ---------- ranking metrics ---------- */
// scores: higher = more positive; y: 0/1. Returns the ROC and PR curves with one point per distinct threshold.
ML.curves = (scores, y) => {
  const o = ML.range(y.length).sort((a, b) => scores[b] - scores[a]), P = ML.sum(y), N = y.length - P;
  const thr = [], tpr = [0], fpr = [0], prec = [1], rec = [0]; let tp = 0, fp = 0, auc = 0, ap = 0;
  for (let i = 0; i < o.length; i++) {
    if (y[o[i]]) tp++; else fp++;
    if (i === o.length - 1 || scores[o[i + 1]] !== scores[o[i]]) {
      const t = tp / P, f = fp / N; auc += (f - fpr[fpr.length - 1]) * (t + tpr[tpr.length - 1]) / 2; ap += (t - rec[rec.length - 1]) * (tp / (tp + fp));
      thr.push(scores[o[i]]); tpr.push(t); fpr.push(f); prec.push(tp / (tp + fp)); rec.push(t);
    }
  }
  return { thr, tpr, fpr, prec, rec, auc, ap, P, N };
};
ML.confusion = (scores, y, t) => { let tp = 0, fp = 0, tn = 0, fn = 0; for (let i = 0; i < y.length; i++) { if (scores[i] >= t) { if (y[i]) tp++; else fp++; } else { if (y[i]) fn++; else tn++; } } return { tp, fp, tn, fn }; };

/* ---------- text-overlap metrics for generated output ---------- */
ML.tok = s => (s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []);                 // words and numbers; the same rule as the Python cell of unit 20
ML.ngrams = (t, n) => { const m = new Map(); for (let i = 0; i + n <= t.length; i++) { const k = t.slice(i, i + n).join(' '); m.set(k, (m.get(k) || 0) + 1); } return m; };
// sentence-level BLEU with add-one smoothing: p = raw clipped n-gram precisions, score = brevity penalty x geometric mean of (hits + 1) / (n-grams + 1)
ML.bleu = (cand, ref, N = 4) => {
  const c = ML.tok(cand), r = ML.tok(ref), p = []; let lp = 0;
  for (let n = 1; n <= N; n++) { const cg = ML.ngrams(c, n), rg = ML.ngrams(r, n); let hit = 0, tot = 0; for (const [k, v] of cg) { tot += v; hit += Math.min(v, rg.get(k) || 0); } p.push(tot ? hit / tot : 0); lp += Math.log((hit + 1) / (tot + 1)) / N; }
  const bp = c.length >= r.length ? 1 : (c.length ? Math.exp(1 - r.length / c.length) : 0);
  return { p, bp, score: c.length && r.length ? bp * Math.exp(lp) : 0 };
};
ML.rougeL = (cand, ref) => { const c = ML.tok(cand), r = ML.tok(ref), T = ML.range(c.length + 1, () => new Int32Array(r.length + 1)); for (let i = 1; i <= c.length; i++) for (let j = 1; j <= r.length; j++) T[i][j] = c[i - 1] === r[j - 1] ? T[i - 1][j - 1] + 1 : Math.max(T[i - 1][j], T[i][j - 1]); const l = c.length && r.length ? T[c.length][r.length] : 0, pr = c.length ? l / c.length : 0, rc = r.length ? l / r.length : 0; return { lcs: l, p: pr, r: rc, f: pr + rc ? 2 * pr * rc / (pr + rc) : 0 }; };
ML.tokenF1 = (cand, ref) => { const c = ML.tok(cand), rg = ML.ngrams(ML.tok(ref), 1), cg = ML.ngrams(c, 1); let hit = 0; for (const [k, v] of cg) hit += Math.min(v, rg.get(k) || 0); const rl = ML.tok(ref).length, p = c.length ? hit / c.length : 0, r = rl ? hit / rl : 0; return { p, r, f: p + r ? 2 * p * r / (p + r) : 0 }; };

(typeof window !== 'undefined' ? window : globalThis).ML = ML;
})();
