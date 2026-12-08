import numpy as np, pandas as pd, time, json
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import root_mean_squared_error as rmse
from joblib import Parallel, delayed
from util import *
h = pd.read_csv(DATA / "housing.csv"); h["ocean_proximity"] = h.ocean_proximity.astype("category")
X = h.drop(columns="median_house_value"); y = h.median_house_value / 1000
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
Xs, ys = Xtr.iloc[:8000], ytr.iloc[:8000]
kf = KFold(3, shuffle=True, random_state=0); t0 = time.time()
def cv(params, X=Xs, Y=ys, folds=kf):
    return float(-cross_val_score(HGB(categorical_features="from_dtype", early_stopping=False, random_state=0, **params), X, Y, cv=folds, scoring="neg_root_mean_squared_error").mean())
G = 21; lrs = np.logspace(np.log10(0.005), 0, G); leaves = np.array([2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 32, 41, 51, 64, 81, 102, 128, 161, 203, 256]); l2s = np.logspace(-3, 2, G)
assert len(leaves) == G, len(leaves)
# surface A: learning rate x leaves (both matter and interact); surface B: learning rate x L2 penalty (one matters)
A = Parallel(n_jobs=2)(delayed(cv)({"learning_rate": lr, "max_leaf_nodes": int(lv), "max_iter": 200}) for lv in leaves for lr in lrs)
print("A done", f"{time.time()-t0:.0f}s"); 
Bz = Parallel(n_jobs=2)(delayed(cv)({"learning_rate": lr, "l2_regularization": l2, "max_iter": 200, "max_leaf_nodes": 31}) for l2 in l2s for lr in lrs)
print("B done", f"{time.time()-t0:.0f}s")
A = np.array(A).reshape(G, G); Bz = np.array(Bz).reshape(G, G)
# ---- typical outcome of each strategy over 300 seeds (same GP-EI as the lab's JavaScript)
def grid_idx(k): return [int(round((i + 0.5) / k * G - 0.5)) for i in range(k)]
def bo(Z, n, rng):
    cand = [(i, j) for i in range(G) for j in range(G)]; P = np.array(cand) / (G - 1); done = [int(c) for c in rng.choice(len(cand), 4, replace=False)]
    while len(done) < n:
        yv = np.array([min(Z[cand[c]], 150) for c in done]); mu, sd = yv.mean(), yv.std() + 1e-9; t = (yv - mu) / sd
        Xd = P[done]; K = np.exp(-((Xd[:, None, :] - Xd[None, :, :]) ** 2).sum(-1) / (2 * 0.25 ** 2)) + 1e-3 * np.eye(len(done)); Ki = np.linalg.inv(K)
        ks = np.exp(-((P[:, None, :] - Xd[None, :, :]) ** 2).sum(-1) / (2 * 0.25 ** 2)); m = ks @ Ki @ t; v = np.clip(1 - np.einsum("ij,jk,ik->i", ks, Ki, ks), 1e-9, None); s = np.sqrt(v)
        from scipy.stats import norm
        z = (t.min() - m) / s; ei = (t.min() - m) * norm.cdf(z) + s * norm.pdf(z); ei[done] = -1; done.append(int(ei.argmax()))
    return [Z[cand[c]] for c in done]
summ = {}
for name, Z in (("A", A), ("B", Bz)):
    rng = np.random.default_rng(0); res = {}
    for n in (9, 16, 25, 36):
        k = int(n ** .5); gi = grid_idx(k); gbest = min(Z[i, j] for i in gi for j in gi)
        rnd = [min(Z.ravel()[rng.choice(G * G, n, replace=False)]) for _ in range(300)]
        bos = [min(bo(Z, n, rng)) for _ in range(100)]
        res[str(n)] = {"grid": float(gbest), "random_med": float(np.median(rnd)), "random_q": [float(np.quantile(rnd, .1)), float(np.quantile(rnd, .9))], "bo_med": float(np.median(bos)), "bo_q": [float(np.quantile(bos, .1)), float(np.quantile(bos, .9))]}
    summ[name] = res; print(name, "min", Z.min(), json.dumps(res)[:400])
# ---- successive halving: 81 random configurations with validation RMSE at 22, 67, 200, 600 trees
Xf, Xv, yf, yv = train_test_split(Xs, ys, test_size=0.25, random_state=1); rng = np.random.default_rng(1); cfgs = []
def run(c):
    m = HGB(categorical_features="from_dtype", early_stopping=False, random_state=0, max_iter=600, **c).fit(Xf, yf); st = list(m.staged_predict(Xv))
    return [float(rmse(yv, st[b - 1])) for b in (22, 67, 200, 600)]
for _ in range(81):
    cfgs.append({"learning_rate": float(10 ** rng.uniform(-2.3, 0)), "max_leaf_nodes": int(round(2 ** rng.uniform(2, 8))), "min_samples_leaf": int(round(10 ** rng.uniform(0.5, 2.3))), "l2_regularization": float(10 ** rng.uniform(-3, 1))})
curves = Parallel(n_jobs=2)(delayed(run)(c) for c in cfgs); print("halving done", f"{time.time()-t0:.0f}s")
# ---- optimism of the best CV score: small data (400 rows), 300 random configurations, 5-fold CV vs 8,000 unseen rows
Xsm, ysm = Xtr.iloc[8000:8400], ytr.iloc[8000:8400]; Xbig, ybig = Xtr.iloc[8400:16400], ytr.iloc[8400:16400]; k5 = KFold(5, shuffle=True, random_state=0); rng = np.random.default_rng(2)
def opt(c):
    cvs = cv(c, Xsm, ysm, k5); m = HGB(categorical_features="from_dtype", early_stopping=False, random_state=0, **c).fit(Xsm, ysm); return cvs, float(rmse(ybig, m.predict(Xbig)))
oc = [{"learning_rate": float(10 ** rng.uniform(-2.3, 0)), "max_leaf_nodes": int(round(2 ** rng.uniform(1, 6))), "min_samples_leaf": int(round(10 ** rng.uniform(0, 1.7))), "max_iter": int(round(10 ** rng.uniform(1.3, 2.7)))} for _ in range(300)]
ot = np.array(Parallel(n_jobs=2)(delayed(opt)(c) for c in oc)); print("optimism done", f"{time.time()-t0:.0f}s")
Ns = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300]; rng = np.random.default_rng(3); sel_cv, sel_te = [], []
for N in Ns:
    a, b = [], []
    for _ in range(2000):
        idx = rng.choice(300, N, replace=False); w = idx[ot[idx, 0].argmin()]; a.append(ot[w, 0]); b.append(ot[w, 1])
    sel_cv.append(float(np.mean(a))); sel_te.append(float(np.mean(b)))
print("optimism", list(zip(Ns, np.round(sel_cv, 1), np.round(sel_te, 1))))
save("u13", {"lr": r(lrs, 5), "leaves": leaves.tolist(), "l2": r(l2s, 5), "A": r(A, 2), "B": r(Bz, 2), "summary": summ,
             "halving": {"budgets": [22, 67, 200, 600], "cfg": cfgs, "curves": r(curves, 2)}, "optimism": {"N": Ns, "cv": r(sel_cv, 2), "test": r(sel_te, 2), "best_possible": float(ot[:, 1].min())}})
