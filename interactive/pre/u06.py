import numpy as np, pandas as pd, time
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import learning_curve, ShuffleSplit
from util import *
# ---------- A: how good is each validation scheme? (ground truth from 8,000 unseen districts)
h = pd.read_csv(DATA / "housing.csv")
h["total_bedrooms"] = h.total_bedrooms.fillna(h.total_bedrooms.median())
F = np.column_stack([h.median_income, h.housing_median_age, np.log(h.total_rooms / h.households), np.log(h.total_bedrooms / h.total_rooms),
                     np.log(h.population / h.households), h.latitude, h.longitude, (h.ocean_proximity == "INLAND").astype(float)])
y = h.median_house_value.values / 1000.0
rng = np.random.default_rng(0)
perm = rng.permutation(len(h)); future, pool = perm[:8000], perm[8000:]
def fitpred(Xa, ya, Xb, alpha=1.0):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-12; A = (Xa - mu) / sd; my = ya.mean()
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ya - my))
    return my + ((Xb - mu) / sd) @ w
def kfold_sq(X, Y, k, r):
    p = r.permutation(len(Y)); sq = np.empty(len(Y))
    for f in np.array_split(p, k):
        tr = np.setdiff1d(p, f, assume_unique=True); sq[f] = (Y[f] - fitpred(X[tr], Y[tr], X[f])) ** 2
    return sq, [np.sqrt(sq[f].mean()) for f in np.array_split(p, k)]
out = {}; t0 = time.time()
for n in [100, 300, 1000]:
    R = 300; res = {k: [] for k in ["holdout", "k5", "k10", "r5x5", "loo"]}; truths = []; naive = []
    for rep in range(R):
        idx = rng.choice(pool, n, replace=False); X, Y = F[idx], y[idx]
        truth = np.sqrt(np.mean((y[future] - fitpred(X, Y, F[future])) ** 2)); truths.append(truth)
        p = rng.permutation(n); te, tr = p[: n // 5], p[n // 5:]
        res["holdout"].append(np.sqrt(np.mean((Y[te] - fitpred(X[tr], Y[tr], X[te])) ** 2)) - truth)
        sq, fr = kfold_sq(X, Y, 5, rng); res["k5"].append(np.sqrt(sq.mean()) - truth); naive.append(np.std(fr, ddof=1) / np.sqrt(5))
        sq, _ = kfold_sq(X, Y, 10, rng); res["k10"].append(np.sqrt(sq.mean()) - truth)
        res["r5x5"].append(np.sqrt(np.mean([kfold_sq(X, Y, 5, rng)[0].mean() for _ in range(5)])) - truth)
        sq, _ = kfold_sq(X, Y, n, rng); res["loo"].append(np.sqrt(sq.mean()) - truth)
    out[str(n)] = {"truth": float(np.mean(truths)), "naive_se": float(np.mean(naive)), "d": {k: r(v, 2) for k, v in res.items()}}
    print(n, "truth", round(np.mean(truths), 1), {k: (round(float(np.mean(v)), 2), round(float(np.std(v)), 2)) for k, v in res.items()}, "naive SE k5", round(np.mean(naive), 2), f"{time.time()-t0:.0f}s")
# ---------- B: learning curves on ESOL with bands
e = pd.read_csv(DATA / "esol.csv"); feats = ["mol_weight", "h_donors", "rings", "rot_bonds", "polar_area", "min_degree"]
X, Y = e[feats], e.log_sol
sizes = [30, 60, 120, 240, 480, 900]; lc = {"sizes": sizes, "delaney": float(np.sqrt(np.mean((Y - e.delaney_pred) ** 2)))}
for name, m in [("ridge", make_pipeline(StandardScaler(), Ridge())), ("forest", RandomForestRegressor(200, random_state=0, n_jobs=2))]:
    n_, tr, va = learning_curve(m, X, Y, train_sizes=sizes, cv=ShuffleSplit(20, test_size=0.2, random_state=0), scoring="neg_root_mean_squared_error")
    lc[name] = {"train": r(-tr.mean(1), 3), "train_sd": r(tr.std(1), 3), "valid": r(-va.mean(1), 3), "valid_sd": r(va.std(1), 3)}
    print(name, lc[name]["train"], lc[name]["valid"], f"{time.time()-t0:.0f}s")
out["lc"] = lc
save("u06", out)
