"""Winner's curse: validation score of the selected configuration vs its true error (same fitted model)."""
import numpy as np, pandas as pd, json
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error as rmse
from joblib import Parallel, delayed
from util import *
h = pd.read_csv(DATA / "housing.csv"); h["ocean_proximity"] = h.ocean_proximity.astype("category")
X = h.drop(columns="median_house_value"); y = h.median_house_value / 1000
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
Xbig, ybig = Xtr.iloc[8000:16000], ytr.iloc[8000:16000]
rng = np.random.default_rng(2)
cfgs = [{"learning_rate": float(10 ** rng.uniform(-2.3, 0)), "max_leaf_nodes": int(round(2 ** rng.uniform(1, 6))), "min_samples_leaf": int(round(10 ** rng.uniform(0, 1.7))), "max_iter": int(round(10 ** rng.uniform(1.3, 2.7)))} for _ in range(150)]
def one(rep):
    idx = np.random.default_rng(100 + rep).choice(8000, 400, replace=False); a, b = idx[:300], idx[300:]; out = []
    for c in cfgs:
        m = HGB(categorical_features="from_dtype", early_stopping=False, random_state=0, **c).fit(Xtr.iloc[a], ytr.iloc[a])
        out.append((rmse(ytr.iloc[b], m.predict(Xtr.iloc[b])), rmse(ybig, m.predict(Xbig))))
    return out
R = np.array(Parallel(n_jobs=2)(delayed(one)(r_) for r_ in range(20)))        # reps x configs x (val, true)
Ns = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 150]; rng = np.random.default_rng(3); sv, st, sb = [], [], []
for N in Ns:
    a, b, c = [], [], []
    for _ in range(1000):
        rep = rng.integers(20); idx = rng.choice(150, N, replace=False); w = idx[R[rep, idx, 0].argmin()]
        a.append(R[rep, w, 0]); b.append(R[rep, w, 1]); c.append(R[rep, idx, 1].min())
    sv.append(float(np.mean(a))); st.append(float(np.mean(b))); sb.append(float(np.mean(c)))
print(list(zip(Ns, np.round(sv, 1), np.round(st, 1), np.round(sb, 1))))
D = json.load(open(OUT / "u13.json")); D["optimism"] = {"N": Ns, "val": r(sv, 2), "test": r(st, 2), "oracle": r(sb, 2)}; save("u13", D)
