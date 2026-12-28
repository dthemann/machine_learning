import numpy as np, pandas as pd, time
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from util import *
bank = pd.read_csv(DATA / "bank_marketing.csv").drop(columns="duration"); y = (bank.pop("subscribed") == "yes").astype(int)
Xtr, Xte, ytr, yte = train_test_split(bank, y, test_size=0.25, stratify=y, random_state=0)
prep = make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False), make_column_selector(dtype_exclude="number")), (StandardScaler(), make_column_selector(dtype_include="number")))
A, Bm = prep.fit_transform(Xtr), prep.transform(Xte)
Ctr, Cte = Xtr.copy(), Xte.copy()
for c in bank.select_dtypes(exclude="number"): Ctr[c], Cte[c] = Ctr[c].astype("category"), Cte[c].astype("category")
gb = lambda **k: HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0, **k)
models = {"lr": ("Logistic regression", LogisticRegression(max_iter=2000), A, Bm), "nb": ("Gaussian naive Bayes", GaussianNB(), A, Bm),
          "rf": ("Random forest", RandomForestClassifier(200, min_samples_leaf=5, n_jobs=2, random_state=0), A, Bm),
          "gb": ("Gradient boosting", gb(), Ctr, Cte), "gbw": ("Boosting, balanced class weights", gb(class_weight="balanced"), Ctr, Cte)}
yt = yte.values; out = {"models": {}, "base": float(yt.mean()), "n": int(len(yt))}; cv = StratifiedKFold(5, shuffle=True, random_state=0); t0 = time.time()
def summary(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); q = np.quantile(p, np.linspace(0, 1, 11)); q[-1] += 1e-9; b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
    bins = [[float(p[b == k].mean()), float(yt[b == k].mean()), int((b == k).sum())] for k in range(10) if (b == k).any()]
    ece = sum(n / len(p) * abs(mp - fp) for mp, fp, n in bins); hist = np.histogram(p, bins=20, range=(0, 1))[0].tolist()
    return {"bins": r(bins, 4), "brier": float(brier_score_loss(yt, p)), "logloss": float(log_loss(yt, p)), "ece": float(ece), "auc": float(roc_auc_score(yt, p)), "mean": float(p.mean()), "hist": hist}
for key, (name, m, Xa, Xb) in models.items():
    oof = cross_val_predict(m, Xa, ytr, cv=cv, method="predict_proba")[:, 1]; p = m.fit(Xa, ytr).predict_proba(Xb)[:, 1]
    sig = LogisticRegression(C=1e6, max_iter=1000).fit(oof.reshape(-1, 1), ytr); iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, ytr)
    out["models"][key] = {"name": name, "none": summary(p), "sigmoid": summary(sig.predict_proba(p.reshape(-1, 1))[:, 1]), "isotonic": summary(iso.predict(p))}
    print(key, {k: round(out["models"][key][k]["brier"], 4) for k in ("none", "sigmoid", "isotonic")}, "mean p", round(p.mean(), 3), f"{time.time()-t0:.0f}s")
    if key == "gb":
        edges = np.linspace(0, 1, 401); out["cost"] = {"pos": np.histogram(p[yt == 1], bins=edges)[0].tolist(), "neg": np.histogram(p[yt == 0], bins=edges)[0].tolist()}
save("u14", out)
