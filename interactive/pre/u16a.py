"""Unit 16, anomaly detection: 357 benign tumours plus 10 malignant ones drawn at random, treated as unlabelled data.
Writes site/data/u16a.json: for five draws, the two-feature view with score maps of four detectors; and the results of six detectors
on all 30 features over 30 draws."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from util import *
bc = load_breast_cancer(); X, y = bc.data, (bc.target == 0).astype(int)              # 1 = malignant
names = list(bc.feature_names); F2 = [names.index("worst area"), names.index("worst concave points")]
ben, mal = np.where(y == 0)[0], np.where(y == 1)[0]
def draw(seed): rng = np.random.default_rng(seed); return np.r_[ben, rng.choice(mal, 10, replace=False)]
def detectors(Z, G=None):
    out = {}
    nn = NearestNeighbors(n_neighbors=11).fit(Z); out["knn"] = (nn.kneighbors(Z)[0][:, -1], None if G is None else nn.kneighbors(G, n_neighbors=10)[0][:, -1])
    lof = LocalOutlierFactor(n_neighbors=20).fit(Z); out["lof"] = (-lof.negative_outlier_factor_, None if G is None else -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Z).score_samples(G))
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Z); out["iforest"] = (-iso.score_samples(Z), None if G is None else -iso.score_samples(G))
    mcd = MinCovDet(random_state=0).fit(Z); out["mahal"] = (np.sqrt(mcd.mahalanobis(Z)), None if G is None else np.sqrt(mcd.mahalanobis(G)))
    if G is None:
        out["ocsvm"] = (-OneClassSVM(nu=0.05, gamma="scale").fit(Z).score_samples(Z), None)
        pca = PCA(5).fit(Z); out["pca"] = (((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(1), None)
    return out
out = {"features": ["worst area", "worst concave points"], "draws": []}
gx, gy = np.linspace(-3.4, 4.6, 51), np.linspace(-2.6, 5.4, 51); G = np.array([[a, b] for b in gy for a in gx])
for seed in range(5):
    idx = draw(seed); Z = StandardScaler().fit_transform(np.log1p(X[idx][:, F2])); yy = y[idx]
    rec = {"x": r(Z[:, 0], 2), "y": r(Z[:, 1], 2), "mal": "".join(map(str, yy)), "det": {}}
    for k, (s, g) in detectors(Z, G).items():
        pct = lambda v: np.searchsorted(np.sort(s), v, side="right") / len(s)               # share of the data that is less unusual
        code = "0123456789abcdefghijklmnopqrstuvwxyz"                                         # the map: share of the data that is less unusual, in 36 steps, one character per cell
        rec["det"][k] = {"s": [float(f"{v:.4g}") for v in s], "grid": "".join(code[min(35, int(v * 36))] for v in pct(g)), "ap": float(average_precision_score(yy, s))}
    out["draws"].append(rec); print(seed, {k: round(v["ap"], 3) for k, v in rec["det"].items()})
out["grid"] = {"x": r(gx, 3), "y": r(gy, 3)}
res = {}
for seed in range(30):
    idx = draw(seed); Z = StandardScaler().fit_transform(np.log1p(X[idx])); yy = y[idx]
    for k, (s, _) in detectors(Z).items():
        res.setdefault(k, []).append([average_precision_score(yy, s), roc_auc_score(yy, s), int(yy[np.argsort(-s)[:10]].sum())])
out["all30"] = {k: {"ap": float(np.mean([v[0] for v in L])), "ap_sd": float(np.std([v[0] for v in L])), "auc": float(np.mean([v[1] for v in L])), "top10": float(np.mean([v[2] for v in L])), "top10_min": int(min(v[2] for v in L)), "top10_max": int(max(v[2] for v in L))} for k, L in res.items()}
print({k: {a: round(b, 3) for a, b in v.items()} for k, v in out["all30"].items()})
save("u16a", out)
