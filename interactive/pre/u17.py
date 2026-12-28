import numpy as np, pandas as pd, json, warnings
warnings.simplefilter("ignore")
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import roc_auc_score, pairwise_distances
from scipy.stats import spearmanr
import umap
from util import *
d = load_digits(); X = d.data; y = d.target; idx = np.arange(len(X))
Xtr, Xte, ytr, yte, itr, ite = train_test_split(X, y, idx, test_size=0.25, stratify=y, random_state=0)
ch = "0123456789abcdefg"; test = np.zeros(len(X), int); test[ite] = 1
save("digits", {"px": ["".join(ch[int(v)] for v in row) for row in X], "y": "".join(str(v) for v in y), "test": "".join(str(v) for v in test)})
out = {}
# PCA on the training images; reconstruction of test images
pca = PCA().fit(Xtr); cum = np.cumsum(pca.explained_variance_ratio_); cen = Xte - pca.mean_
rm = [float(np.sqrt(np.mean((cen - cen @ pca.components_[:k].T @ pca.components_[:k]) ** 2))) for k in range(1, 65)]
demo = [int(i) for c in range(10) for i in ite[yte == c][:2]]
out["pca"] = {"mean": r(pca.mean_, 3), "comps": r(pca.components_, 4), "evr": r(pca.explained_variance_ratio_, 5), "rmse": r(np.array(rm), 3), "demo": demo, "need": {str(s): int(np.searchsorted(cum, s) + 1) for s in (0.8, 0.9, 0.95, 0.99)}}
# k-NN accuracy on the first k components
ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 64]
out["knn"] = {"k": ks, "acc": [round(float(cross_val_score(make_pipeline(PCA(k), KNeighborsClassifier(5)), Xtr, ytr, cv=5).mean()), 4) for k in ks], "full": round(float(cross_val_score(KNeighborsClassifier(5), Xtr, ytr, cv=5).mean()), 4)}
# breast cancer: scores and loadings
bc = load_breast_cancer(); Xc = StandardScaler().fit_transform(bc.data); pc = PCA(2).fit(Xc); Sc = pc.transform(Xc); mal = (bc.target == 0).astype(int)
out["bc"] = {"s1": r(Sc[:, 0], 2), "s2": r(Sc[:, 1], 2), "mal": mal.tolist(), "names": list(bc.feature_names), "l1": r(pc.components_[0], 3), "l2": r(pc.components_[1], 3), "evr": r(pc.explained_variance_ratio_, 4), "evr_raw": r(PCA(2).fit(bc.data).explained_variance_ratio_, 4),
             "auc1": round(float(roc_auc_score(mal, Sc[:, 0])), 3), "auc2": round(float(roc_auc_score(mal, Sc[:, 1])), 3)}
print("bc evr", out["bc"]["evr"], "raw", out["bc"]["evr_raw"], "AUC PC1", out["bc"]["auc1"], "PC2", out["bc"]["auc2"], "mean PC1 mal/ben", Sc[mal == 1, 0].mean().round(2), Sc[mal == 0, 0].mean().round(2))
print(pd.DataFrame({"l1": pc.components_[0], "l2": pc.components_[1]}, index=bc.feature_names).round(2).iloc[:10].to_string())
# embeddings of all 1,797 digits
cv = StratifiedKFold(5, shuffle=True, random_state=0); rs = np.random.default_rng(0).choice(len(X), 600, replace=False); D0 = pairwise_distances(X[rs])[np.triu_indices(600, 1)]
def pack(Z):
    span = (Z.max(0) - Z.min(0)).max(); q = 0.5 + (Z - (Z.max(0) + Z.min(0)) / 2) / span
    return np.clip(np.round(q * 999), 0, 999).astype(int)
def entry(key, method, label, Z):
    e = {"id": key, "method": method, "label": label, "trust": round(float(trustworthiness(X, Z, n_neighbors=10)), 3), "knn": round(float(cross_val_score(KNeighborsClassifier(5), Z, y, cv=cv).mean()), 3),
         "rho": round(float(spearmanr(D0, pairwise_distances(Z[rs])[np.triu_indices(600, 1)])[0]), 3), "x": pack(Z)[:, 0].tolist(), "y": pack(Z)[:, 1].tolist()}
    print(key, e["trust"], e["knn"], e["rho"]); return e
U = lambda **k: umap.UMAP(random_state=0, n_jobs=1, compatibility_layout=False, **k).fit_transform(X)
emb = [entry("pca", "pca", "2 components", PCA(2).fit_transform(X)),
       entry("tsne5", "tsne", "perplexity 5", TSNE(perplexity=5, init="pca", random_state=0).fit_transform(X)),
       entry("tsne30", "tsne", "perplexity 30", TSNE(perplexity=30, init="pca", random_state=0).fit_transform(X)),
       entry("tsne30b", "tsne", "30, another random start", TSNE(perplexity=30, init="random", random_state=1).fit_transform(X)),
       entry("tsne100", "tsne", "perplexity 100", TSNE(perplexity=100, init="pca", random_state=0).fit_transform(X)),
       entry("umap5", "umap", "5 neighbours", U(n_neighbors=5, min_dist=0.1)),
       entry("umap15", "umap", "15 neighbours", U(n_neighbors=15, min_dist=0.1)),
       entry("umap50", "umap", "50 neighbours", U(n_neighbors=50, min_dist=0.1)),
       entry("umap15d", "umap", "15, min_dist 0.8", U(n_neighbors=15, min_dist=0.8))]
out["emb"] = emb; out["knn64"] = round(float(cross_val_score(KNeighborsClassifier(5), X, y, cv=cv).mean()), 3); out["pca2evr"] = r(PCA(2).fit(X).explained_variance_ratio_, 4)
save("u17", out)
print(out["pca"]["need"], out["knn"], out["knn64"], out["pca2evr"], "demo", demo[:6])
