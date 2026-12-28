import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram
from util import *
p = pd.read_csv(DATA / "penguins.csv").dropna().reset_index(drop=True)
feats = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X = StandardScaler().fit_transform(p[feats]); sp = p.species; names = ["Adelie", "Chinstrap", "Gentoo"]
# choosing k: the same procedure and random numbers as the code cell
rng = np.random.default_rng(0)
def stability(k, pairs=20):
    s = []
    for _ in range(pairs):
        a, b = (KMeans(n_clusters=k, n_init=5, random_state=int(rng.integers(1e6))).fit(X[rng.choice(len(X), int(0.8 * len(X)), replace=False)]) for _ in range(2))
        s.append(adjusted_rand_score(a.predict(X), b.predict(X)))
    return float(np.mean(s))
choose = []
for k in range(2, 9):
    m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    choose.append({"k": k, "inertia": round(float(m.inertia_), 1), "sil": round(float(silhouette_score(X, m.labels_)), 3), "stab": round(stability(k), 3), "ari": round(float(adjusted_rand_score(sp, m.labels_)), 3)})
out = {"choose": choose, "inertia1": round(float(((X - X.mean(0)) ** 2).sum()), 1)}
# dendrogram of 60 penguins, Ward linkage
s = p.sample(60, random_state=3); Z = linkage(X[s.index], "ward"); dn = dendrogram(Z, no_plot=True)
out["dend"] = {"a": Z[:, 0].astype(int).tolist(), "b": Z[:, 1].astype(int).tolist(), "h": r(Z[:, 2], 4), "icoord": dn["icoord"], "dcoord": r(np.array(dn["dcoord"]), 4), "leaves": dn["leaves"],
               "species": [names.index(v) for v in s.species], "sex": [0 if v == "female" else 1 for v in s.sex]}
# Gaussian mixture on two features, reported in original units
f2 = ["bill_length_mm", "bill_depth_mm"]; R = p[f2].to_numpy(); sc = StandardScaler().fit(R); S2 = sc.transform(R); D = np.diag(sc.scale_)
g = GaussianMixture(3, n_init=5, random_state=0).fit(S2); lab = g.predict(S2); pr = g.predict_proba(S2).max(1); km2 = KMeans(3, n_init=10, random_state=0).fit(S2)
bic = [float(GaussianMixture(k, n_init=5, random_state=0).fit(S2).bic(S2)) for k in range(1, 7)]
out["gmm"] = {"bl": R[:, 0].tolist(), "bd": R[:, 1].tolist(), "y": [names.index(v) for v in sp], "means": r(sc.mean_ + g.means_ * sc.scale_, 3), "covs": [r(D @ c @ D, 4) for c in g.covariances_], "weights": r(g.weights_, 3),
              "lab": lab.tolist(), "maxp": r(pr, 3), "kmlab": km2.labels_.tolist(), "kmcen": r(sc.mean_ + km2.cluster_centers_ * sc.scale_, 3), "bic": r(np.array(bic), 1),
              "ari_gmm": round(float(adjusted_rand_score(sp, lab)), 3), "ari_km": round(float(adjusted_rand_score(sp, km2.labels_)), 3), "unsure": int((pr < 0.9).sum())}
# map sample, with reference results for the in-browser DBSCAN
h = pd.read_csv(DATA / "housing.csv").sample(3000, random_state=0); Rr = np.radians(h[["latitude", "longitude"]].to_numpy()); ref = []
for eps in (8, 12, 20, 25, 33):
    for ms in (5, 15, 25):
        l = DBSCAN(eps=eps / 6371, min_samples=ms, metric="haversine").fit_predict(Rr); ref.append({"eps": eps, "min": ms, "clusters": int(l.max() + 1), "noise": int((l < 0).sum()), "largest": int(np.bincount(l[l >= 0]).max())})
out["map"] = {"lat": h.latitude.tolist(), "lon": h.longitude.tolist(), "val": (h.median_house_value / 1000).round(0).astype(int).tolist(), "ref": ref}
save("u16", out)
print(choose); print({k: out["gmm"][k] for k in ("means", "weights", "bic", "ari_gmm", "ari_km", "unsure")}); print(ref[6:9]); print(np.bincount(out["dend"]["species"]))
