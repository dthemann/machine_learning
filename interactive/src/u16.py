# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score

penguins = pd.read_csv("data/penguins.csv").dropna().reset_index(drop=True)
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X = StandardScaler().fit_transform(penguins[features])
species = penguins["species"]            # never shown to the algorithms; used afterwards to grade the clusters
print(f"{X.shape[0]} penguins, {X.shape[1]} standardised features")

# %% kmeans | k-means, and what happens without scaling
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
print(f"standardised: inertia {km.inertia_:.1f}   silhouette {silhouette_score(X, km.labels_):.3f}   ARI against species {adjusted_rand_score(species, km.labels_):.3f}")
print(pd.crosstab(species, km.labels_, colnames=["cluster"]).to_string())
raw = KMeans(n_clusters=3, n_init=10, random_state=0).fit(penguins[features])
print(f"unscaled:     ARI against species {adjusted_rand_score(species, raw.labels_):.3f}   (body mass in grams dominates every distance)")

# %% choosek | Choosing k: inertia, silhouette and stability
#: Stability: cluster two random 80% subsamples, assign all penguins with both results, and measure how well the two assignments agree. A k whose clusters change with the sample is not a finding.
rng = np.random.default_rng(0)
def stability(k, pairs=20):
    scores = []
    for _ in range(pairs):
        a, b = (KMeans(n_clusters=k, n_init=5, random_state=int(rng.integers(1e6))).fit(X[rng.choice(len(X), int(0.8 * len(X)), replace=False)]) for _ in range(2))
        scores.append(adjusted_rand_score(a.predict(X), b.predict(X)))
    return np.mean(scores)
print(" k   inertia  silhouette  stability  ARI against species")
for k in range(2, 9):
    km_k = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"{k:2d}  {km_k.inertia_:8.1f}  {silhouette_score(X, km_k.labels_):10.3f}  {stability(k):9.3f}  {adjusted_rand_score(species, km_k.labels_):8.3f}")
six = KMeans(n_clusters=6, n_init=10, random_state=0).fit_predict(X)
species_sex = penguins["species"] + " " + penguins["sex"]
print(f"\nk = 6 against species and sex: ARI {adjusted_rand_score(species_sex, six):.3f}")
print(pd.crosstab(species_sex, six, rownames=[""], colnames=["cluster"]).to_string())

# %% compare | Five clusterings of the same data
models = {
    "k-means": KMeans(n_clusters=3, n_init=10, random_state=0),
    "agglomerative, Ward linkage": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    "agglomerative, single linkage": AgglomerativeClustering(n_clusters=3, linkage="single"),
    "Gaussian mixture, full covariance": GaussianMixture(n_components=3, n_init=5, random_state=0),
    "DBSCAN, eps 0.7, min_samples 10": DBSCAN(eps=0.7, min_samples=10),
}
for name, model in models.items():
    labels = model.fit_predict(X)
    sizes = sorted(np.bincount(labels[labels >= 0]).tolist(), reverse=True)
    print(f"{name:34s} clusters {len(sizes)}   sizes {str(sizes):16s} noise {np.sum(labels < 0):3d}   ARI against species {adjusted_rand_score(species, labels):.3f}")
bic = [GaussianMixture(n_components=k, n_init=5, random_state=0).fit(X).bic(X) for k in range(1, 7)]
print("Gaussian mixture, BIC for 1 to 6 components:", np.round(bic).astype(int).tolist())

# %% geo | DBSCAN on a map: dense areas of any shape, and noise
#: The haversine metric measures distance on a sphere and expects radians, so a radius of 20 km is 20 / 6371.
housing = pd.read_csv("data/housing.csv").sample(3000, random_state=0)
radians = np.radians(housing[["latitude", "longitude"]].to_numpy())
housing["cluster"] = DBSCAN(eps=20 / 6371, min_samples=15, metric="haversine").fit_predict(radians)
print(f"clusters {housing.cluster.max() + 1}   noise {np.mean(housing.cluster == -1):.1%}")
top = housing[housing.cluster >= 0].groupby("cluster").agg(districts=("latitude", "size"), latitude=("latitude", "mean"), longitude=("longitude", "mean"), median_value=("median_house_value", "median"))
print(top.sort_values("districts", ascending=False).head(6).round(2).to_string())

# %% nb1 | Plots: the clusters, a dendrogram and the map
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].scatter(penguins["bill_length_mm"], penguins["bill_depth_mm"], c=km.labels_, cmap="tab10", s=14)
axes[0].set(xlabel="bill length, mm", ylabel="bill depth, mm", title="k-means, k = 3 (fitted on four features)")
sample = penguins.sample(60, random_state=3)
dendrogram(linkage(X[sample.index], "ward"), labels=sample["species"].str[0].to_numpy(), ax=axes[1], leaf_font_size=7)
axes[1].set(title="Ward linkage, 60 penguins", ylabel="merge distance")
axes[2].scatter(housing["longitude"], housing["latitude"], c=np.where(housing.cluster < 0, -1, housing.cluster % 10), cmap="tab10", s=4)
axes[2].set(xlabel="longitude", ylabel="latitude", title="DBSCAN, 20 km, at least 15 districts")
plt.tight_layout(); plt.show()

# %% anomaly | Six anomaly detectors, ten malignant tumours hidden among benign ones
#: The detectors see all 30 measurements and no labels. The labels are used only to check the ranking, over 30 random draws of the 10 malignant tumours.
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
cancer = load_breast_cancer()
X_bc, malignant = cancer.data, (cancer.target == 0).astype(int)
benign_rows, malignant_rows = np.where(malignant == 0)[0], np.where(malignant == 1)[0]

def scores(Z):
    pca = PCA(5).fit(Z)
    return {"isolation forest": -IsolationForest(n_estimators=300, random_state=0).fit(Z).score_samples(Z),
            "LOF, 20 neighbours": -LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_,
            "distance to 10th neighbour": NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, -1],
            "robust Mahalanobis": MinCovDet(random_state=0).fit(Z).mahalanobis(Z),
            "one-class SVM": -OneClassSVM(nu=0.05, gamma="scale").fit(Z).score_samples(Z),
            "PCA reconstruction error": ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(axis=1)}

results = {}
for seed in range(30):
    rows = np.r_[benign_rows, np.random.default_rng(seed).choice(malignant_rows, 10, replace=False)]
    Z = StandardScaler().fit_transform(np.log1p(X_bc[rows])); truth = malignant[rows]
    for name, s in scores(Z).items():
        results.setdefault(name, []).append((average_precision_score(truth, s), truth[np.argsort(-s)[:10]].sum()))
print(f"{len(benign_rows)} benign + 10 malignant tumours; random order: average precision {10 / 367:.3f}, {10 * 10 / 367:.2f} malignant in a top 10")
print(f"{'detector':<28}{'average precision':>18}{'malignant in top 10':>21}")
for name, r in results.items():
    ap, top = np.array(r).T
    print(f"{name:<28}{ap.mean():>12.3f} ± {ap.std():.3f}{top.mean():>13.1f}  ({top.min():.0f} to {top.max():.0f})")
