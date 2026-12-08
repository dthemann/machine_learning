# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.25, stratify=digits.target, random_state=0)
print(f"digits: {X_train.shape[0]} training and {X_test.shape[0]} test images, {X_train.shape[1]} pixels each, values 0 to 16")

# %% pca | PCA on the digits: explained variance and reconstruction
pca = PCA().fit(X_train)                                  # pixels share one unit, so no standardising
cumulative = np.cumsum(pca.explained_variance_ratio_)
print("variance explained by components 1 and 2:", np.round(pca.explained_variance_ratio_[:2], 3))
print("components needed for 80 / 90 / 95 / 99% of the variance:", [int(np.searchsorted(cumulative, share) + 1) for share in (0.80, 0.90, 0.95, 0.99)])
centred = X_test - pca.mean_
for k in (2, 5, 10, 20, 40, 64):
    V = pca.components_[:k]
    rebuilt = pca.mean_ + centred @ V.T @ V              # project onto k components and back
    print(f"k = {k:2d}   variance kept {cumulative[k - 1]:.3f}   test reconstruction RMSE {np.sqrt(np.mean((X_test - rebuilt) ** 2)):.2f} grey levels")

# %% knn | How many components does a classifier need?
#: The PCA sits inside the pipeline, so each cross-validation fold fits its own components on its training part.
full = cross_val_score(KNeighborsClassifier(5), X_train, y_train, cv=5).mean()
print(f"5-nearest neighbours on all 64 pixels: accuracy {full:.3f}")
for k in (2, 3, 5, 10, 15, 20, 30, 40):
    score = cross_val_score(make_pipeline(PCA(k), KNeighborsClassifier(5)), X_train, y_train, cv=5).mean()
    print(f"on the first {k:2d} components:            accuracy {score:.3f}")

# %% loadings | What a component means: loadings on the breast-cancer data
cancer = load_breast_cancer()
Xc = StandardScaler().fit_transform(cancer.data)          # 30 features in different units: standardise first
pca_c = PCA(2).fit(Xc)
print("variance explained:", np.round(pca_c.explained_variance_ratio_, 3), "  without standardising:", np.round(PCA(2).fit(cancer.data).explained_variance_ratio_, 3))
loadings = pd.DataFrame(pca_c.components_.T, index=cancer.feature_names, columns=["PC1", "PC2"])
print("largest PC1 loadings:", loadings["PC1"].abs().sort_values(ascending=False).head(4).index.tolist(), "  all 30 positive:", bool((loadings["PC1"] > 0).all()))
print(loadings.reindex(loadings["PC2"].abs().sort_values(ascending=False).index).head(6).round(2).to_string())

# %% embed | t-SNE and UMAP: neighbours kept, distances given up
#: Trustworthiness: how far the 10 nearest neighbours of each point on the map are also near in the 64 pixel dimensions (1 is perfect). The maps are fitted on all images, so the accuracy describes how well the classes separate on the picture. It is not a test score.
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import StratifiedKFold
import umap
X = digits.data
maps = {
    "PCA, 2 components": PCA(2).fit_transform(X),
    "t-SNE, perplexity 30": TSNE(perplexity=30, init="pca", random_state=0).fit_transform(X),
    "UMAP, 15 neighbours": umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1, compatibility_layout=False).fit_transform(X),   # the layout that umap-learn 0.6 announces as its future default
}
folds = StratifiedKFold(5, shuffle=True, random_state=0)
for name, Z in maps.items():
    acc = cross_val_score(KNeighborsClassifier(5), Z, digits.target, cv=folds).mean()
    print(f"{name:22s} trustworthiness {trustworthiness(X, Z, n_neighbors=10):.3f}   5-NN accuracy on the 2-D map {acc:.3f}")
print(f"for comparison: 5-NN accuracy in the 64 original dimensions {cross_val_score(KNeighborsClassifier(5), X, digits.target, cv=folds).mean():.3f}")

# %% nb1 | Plots: scree, components as images and the three maps
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(range(1, 65), cumulative, marker=".")
axes[0].set(xlabel="number of components", ylabel="cumulative share of variance", title="Digits: explained variance")
axes[1].imshow(np.hstack([component.reshape(8, 8) for component in pca.components_[:8]]), cmap="RdBu_r")
axes[1].set(title="The first eight components as images"); axes[1].axis("off")
plt.show()
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, Z) in zip(axes, maps.items()):
    ax.scatter(Z[:, 0], Z[:, 1], c=digits.target, cmap="tab10", s=6); ax.set(title=name, xticks=[], yticks=[])
plt.show()
