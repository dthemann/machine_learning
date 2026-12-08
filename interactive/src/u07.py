# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, KFold

penguins = pd.read_csv("data/penguins.csv").dropna()
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X, y = penguins[features], penguins["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print(X_train.shape, X_test.shape)

# %% grid | Tune k, the weighting and the metric together
#: Scaling sits inside the pipeline, so every fold standardises with its own training rows.
knn = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 11, 15, 25, 51],
        "kneighborsclassifier__weights": ["uniform", "distance"],
        "kneighborsclassifier__p": [1, 2]}                     # 1 = Manhattan, 2 = Euclidean
search = GridSearchCV(knn, grid, cv=5).fit(X_train, y_train)
res = pd.DataFrame(search.cv_results_)
by_k = res[(res["param_kneighborsclassifier__weights"] == "uniform") & (res["param_kneighborsclassifier__p"] == 2)]
print("5-fold accuracy by k (uniform weights, Euclidean):")
print(dict(zip(by_k["param_kneighborsclassifier__n_neighbors"], by_k["mean_test_score"].round(3))))
print("best:", {k.split("__")[1]: v for k, v in search.best_params_.items()},
      " CV accuracy", round(search.best_score_, 3), " test accuracy", round(search.score(X_test, y_test), 3))

# %% noise | Irrelevant features drown the signal
#: Pure-noise columns are appended to the four real measurements. k-NN has no way to learn that they do not matter.
rng = np.random.default_rng(0)
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
for m in (0, 4, 20, 100, 400):
    acc = [cross_val_score(model, np.hstack([X.to_numpy(), rng.normal(size=(len(X), m))]), y, cv=5).mean()
           for _ in range(5)]
    print(f"{m:>3} noise features   5-fold accuracy {np.mean(acc):.3f}")

# %% reg | k-NN for regression: predict the average of the neighbours
esol = pd.read_csv("data/esol.csv")
Xe = esol[["mol_weight", "h_donors", "rings", "rot_bonds", "polar_area", "min_degree"]]
ye = esol["log_sol"]
cv = KFold(5, shuffle=True, random_state=0)
for k, w in ((1, "uniform"), (5, "uniform"), (5, "distance"), (20, "distance")):
    reg = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights=w))
    rmse = -cross_val_score(reg, Xe, ye, cv=cv, scoring="neg_root_mean_squared_error").mean()
    print(f"k={k:<2} weights={w:<8}  5-fold RMSE {rmse:.3f}")

# %% nb1 | Validation curve for k
import matplotlib.pyplot as plt
from sklearn.model_selection import ValidationCurveDisplay
ValidationCurveDisplay.from_estimator(knn, X_train, y_train, param_name="kneighborsclassifier__n_neighbors",
                                      param_range=[1, 2, 3, 5, 7, 11, 15, 25, 51, 101], cv=5)
plt.xscale("log"); plt.show()
