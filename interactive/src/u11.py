# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, BaggingRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score

esol = pd.read_csv("data/esol.csv")
features = ["mol_weight", "h_donors", "rings", "rot_bonds", "polar_area", "min_degree"]
X, y = esol[features], esol["log_sol"]
cv = KFold(5, shuffle=True, random_state=0)
rmse = lambda m, X=X: -cross_val_score(m, X, y, cv=cv, scoring="neg_root_mean_squared_error").mean()
print(X.shape)

# %% bag | From one tree to bagged trees to a random forest
#: Bagging averages trees grown on bootstrap samples. A random forest also restricts each split to a random subset of the features.
print(f"one deep tree                         5-fold RMSE {rmse(DecisionTreeRegressor(random_state=0)):.3f}")
print(f"300 bagged trees (all features)       5-fold RMSE {rmse(BaggingRegressor(DecisionTreeRegressor(), n_estimators=300, random_state=0, n_jobs=-1)):.3f}")
for mf in (1.0, 0.5, 1 / 3):
    forest = RandomForestRegressor(n_estimators=300, max_features=mf, random_state=0, n_jobs=-1)
    print(f"random forest, max_features={mf:.2f}       5-fold RMSE {rmse(forest):.3f}")

# %% oob | Out-of-bag error: validation without a validation set
#: Each tree never sees about 37% of the rows. Predicting every row only with the trees that did not see it gives an honest error estimate for free.
forest = RandomForestRegressor(n_estimators=25, max_features=0.5, oob_score=True, warm_start=True, random_state=0, n_jobs=-1)
for n in (25, 50, 100, 200, 400, 800):
    forest.set_params(n_estimators=n).fit(X, y)
    oob = np.sqrt(np.mean((y - forest.oob_prediction_) ** 2))
    print(f"{n:>4} trees   out-of-bag RMSE {oob:.3f}")
print("5-fold RMSE of the same settings, for comparison:",
      round(rmse(RandomForestRegressor(n_estimators=800, max_features=0.5, random_state=0, n_jobs=-1)), 3))

# %% leaf | The main regularisation setting: minimum leaf size
for leaf in (1, 3, 10, 30):
    forest = RandomForestRegressor(n_estimators=300, max_features=0.5, min_samples_leaf=leaf, random_state=0, n_jobs=-1)
    print(f"min_samples_leaf {leaf:>2}   5-fold RMSE {rmse(forest):.3f}")

# %% imp | Two ways to rank features, and a trap
#: Two columns of pure noise are added to the churn data. Impurity-based importance, computed on the training rows, rewards the numeric noise column; permutation importance on test rows does not.
churn = pd.read_csv("data/telco_churn.csv").drop(columns="customerID")
churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"], errors="coerce").fillna(0)
yc = (churn.pop("Churn") == "Yes").astype(int)
rng = np.random.default_rng(0)
churn["noise_number"] = rng.normal(size=len(churn))
churn["noise_category"] = rng.choice(["a", "b", "c"], size=len(churn))
cat = churn.select_dtypes(exclude="number").columns
churn[cat] = OrdinalEncoder().fit_transform(churn[cat])
Xc_train, Xc_test, yc_train, yc_test = train_test_split(churn, yc, test_size=0.25, stratify=yc, random_state=0)
clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(Xc_train, yc_train)
mdi = pd.Series(clf.feature_importances_, index=churn.columns)
perm = pd.Series(permutation_importance(clf, Xc_test, yc_test, scoring="roc_auc", n_repeats=10, random_state=0).importances_mean, index=churn.columns)
table = pd.DataFrame({"impurity-based": mdi, "rank": mdi.rank(ascending=False).astype(int),
                      "permutation (test AUC drop)": perm, "rank ": perm.rank(ascending=False).astype(int)})
print(table.sort_values("impurity-based", ascending=False).head(7).round(3).to_string())
print("test AUC:", round(roc_auc_score(yc_test, clf.predict_proba(Xc_test)[:, 1]), 3))

# %% nb1 | Out-of-bag error against the number of trees
import matplotlib.pyplot as plt
ns = [25, 50, 100, 200, 400, 800]
errs = []
f = RandomForestRegressor(n_estimators=25, max_features=0.5, oob_score=True, warm_start=True, random_state=1, n_jobs=-1)
for n in ns:
    f.set_params(n_estimators=n).fit(X, y); errs.append(np.sqrt(np.mean((y - f.oob_prediction_) ** 2)))
plt.semilogx(ns, errs, marker="o"); plt.xlabel("trees"); plt.ylabel("out-of-bag RMSE"); plt.show()
