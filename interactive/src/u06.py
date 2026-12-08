# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (KFold, RepeatedKFold, StratifiedKFold, TimeSeriesSplit,
                                     cross_val_score, learning_curve, train_test_split)
from sklearn.metrics import root_mean_squared_error

esol = pd.read_csv("data/esol.csv")
features = ["mol_weight", "h_donors", "rings", "rot_bonds", "polar_area", "min_degree"]
X, y = esol[features], esol["log_sol"]          # log10 of solubility in mol per litre
ridge = make_pipeline(StandardScaler(), Ridge())
forest = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
print(X.shape, " target range:", y.min(), "to", y.max())
print("RMSE of Delaney's published equation on these molecules:",
      round(root_mean_squared_error(y, esol["delaney_pred"]), 3))

# %% kfold | Five folds, then the same five folds ten times over
#: One 5-fold run gives five scores. Repeating it with different shuffles shows how much the average itself moves.
rmse = lambda model, cv: -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
once = rmse(forest, KFold(5, shuffle=True, random_state=0))
print("forest, folds of one run:", once.round(3), " mean", once.mean().round(3))

many = rmse(forest, RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)).reshape(10, 5).mean(axis=1)
print("means of ten repeated runs:", many.round(3))
print(f"spread between runs: {many.min():.3f} to {many.max():.3f}")
print("ridge, 5-fold mean:", rmse(ridge, KFold(5, shuffle=True, random_state=0)).mean().round(3))

# %% order | The split has to match how the model will be used
#: The bank-marketing file is sorted by date and the success rate changed during the campaign. Three split designs give three very different answers.
bank = pd.read_csv("data/bank_marketing.csv").drop(columns="duration")
yb = (bank.pop("subscribed") == "yes").astype(int)
for c in bank.select_dtypes(exclude="number"):
    bank[c] = bank[c].astype("category")
gbm = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
print("share of positives in each fifth of the file:",
      [round(float(part.mean()), 3) for part in np.array_split(yb, 5)])
for name, cv in (("5-fold, file order", KFold(5)),
                 ("5-fold, shuffled", StratifiedKFold(5, shuffle=True, random_state=0)),
                 ("train on past, test on future", TimeSeriesSplit(5))):
    auc = cross_val_score(gbm, bank, yb, cv=cv, scoring="roc_auc")
    print(f"{name:<30} ROC AUC per fold {auc.round(2)}  mean {auc.mean():.3f}")

# %% curve | Learning curves: would more data help?
sizes = [50, 100, 200, 400, 800]
for name, model in (("ridge", ridge), ("forest", forest)):
    n, train, valid = learning_curve(model, X, y, train_sizes=sizes, cv=KFold(5, shuffle=True, random_state=0),
                                     scoring="neg_root_mean_squared_error")
    print(name)
    for k in range(len(n)):
        print(f"  {n[k]:>4} molecules   training RMSE {-train[k].mean():.3f}   validation RMSE {-valid[k].mean():.3f}")

# %% boot | An interval for a test score, and for the difference between two models
#: Resample the test molecules with replacement. For the comparison, both models are scored on the same resample each time (a paired bootstrap).
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
err_f = (y_test - forest.fit(X_train, y_train).predict(X_test)).to_numpy() ** 2
err_r = (y_test - ridge.fit(X_train, y_train).predict(X_test)).to_numpy() ** 2
rng = np.random.default_rng(0)
idx = rng.integers(0, len(y_test), size=(5000, len(y_test)))
boot_f, boot_r = np.sqrt(err_f[idx].mean(axis=1)), np.sqrt(err_r[idx].mean(axis=1))
print(f"forest test RMSE {np.sqrt(err_f.mean()):.3f}, 95% interval {np.percentile(boot_f, 2.5):.3f} to {np.percentile(boot_f, 97.5):.3f}")
print(f"ridge  test RMSE {np.sqrt(err_r.mean()):.3f}, 95% interval {np.percentile(boot_r, 2.5):.3f} to {np.percentile(boot_r, 97.5):.3f}")
diff = boot_r - boot_f
print(f"ridge minus forest: {np.percentile(diff, 2.5):.3f} to {np.percentile(diff, 97.5):.3f}"
      f"   forest better in {100 * (diff > 0).mean():.1f}% of resamples")

# %% nb1 | Plot the learning curves
import matplotlib.pyplot as plt
from sklearn.model_selection import LearningCurveDisplay
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, (name, model) in zip(ax, (("ridge", ridge), ("forest", forest))):
    LearningCurveDisplay.from_estimator(model, X, y, train_sizes=sizes, cv=5, negate_score=True,
                                        scoring="neg_root_mean_squared_error", ax=a)
    a.set_title(name)
plt.show()
