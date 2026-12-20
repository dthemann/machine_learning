# %% setup | Imports, data and a search space
#: A 4,000-row sample keeps every search in this notebook under a minute. The space uses log scales for the settings whose effect is multiplicative.
import time
import numpy as np, pandas as pd
from scipy.stats import loguniform, randint
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (activates HalvingRandomSearchCV)
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import (train_test_split, KFold, cross_val_score,
                                     GridSearchCV, RandomizedSearchCV, HalvingRandomSearchCV)
from sklearn.metrics import root_mean_squared_error

housing = pd.read_csv("data/housing.csv")
housing["ocean_proximity"] = housing["ocean_proximity"].astype("category")
X, y = housing.drop(columns="median_house_value"), housing["median_house_value"] / 1000
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_small, y_small = X_train.iloc[:4000], y_train.iloc[:4000]

def model(**params):
    return HistGradientBoostingRegressor(categorical_features="from_dtype", early_stopping=False,
                                         max_iter=200, random_state=0, **params)

cv = KFold(3, shuffle=True, random_state=0)
scoring = "neg_root_mean_squared_error"
space = {"learning_rate": loguniform(0.01, 1), "max_leaf_nodes": randint(4, 129),
         "min_samples_leaf": randint(5, 101), "l2_regularization": loguniform(1e-3, 10)}
test_rmse = lambda search: root_mean_squared_error(y_test, search.predict(X_test))
baseline = -cross_val_score(model(), X_small, y_small, cv=cv, scoring=scoring).mean()
print(f"default settings: CV RMSE {baseline:.2f}")

# %% grid | Grid search: three values for each of four settings
t0 = time.time()
grid = GridSearchCV(model(), {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [8, 31, 127],
                              "min_samples_leaf": [5, 20, 80], "l2_regularization": [0.001, 0.1, 10]},
                    cv=cv, scoring=scoring, n_jobs=-1).fit(X_small, y_small)
print(f"81 configurations, {time.time() - t0:.0f} s   best CV RMSE {-grid.best_score_:.2f}   test RMSE {test_rmse(grid):.2f}")
print("best:", grid.best_params_)

# %% random | Random search with the same budget
#: Every one of the 81 trials uses a new value of every setting, so each setting is explored at 81 values instead of 3.
t0 = time.time()
rand = RandomizedSearchCV(model(), space, n_iter=81, cv=cv, scoring=scoring, random_state=0, n_jobs=-1).fit(X_small, y_small)
print(f"81 configurations, {time.time() - t0:.0f} s   best CV RMSE {-rand.best_score_:.2f}   test RMSE {test_rmse(rand):.2f}")
print("best:", {k: round(v, 4) for k, v in rand.best_params_.items()})

# %% halving | Successive halving: many candidates on a small budget, few on the full one
#: The budget here is the number of trees. 81 candidates get 8 trees; the best third moves on with three times as many, and so on.
t0 = time.time()
halving = HalvingRandomSearchCV(model(), space, n_candidates=81, factor=3, resource="max_iter", min_resources=8,
                                max_resources=216, cv=cv, scoring=scoring, random_state=0, n_jobs=-1).fit(X_small, y_small)
spent = sum(n * r for n, r in zip(halving.n_candidates_, halving.n_resources_))
print("candidates per round:", halving.n_candidates_, "  trees per candidate:", halving.n_resources_)
print(f"trees fitted per fold: {spent:,} instead of {81 * 216:,}   ({time.time() - t0:.0f} s)")
print(f"best CV RMSE {-halving.best_score_:.2f}   test RMSE {test_rmse(halving):.2f}")

# %% optuna | Bayesian optimisation with Optuna's TPE sampler
#: Each trial is proposed using the results of all earlier trials. The study also estimates which settings mattered.
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 1, log=True),
              "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 128, log=True),
              "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
              "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True)}
    return -cross_val_score(model(**params), X_small, y_small, cv=cv, scoring=scoring).mean()

t0 = time.time()
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=81)
print(f"81 trials, {time.time() - t0:.0f} s   best CV RMSE {study.best_value:.2f}   found at trial {study.best_trial.number + 1}")
print("best:", {k: round(v, 4) for k, v in study.best_params.items()})
print("importance of each setting:", {k: round(v, 2) for k, v in optuna.importance.get_param_importances(study).items()})
best = model(**study.best_params).fit(X_small, y_small)
print(f"test RMSE {root_mean_squared_error(y_test, best.predict(X_test)):.2f}")

# %% nested | The winner's score is optimistic: nested cross-validation
#: The inner search picks settings; the outer folds score the whole procedure on rows the search never touched.
inner = RandomizedSearchCV(model(), space, n_iter=20, cv=cv, scoring=scoring, random_state=0, n_jobs=-1)
outer = -cross_val_score(inner, X_small, y_small, cv=KFold(3, shuffle=True, random_state=1), scoring=scoring)
inner.fit(X_small, y_small)
print(f"best inner CV RMSE, as reported by the search: {-inner.best_score_:.2f}")
print(f"outer-fold RMSE of the tuned procedure:        {outer.mean():.2f}   (folds: {outer.round(2)})")
print(f"test RMSE of the tuned model:                  {test_rmse(inner):.2f}")

# %% paired | Is the winner really better? A paired comparison with a corrected test
#: Ten repeats of 5-fold cross-validation on all training districts, the same folds for both models: default settings against min_samples_leaf=30.
from scipy import stats
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedKFold
prepare = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
                                  (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number")))
folds = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
rmse = lambda m: -cross_val_score(make_pipeline(prepare, m), X, y, cv=folds, scoring=scoring)
d = rmse(HistGradientBoostingRegressor(min_samples_leaf=30, random_state=0)) - rmse(HistGradientBoostingRegressor(random_state=0))
for repeats in (1, 3, 10):
    x = d[: 5 * repeats]; J = len(x); mean, s = x.mean(), x.std(ddof=1)
    t_naive = mean / (s / np.sqrt(J))                                   # treats the folds as independent
    t_corr = mean / np.sqrt((1 / J + 0.2 / 0.8) * s ** 2)              # Nadeau and Bengio: test share / training share = 0.2 / 0.8
    print(f"{repeats:>2} repeats, {J:>2} differences: mean {mean:+.3f}   naive p {2 * stats.t.sf(abs(t_naive), J - 1):.4f}"
          f"   corrected p {2 * stats.t.sf(abs(t_corr), J - 1):.3f}")

# %% nb1 | Optuna's view of the search
import matplotlib.pyplot as plt
vals = [t.value for t in study.trials]
plt.figure(figsize=(8, 3.5))
plt.plot(vals, ".", label="trial"); plt.plot(np.minimum.accumulate(vals), label="best so far")
plt.xlabel("trial"); plt.ylabel("CV RMSE"); plt.ylim(min(vals) - 1, np.percentile(vals, 90)); plt.legend(); plt.show()
