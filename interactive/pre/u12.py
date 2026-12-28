import numpy as np, pandas as pd, time
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error as rmse
import lightgbm as lgb, xgboost as xgb
from util import *
h = pd.read_csv(DATA / "housing.csv"); h["ocean_proximity"] = h.ocean_proximity.astype("category")
X = h.drop(columns="median_house_value"); y = h.median_house_value / 1000
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=0)
iters = np.unique(np.round(np.logspace(0, np.log10(4000), 70)).astype(int)); runs = {}; t0 = time.time()
for leaves in (7, 31, 127):
    for lr in (0.01, 0.03, 0.1, 0.3, 1.0):
        m = HistGradientBoostingRegressor(learning_rate=lr, max_iter=4000, max_leaf_nodes=leaves, categorical_features="from_dtype", early_stopping=False, random_state=0)
        t1 = time.time(); m.fit(Xf, yf); ft = time.time() - t1
        v = np.array([rmse(yv, p) for p in m.staged_predict(Xv)]); tr = np.array([rmse(yf, p) for i, p in enumerate(m.staged_predict(Xf)) if i + 1 in set(iters)])
        b = int(v.argmin()); te = rmse(yte, list(m.staged_predict(Xte))[b])
        runs[f"{lr}|{leaves}"] = {"val": r(v[iters - 1], 2), "train": r(tr, 2), "best": b + 1, "best_val": float(v[b]), "test": float(te), "sec": ft, "val_end": float(v[-1])}
        print(leaves, lr, "best", b + 1, round(v[b], 2), "test", round(te, 2), "end", round(v[-1], 2), f"{time.time()-t0:.0f}s")
num = X.columns.drop("ocean_proximity")
ridge = make_pipeline(ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num), ("c", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"])]), Ridge()).fit(Xtr, ytr)
num2 = X.columns.drop(["ocean_proximity", "total_bedrooms"])
rf = RandomForestRegressor(300, min_samples_leaf=2, n_jobs=2, random_state=0).fit(Xtr[num2], ytr)
gb = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=5000, max_leaf_nodes=31, categorical_features="from_dtype", early_stopping=True, validation_fraction=0.2, n_iter_no_change=50, random_state=0).fit(Xtr, ytr)
lg = lgb.LGBMRegressor(learning_rate=0.05, n_estimators=5000, num_leaves=31, verbose=-1, random_state=0).fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
xg = xgb.XGBRegressor(learning_rate=0.05, n_estimators=5000, max_leaves=31, tree_method="hist", grow_policy="lossguide", enable_categorical=True, early_stopping_rounds=50, random_state=0).fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
comp = [["Ridge regression", rmse(yte, ridge.predict(Xte))], ["Random forest, 300 trees", rmse(yte, rf.predict(Xte[num2]))], ["scikit-learn histogram boosting", rmse(yte, gb.predict(Xte))], ["LightGBM", rmse(yte, lg.predict(Xte))], ["XGBoost", rmse(yte, xg.predict(Xte))]]
print(comp)
save("u12", {"iters": iters.tolist(), "runs": runs, "compare": [[a, float(b)] for a, b in comp]})
