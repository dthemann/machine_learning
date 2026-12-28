import numpy as np, pandas as pd, lightgbm as lgb, shap
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error as rmse
from util import *
h = pd.read_csv(DATA / "housing.csv"); h["ocean_proximity"] = h.ocean_proximity.astype("category")
X, y = h.drop(columns="median_house_value"), h.median_house_value / 1000
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
m = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=1000, categorical_features="from_dtype", random_state=0).fit(Xtr, ytr)
rng = np.random.default_rng(0); base = rmse(yte, m.predict(Xte))
def rise(cols, reps=10):
    o = []
    for _ in range(reps):
        s = Xte.copy(); s[cols] = s[cols].to_numpy()[rng.permutation(len(s))]; o.append(rmse(yte, m.predict(s)) - base)
    return float(np.mean(o)), float(np.std(o))
perm = [{"label": c.replace("_", " "), "v": rise([c])[0], "group": False} for c in X.columns]
perm += [{"label": "longitude + latitude together", "v": rise(["longitude", "latitude"])[0], "group": True},
         {"label": "rooms, bedrooms, households, population together", "v": rise(["total_rooms", "total_bedrooms", "households", "population"])[0], "group": True}]
out = {"perm": perm, "base_rmse": float(base)}
# partial dependence with ICE curves
S = Xte.sample(40, random_state=1); pdp = {}
for f, lab in [("median_income", "median income, 10,000 dollars"), ("housing_median_age", "median age of the houses, years"), ("latitude", "latitude, degrees north"), ("longitude", "longitude, degrees"), ("population", "population of the district"), ("total_rooms", "total rooms in the district")]:
    full = partial_dependence(m, Xte, [f], grid_resolution=25, kind="average", method="brute"); grid = full["grid_values"][0]   # the default fast method returns a wrong curve for this model, see the unit text
    ice = np.array([[m.predict(S.assign(**{f: v}))] for v in grid])[:, 0, :].T   # rows x grid
    pdp[f] = {"label": lab, "grid": r(grid, 3), "avg": r(full["average"][0], 1), "ice": r(ice, 1), "x": r(S[f].values, 3), "dec": r(np.quantile(Xte[f], np.linspace(0.1, 0.9, 9)), 3)}
out["pdp"] = pdp; out["inland"] = (S.ocean_proximity == "INLAND").astype(int).tolist()
# two-dimensional partial dependence of location, masked where no district exists
lon = -125 + np.arange(33) / 3; lat = 32 + 1 / 3 + np.arange(30) / 3; R = Xte.sample(300, random_state=2); Z = np.full((30, 33), np.nan)
cnt = np.histogram2d(X.latitude, X.longitude, bins=[np.append(lat - 1 / 6, lat[-1] + 1 / 6), np.append(lon - 1 / 6, lon[-1] + 1 / 6)])[0]
for i, la in enumerate(lat):
    for j, lo in enumerate(lon):
        if cnt[i, j] > 0: Z[i, j] = m.predict(R.assign(latitude=la, longitude=lo)).mean()
out["geo"] = {"lon": r(lon, 2), "lat": r(lat, 2), "z": [[None if np.isnan(v) else round(float(v), 1) for v in row] for row in Z], "filled": int((cnt > 0).sum())}
# SHAP on the churn model
ch = pd.read_csv(DATA / "telco_churn.csv").drop(columns="customerID"); ch["TotalCharges"] = pd.to_numeric(ch.TotalCharges, errors="coerce").fillna(0)
yc = (ch.pop("Churn") == "Yes").astype(int); tc = ch.select_dtypes(exclude="number").columns; enc = OrdinalEncoder().fit(ch[tc]); Xc = ch.copy(); Xc[tc] = enc.transform(ch[tc])
Xa, Xb, ya, yb = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=30, verbose=-1, random_state=0).fit(Xa, ya)
ex = shap.TreeExplainer(clf); sv = ex.shap_values(Xb); sv = sv[1] if isinstance(sv, list) else sv; bv = float(np.ravel(ex.expected_value)[-1])
p = clf.predict_proba(Xb)[:, 1]; order = np.argsort(p); pick = order[np.linspace(0, len(order) - 1, 40).astype(int)]
rawrows = ch.loc[Xb.index[pick]]
out["shap"] = {"cols": list(Xc.columns), "base": bv, "values": r(sv[pick], 3), "raw": [[(v if isinstance(v, str) else float(v)) for v in row] for row in rawrows.values.tolist()], "p": r(p[pick], 4), "churned": yb.values[pick].tolist(),
               "global": r(np.abs(sv).mean(0), 4)}
k = np.random.default_rng(3).choice(len(Xb), 600, replace=False); j = list(Xc.columns).index("tenure")
out["dep"] = {"tenure": Xb.tenure.values[k].tolist(), "shap": r(sv[k, j], 3), "contract": ch.loc[Xb.index[k], "Contract"].tolist()}
save("u15", out)
print({d["label"]: round(d["v"], 1) for d in perm}); print("geo cells with data", out["geo"]["filled"])
