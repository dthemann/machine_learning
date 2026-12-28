"""Data for the sections added in December 2026 to units 2, 12, 13 and 14.
u02x: feature engineering on the housing data; u12x: voting and stacking; u13x: a paired comparison of two models over repeated
cross-validation; u14x: split conformal prediction sets on the bank data."""
import sys, time, numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestRegressor, StackingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from util import *
which = sys.argv[1:] or ["02", "12", "13", "14"]; t0 = time.time()
house = pd.read_csv(DATA / "housing.csv"); price = house.pop("median_house_value") / 1000
prep = lambda: make_column_transformer((OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
                                       (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number")))
rmse = lambda m, X, cv: -cross_val_score(make_pipeline(prep(), m), X, price, cv=cv, scoring="neg_root_mean_squared_error")

def km(lat1, lon1, lat2, lon2):                       # great-circle distance in kilometres
    p = np.pi / 180; a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))
def engineer(d, ratios=True, distances=True):
    d = d.copy()
    if ratios:
        d["rooms_per_household"] = d.total_rooms / d.households; d["bedrooms_per_room"] = d.total_bedrooms / d.total_rooms; d["people_per_household"] = d.population / d.households
        for c in ["total_rooms", "total_bedrooms", "population", "households"]: d[c] = np.log(d[c])
    if distances:
        d["km_to_sf"] = km(d.latitude, d.longitude, 37.77, -122.42); d["km_to_la"] = km(d.latitude, d.longitude, 34.05, -118.24)
    return d

if "02" in which:
    cv = KFold(5, shuffle=True, random_state=0); res = []
    for name, X in (("as given", house), ("+ ratios and logs", engineer(house, distances=False)), ("+ distances to two cities", engineer(house))):
        for mname, m in (("linear regression", LinearRegression()), ("gradient boosting", HistGradientBoostingRegressor(random_state=0))):
            s = rmse(m, X, cv); res.append({"features": name, "model": mname, "rmse": float(s.mean()), "sd": float(s.std())})
            print(name, mname, round(s.mean(), 1))
    rng = np.random.default_rng(0); sims = {}
    for n, p in ((200, 10), (200, 100), (200, 1000), (200, 10000), (50, 1000), (1000, 1000)):
        m = [np.abs(np.corrcoef(rng.normal(size=(n, p)).T, rng.normal(size=n))[-1, :-1]).max() for _ in range(40 if p < 10000 else 10)]
        sims[f"{n}x{p}"] = {"n": n, "p": p, "sim": float(np.mean(m)), "rule": float(np.sqrt(2 * np.log(p) / n))}
    print(sims); save("u02x", {"engineer": res, "noise": sims})

if "12" in which:
    Xtr, Xte, ytr, yte = train_test_split(house, price, test_size=0.2, random_state=0)
    base = [("ridge", make_pipeline(prep(), RidgeCV())), ("knn", make_pipeline(prep(), KNeighborsRegressor(10))),
            ("forest", make_pipeline(prep(), RandomForestRegressor(200, min_samples_leaf=2, n_jobs=2, random_state=0))), ("boosting", make_pipeline(prep(), HistGradientBoostingRegressor(random_state=0)))]
    pred = {k: m.fit(Xtr, ytr).predict(Xte) for k, m in base}
    st = StackingRegressor(base, final_estimator=RidgeCV(), cv=5).fit(Xtr, ytr)
    out = {"single": {k: float(root_mean_squared_error(yte, v)) for k, v in pred.items()},
           "avg4": float(root_mean_squared_error(yte, np.mean(list(pred.values()), 0))), "avg2": float(root_mean_squared_error(yte, (pred["forest"] + pred["boosting"]) / 2)),
           "stack": float(root_mean_squared_error(yte, st.predict(Xte))), "weights": dict(zip([b[0] for b in base], st.final_estimator_.coef_.tolist())), "intercept": float(st.final_estimator_.intercept_),
           "rescorr": pd.DataFrame({k: yte - v for k, v in pred.items()}).corr().round(3).to_dict(), "ntest": len(yte)}
    print(out, f"{time.time()-t0:.0f}s"); save("u12x", out)

if "13" in which:
    rk = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    a = rmse(HistGradientBoostingRegressor(random_state=0), house, rk); b = rmse(HistGradientBoostingRegressor(min_samples_leaf=30, random_state=0), house, rk)
    d = b - a; rows = []
    for r in range(1, 11):
        x = d[:5 * r]; J = len(x); m, s = x.mean(), x.std(ddof=1); tq = stats.t.ppf(0.975, J - 1)
        se_n, se_c = s / np.sqrt(J), np.sqrt((1 / J + 0.2 / 0.8) * s ** 2)
        rows.append({"repeats": r, "J": J, "mean": float(m), "sd": float(s), "tq": float(tq), "naive": [float(m - tq * se_n), float(m + tq * se_n)], "corr": [float(m - tq * se_c), float(m + tq * se_c)],
                     "p_naive": float(2 * stats.t.sf(abs(m / se_n), J - 1)), "p_corr": float(2 * stats.t.sf(abs(m / se_c), J - 1))})
    print([(q["repeats"], round(q["mean"], 3), round(q["p_naive"], 4), round(q["p_corr"], 3)) for q in rows])
    save("u13x", {"diff": r_(d) if False else [round(float(v), 4) for v in d], "a": [round(float(v), 3) for v in a], "b": [round(float(v), 3) for v in b], "rows": rows})

if "14" in which:
    bank = pd.read_csv(DATA / "bank_marketing.csv").drop(columns="duration"); y = (bank.pop("subscribed") == "yes").astype(int).to_numpy()
    for c in bank.select_dtypes(exclude="number"): bank[c] = bank[c].astype("category")
    Xtr, Xte, ytr, yte = train_test_split(bank, y, test_size=0.25, stratify=y, random_state=0)
    Xfit, Xcal, yfit, ycal = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=0)
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0).fit(Xfit, yfit)
    pc, pt = m.predict_proba(Xcal)[:, 1], m.predict_proba(Xte)[:, 1]
    s = np.where(ycal == 1, 1 - pc, pc)                                                   # 1 - probability of the true class
    enc = lambda v: [int(round(x * 1e6)) for x in np.sort(v)]                            # six decimals keep every set exactly as in the code cell
    out = {"cal": {"0": enc(s[ycal == 0]), "1": enc(s[ycal == 1])}, "test_p": [int(round(x * 1e6)) for x in pt], "test_y": "".join(map(str, yte)), "ncal": int(len(ycal)), "nfit": int(len(yfit))}
    print("calibration rows", len(ycal), "test rows", len(yte), f"{time.time()-t0:.0f}s"); save("u14x", out)
