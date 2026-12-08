# Runs the cells of src/u18.py (the same code the page shows) and exports their results for the charts.
import os, re, numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from util import *
src = (ROOT / "src" / "u18.py").read_text(); src = src[:src.index("# %% nb1")]
os.chdir(ROOT / "notebooks"); ns = {}; exec(compile(src, "u18", "exec"), ns)
air, train, test, forecasts, scale = ns["air"], ns["train"], ns["test"], ns["forecasts"], ns["scale"]
from statsmodels.tsa.seasonal import seasonal_decompose
dc = seasonal_decompose(air, model="multiplicative", period=12)
nn = lambda a, nd: [None if np.isnan(v) else round(float(v), nd) for v in a]
out = {"air": {"start": [1949, 1], "y": air.values.astype(int).tolist(), "trend": nn(dc.trend.values, 1), "seasonal": r(dc.seasonal.values[:12], 4), "resid": nn(dc.resid.values, 4), "ntrain": len(train),
               "fc": {k: r(np.asarray(v), 1) for k, v in forecasts.items()}, "met": {k: {"mae": round(float(np.abs(v - test.values).mean()), 1), "mape": round(float(np.mean(np.abs(v - test.values) / test.values)), 4), "mase": round(float(np.abs(v - test.values).mean() / scale), 2)} for k, v in forecasts.items()}}}
res, models, rentals, origins, errors = ns["results"], ns["models"], ns["rentals"], ns["origins"], ns["errors"]
out["bike"] = {"start": "2011-01-01", "y": rentals.values.astype(int).tolist(), "temp": r(ns["bike"]["temp_c"].values, 1)}
out["bt"] = {"models": models, "origin": [int((o - rentals.index[0]).days) for o in origins], "fc": {m: [res[res.origin == o][m].round(0).astype(int).tolist() for o in origins] for m in models},
             "mae_h": {m: r(errors[m].groupby(res.h).mean().values, 1) for m in models}, "mae": {m: round(float(errors[m].mean()), 1) for m in models}, "bias": {m: round(float((res[m] - res.actual).mean()), 1) for m in models}}
# shuffled CV against the backtest (same numbers as the code cell)
from sklearn.model_selection import KFold, cross_val_predict
frame, known, weather, boosted = ns["frame"], ns["known"], ns["weather"], ns["boosted"]; same = frame.made.isin(origins); sh = {}
for name, cols in (("boosting", known), ("boosting + weather", known + weather)):
    p = np.exp(cross_val_predict(boosted(), frame[cols], np.log(frame.ratio), cv=KFold(5, shuffle=True, random_state=0))); sh[name] = round(float(np.mean(np.abs(p - frame.ratio)[same] * frame.level[same])), 1)
out["shuffle"] = sh
# MAPE with and without the storm day, RMSE, per-origin MAE
storm = pd.Timestamp("2012-10-29"); day = res.origin + pd.to_timedelta(res.h, unit="D"); ape = errors.div(res.actual, axis=0)
out["mape"] = {m: {"all": round(float(ape[m].mean()), 4), "nostorm": round(float(ape[m][day != storm].mean()), 4)} for m in models}
out["rmse"] = {m: round(float(np.sqrt(((res[m] - res.actual) ** 2).mean())), 1) for m in models}
print("airline", out["air"]["met"]); print("backtest MAE", out["bt"]["mae"], "bias", out["bt"]["bias"]); print("shuffle", sh); print("MAPE", out["mape"]); print("RMSE", out["rmse"])
print("storm rows", int((day == storm).sum()), "actual", res.actual[day == storm].unique(), "acf1", round(float(rentals.autocorr(1)), 3), "acf7", round(float(rentals.autocorr(7)), 3))
print("seasonal factors", out["air"]["seasonal"], "min/max month", int(np.argmin(dc.seasonal.values[:12])) + 1, int(np.argmax(dc.seasonal.values[:12])) + 1)
print("trend first/last", [v for v in out["air"]["trend"] if v is not None][0], [v for v in out["air"]["trend"] if v is not None][-1])
save("u18", out)
