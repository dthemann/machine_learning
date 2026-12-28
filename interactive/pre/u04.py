import numpy as np, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from util import *
# --- bike data shared by units 4, 12, 18
b = pd.read_csv(DATA / "bike_day.csv")
b12 = b.query("year == 2012")
ext = [b12.temp_c.idxmin(), b12.temp_c.idxmax()]
train = pd.concat([b12.loc[ext], b12.drop(ext).sample(28, random_state=6)])
save("bike", {"date": b.date.tolist(), "temp": b.temp_c.tolist(), "hum": b.humidity.tolist(), "wind": b.wind_kmh.tolist(), "rentals": b.rentals.tolist(),
              "year": b.year.tolist(), "month": b.month.tolist(), "weekday": b.weekday.tolist(), "workingday": b.workingday.tolist(), "holiday": b.holiday.tolist(),
              "weather": b.weather.tolist(), "season": b.season.tolist(), "u04_train": train.index.tolist(), "u04_ext": ext})
# reference numbers for the JS QR ridge (same pipeline as the code cell)
t = ((b12[["temp_c"]] - 15) / 25).values; yt = b12.rentals.values
ti = [list(b12.index).index(i) for i in train.index]
ref = {}
grid = np.linspace(t.min(), t.max(), 25).reshape(-1, 1)
for d, a in [(3, 0), (6, 0), (10, 0), (12, 0), (12, 1e-6), (12, 1.0), (15, 1e-4)]:
    m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression() if a == 0 else Ridge(alpha=a)).fit(t[ti], yt[ti])
    ref[f"{d}|{a}"] = m.predict(grid).tolist()
import json; json.dump({"t": t[ti, 0].tolist(), "y": yt[ti].tolist(), "grid": grid[:, 0].tolist(), "ref": ref}, open(ROOT / "test/ref_poly.json", "w"))
# --- ridge and lasso paths on the diabetes data, with 10-fold CV curves
d = load_diabetes(as_frame=True, scaled=False); X = StandardScaler().fit_transform(d.data.values); y = d.target.values
kf = KFold(10, shuffle=True, random_state=0)
out = {"cols": list(d.data.columns)}
for name, Est, alphas in [("ridge", Ridge, np.logspace(-1, 4, 51)), ("lasso", lambda alpha: Lasso(alpha=alpha, max_iter=50000), np.logspace(-1.5, 1.7, 51))]:
    coefs, mse = [], []
    for a in alphas:
        coefs.append(Est(alpha=a).fit(X, y).coef_)
        f = []
        for tr, te in kf.split(X):
            sc = StandardScaler().fit(d.data.values[tr]); m = Est(alpha=a).fit(sc.transform(d.data.values[tr]), y[tr])
            f.append(np.mean((y[te] - m.predict(sc.transform(d.data.values[te]))) ** 2))
        mse.append(f)
    mse = np.array(mse); mean = mse.mean(1); se = mse.std(1, ddof=1) / np.sqrt(10); best = int(mean.argmin())
    one_se = int(np.max(np.where(mean <= mean[best] + se[best])[0]))
    out[name] = {"alpha": r(alphas, 5), "coef": r(np.array(coefs), 3), "mse": r(mean, 1), "se": r(se, 1), "best": best, "one_se": one_se}
    print(name, "best alpha", alphas[best], "rmse", mean[best] ** .5, "| 1-SE alpha", alphas[one_se], "nonzero", int((np.array(coefs)[one_se] != 0).sum()), "| nonzero at best", int((np.array(coefs)[best] != 0).sum()))
save("u04", out)
