# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV, LassoCV, ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import cross_val_score
from sklearn.metrics import root_mean_squared_error

bike = pd.read_csv("data/bike_day.csv").query("year == 2012")
bike["t"] = (bike["temp_c"] - 15) / 25            # temperature rescaled to roughly -1 .. 1
# a deliberately small training set: the coldest and the hottest day plus 28 random days,
# so that no model has to extrapolate beyond the temperatures it has seen
extremes = [bike["temp_c"].idxmin(), bike["temp_c"].idxmax()]
train = pd.concat([bike.loc[extremes], bike.drop(extremes).sample(28, random_state=6)])
test = bike.drop(train.index)
X_train, y_train = train[["t"]], train["rentals"]
X_test, y_test = test[["t"]], test["rentals"]
print("training days:", len(train), "  test days:", len(test))

# %% degree | More flexibility: polynomial degree from 1 to 15
#: Temperature is expanded into powers t, t^2, ..., standardised, and fitted by ordinary least squares.
def poly(degree, regressor):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False),
                         StandardScaler(), regressor)

for d in (1, 2, 3, 6, 10, 15):
    m = poly(d, LinearRegression()).fit(X_train, y_train)
    print(f"degree {d:>2}   training RMSE {root_mean_squared_error(y_train, m.predict(X_train)):5.0f}"
          f"   test RMSE {root_mean_squared_error(y_test, m.predict(X_test)):6.0f}")

# %% ridge | Keep degree 15, add a penalty on the coefficients
for alpha in (1e-6, 1e-4, 0.01, 0.1, 1, 10):
    m = poly(15, Ridge(alpha=alpha)).fit(X_train, y_train)
    print(f"alpha {alpha:<7g} training RMSE {root_mean_squared_error(y_train, m.predict(X_train)):5.0f}"
          f"   test RMSE {root_mean_squared_error(y_test, m.predict(X_test)):6.0f}"
          f"   largest |coefficient| {np.abs(m[-1].coef_).max():10.0f}")

# %% cvpath | Ridge, lasso and elastic net choose their own penalty by cross-validation
#: The diabetes data again: ten standardised features. Each estimator searches a grid of penalties with internal cross-validation.
data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data, data.target
alphas = np.logspace(-2, 3, 60)
models = {
    "least squares": make_pipeline(StandardScaler(), LinearRegression()),
    "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
    "lasso": make_pipeline(StandardScaler(), LassoCV(cv=10, random_state=0)),
    "elastic net": make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=10, random_state=0)),
}
for name, m in models.items():
    r2 = cross_val_score(m, X, y, cv=10, scoring="r2")
    m.fit(X, y)
    est = m[-1]
    zero = list(X.columns[est.coef_ == 0])
    print(f"{name:<14} 10-fold R2 {r2.mean():.3f}   alpha {getattr(est, 'alpha_', 0):7.3f}"
          f"   coefficients set to zero: {zero if zero else 'none'}")

# %% nb1 | The lasso path
import matplotlib.pyplot as plt
from sklearn.linear_model import lasso_path
Xs = StandardScaler().fit_transform(X)
al, coefs, _ = lasso_path(Xs, y - y.mean())
plt.figure(figsize=(8, 4.5))
for c, name in zip(coefs, X.columns):
    plt.plot(al, c, label=name)
plt.xscale("log"); plt.xlabel("alpha"); plt.ylabel("coefficient"); plt.legend(ncol=2); plt.show()
