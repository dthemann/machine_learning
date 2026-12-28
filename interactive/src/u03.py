# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
                             median_absolute_error)

data = load_diabetes(as_frame=True, scaled=False)   # raw units, not the pre-scaled version
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print(X.shape, " target: disease progression after one year,", int(y.min()), "to", int(y.max()))
print(X[["age", "bmi", "bp", "s5"]].describe().loc[["mean", "std", "min", "max"]].round(1))

# %% one | One feature: progression against body-mass index
one = LinearRegression().fit(X_train[["bmi"]], y_train)
print(f"progression = {one.intercept_:.1f} + {one.coef_[0]:.2f} x BMI")
print("prediction at BMI 25 and 35:", one.predict(pd.DataFrame({"bmi": [25, 35]})).round(0))

# %% full | All ten features, standardised so the coefficients are comparable
#: After standardising, each coefficient is the change in the target per one standard deviation of that feature, holding the others fixed.
full = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
coef = pd.Series(full[-1].coef_, index=X.columns)
print(coef.sort_values(key=abs, ascending=False).round(1).to_string())
print("correlation of s1 and s2:", round(X_train["s1"].corr(X_train["s2"]), 2))

# %% metrics | Four metrics for three models on the test patients
#: The baseline predicts the training mean for everyone. R2 measures the improvement over exactly this baseline.
def report(name, model, cols, y_true=y_test):
    pred = model.predict(X_test[cols])
    print(f"{name:<18} MAE {mean_absolute_error(y_true, pred):5.1f}   "
          f"RMSE {root_mean_squared_error(y_true, pred):5.1f}   "
          f"median AE {median_absolute_error(y_true, pred):5.1f}   "
          f"R2 {r2_score(y_true, pred):6.3f}")

mean_model = DummyRegressor().fit(X_train, y_train)
report("mean baseline", mean_model, list(X.columns))
report("BMI only", one, ["bmi"])
report("all ten features", full, list(X.columns))

# %% outlier | One wrong value in the test data
#: A single recording error of +300 on one of the 89 test patients. RMSE squares it; MAE and the median barely notice.
y_bad = y_test.copy()
y_bad.iloc[0] += 300
report("clean test data", full, list(X.columns))
report("one bad value", full, list(X.columns), y_bad)

# %% cv | Cross-validated score instead of a single split
r2 = cross_val_score(full, X, y, cv=10, scoring="r2")
mae = -cross_val_score(full, X, y, cv=10, scoring="neg_mean_absolute_error")
print(f"10-fold R2  {r2.mean():.3f} (lowest fold {r2.min():.3f}, highest {r2.max():.3f})")
print(f"10-fold MAE {mae.mean():.1f} +/- {mae.std():.1f}")

# %% nb1 | Predicted against actual, and the residuals
import matplotlib.pyplot as plt
from sklearn.metrics import PredictionErrorDisplay
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
PredictionErrorDisplay.from_estimator(full, X_test, y_test, kind="actual_vs_predicted", ax=ax[0])
PredictionErrorDisplay.from_estimator(full, X_test, y_test, kind="residual_vs_predicted", ax=ax[1])
plt.show()
