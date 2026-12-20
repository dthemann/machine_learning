# %% setup | Imports and data
import time
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

housing = pd.read_csv("data/housing.csv")
housing["ocean_proximity"] = housing["ocean_proximity"].astype("category")
X = housing.drop(columns="median_house_value")
y = housing["median_house_value"] / 1000          # thousand dollars
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)
print("fit:", len(X_fit), " validation:", len(X_val), " test:", len(X_test))

# %% scratch | Gradient boosting in ten lines
#: Start from the mean. Each small tree is fitted to the current residuals and added with a small weight. scikit-learn's implementation gives the same numbers.
num = X.columns.drop(["ocean_proximity", "total_bedrooms"])      # plain trees need complete numeric columns
rate, trees = 0.1, []
pred_fit = np.full(len(y_fit), y_fit.mean())
pred_val = np.full(len(y_val), y_fit.mean())
for m in range(200):
    residual = y_fit - pred_fit                                   # what is still unexplained
    tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_fit[num], residual)
    pred_fit += rate * tree.predict(X_fit[num])
    pred_val += rate * tree.predict(X_val[num])
    trees.append(tree)
    if m + 1 in (1, 10, 50, 200):
        print(f"after {m + 1:>3} trees   validation RMSE {root_mean_squared_error(y_val, pred_val):6.1f}")

ref = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0).fit(X_fit[num], y_fit)
print(f"scikit-learn, same settings:   {root_mean_squared_error(y_val, ref.predict(X_val[num])):6.1f}")

# %% early | Histogram boosting with early stopping
#: A low learning rate, a generous limit on the number of trees, and a validation set that says when to stop. Missing values and the category column are handled natively.
gbm = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=5000, max_leaf_nodes=31,
                                    categorical_features="from_dtype", early_stopping=True,
                                    validation_fraction=0.2, n_iter_no_change=50, random_state=0)
t0 = time.time(); gbm.fit(X_train, y_train); seconds = time.time() - t0
print(f"stopped after {gbm.n_iter_} trees ({seconds:.1f} s)   test RMSE {root_mean_squared_error(y_test, gbm.predict(X_test)):.1f}")

# %% libs | The same model in LightGBM and XGBoost
#: Different libraries, the same algorithm and nearly the same settings under different names.
import lightgbm as lgb, xgboost as xgb, warnings
warnings.filterwarnings("ignore", message=".*eval_set.*")      # LightGBM 4.7 announces a new name for this argument; eval_set still works
lg = lgb.LGBMRegressor(learning_rate=0.05, n_estimators=5000, num_leaves=31, verbose=-1, random_state=0)
lg.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
print(f"LightGBM  stopped after {lg.best_iteration_:>4} trees   test RMSE {root_mean_squared_error(y_test, lg.predict(X_test)):.1f}")

xg = xgb.XGBRegressor(learning_rate=0.05, n_estimators=5000, max_leaves=31, tree_method="hist", grow_policy="lossguide",
                      enable_categorical=True, early_stopping_rounds=50, random_state=0)
xg.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print(f"XGBoost   stopped after {xg.best_iteration + 1:>4} trees   test RMSE {root_mean_squared_error(y_test, xg.predict(X_test)):.1f}")

# %% compare | Against a random forest and a linear model
#: Unit 2 measured a ridge regression at an RMSE of about 69 on these data.
t0 = time.time()
forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0)
Xn_train, Xn_test = X_train[num], X_test[num]
forest.fit(Xn_train, y_train)
print(f"random forest, 300 trees ({time.time() - t0:.1f} s)   test RMSE {root_mean_squared_error(y_test, forest.predict(Xn_test)):.1f}")
print(f"histogram boosting, {gbm.n_iter_} trees ({seconds:.1f} s)   test RMSE {root_mean_squared_error(y_test, gbm.predict(X_test)):.1f}")

# %% stack | Averaging and stacking four different models
#: The stacking model learns its weights from out-of-fold predictions, so it never sees a prediction made for a row that the base model was trained on.
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import StackingRegressor
prepare = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
                                  (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number")))
members = [("ridge", make_pipeline(prepare, RidgeCV())), ("k-NN", make_pipeline(prepare, KNeighborsRegressor(10))),
           ("forest", make_pipeline(prepare, RandomForestRegressor(200, min_samples_leaf=2, n_jobs=2, random_state=0))),
           ("boosting", make_pipeline(prepare, HistGradientBoostingRegressor(random_state=0)))]
pred = {name: m.fit(X_train, y_train).predict(X_test) for name, m in members}
for name, p in pred.items():
    print(f"{name:<28} test RMSE {root_mean_squared_error(y_test, p):5.1f}")
print(f"{'average of all four':<28} test RMSE {root_mean_squared_error(y_test, np.mean(list(pred.values()), axis=0)):5.1f}")
print(f"{'average of forest, boosting':<28} test RMSE {root_mean_squared_error(y_test, (pred['forest'] + pred['boosting']) / 2):5.1f}")
stack = StackingRegressor(members, final_estimator=RidgeCV(), cv=5).fit(X_train, y_train)
print(f"{'stacking':<28} test RMSE {root_mean_squared_error(y_test, stack.predict(X_test)):5.1f}")
print("weights:", {name: round(float(w), 3) for name, w in zip(pred, stack.final_estimator_.coef_)}, " intercept:", round(float(stack.final_estimator_.intercept_), 2))
print("correlation of the errors, forest and boosting:", round(np.corrcoef(y_test - pred["forest"], y_test - pred["boosting"])[0, 1], 3))

# %% nb1 | Validation error while boosting
import matplotlib.pyplot as plt
val_rmse = [root_mean_squared_error(y_val, p) for p in ref.staged_predict(X_val[num])]
fit_rmse = [root_mean_squared_error(y_fit, p) for p in ref.staged_predict(X_fit[num])]
plt.plot(fit_rmse, label="fit"); plt.plot(val_rmse, label="validation")
plt.xlabel("trees"); plt.ylabel("RMSE, thousand dollars"); plt.legend(); plt.show()
