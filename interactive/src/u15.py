# %% setup | Imports, data and two fitted models
#: A boosted regressor for house values and a boosted classifier for churn. Everything in this unit explains these two fitted models.
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, roc_auc_score

housing = pd.read_csv("data/housing.csv")
housing["ocean_proximity"] = housing["ocean_proximity"].astype("category")
Xh, yh = housing.drop(columns="median_house_value"), housing["median_house_value"] / 1000
Xh_train, Xh_test, yh_train, yh_test = train_test_split(Xh, yh, test_size=0.2, random_state=0)
house = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=1000, categorical_features="from_dtype", random_state=0).fit(Xh_train, yh_train)

churn = pd.read_csv("data/telco_churn.csv").drop(columns="customerID")
churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"], errors="coerce").fillna(0)
yc = (churn.pop("Churn") == "Yes").astype(int)
text_cols = churn.select_dtypes(exclude="number").columns
encoder = OrdinalEncoder().fit(churn[text_cols])
Xc = churn.copy(); Xc[text_cols] = encoder.transform(churn[text_cols])
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
leave = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=30, verbose=-1, random_state=0).fit(Xc_train, yc_train)
print(f"house model: test RMSE {root_mean_squared_error(yh_test, house.predict(Xh_test)):.1f} thousand dollars")
print(f"churn model: test ROC AUC {roc_auc_score(yc_test, leave.predict_proba(Xc_test)[:, 1]):.3f}")

# %% perm | Permutation importance, alone and in groups
#: Shuffling one of several dependent columns creates rows that cannot exist, such as a San Francisco latitude with a Los Angeles longitude. Shuffling the group together keeps the rows realistic.
rng = np.random.default_rng(0)
base = root_mean_squared_error(yh_test, house.predict(Xh_test))
def rise(columns, repeats=10):
    out = []
    for _ in range(repeats):
        shuffled = Xh_test.copy()
        shuffled[columns] = shuffled[columns].to_numpy()[rng.permutation(len(shuffled))]
        out.append(root_mean_squared_error(yh_test, house.predict(shuffled)) - base)
    return np.mean(out)
singles = [[column] for column in Xh_test.columns]
groups = [["longitude", "latitude"], ["total_rooms", "total_bedrooms", "households", "population"]]
for columns in singles + groups:
    print(f"shuffle {' + '.join(columns):<56} RMSE rises by {rise(columns):5.1f}")

# %% pdp | Partial dependence: the average prediction as one feature is varied
pd_income = partial_dependence(house, Xh_test, ["median_income"], grid_resolution=50, kind="both")
grid, average, individual = pd_income["grid_values"][0], pd_income["average"][0], pd_income["individual"][0]
for value in (2, 4, 6, 7):
    k = np.abs(grid - value).argmin()
    print(f"median income {grid[k]:4.1f}   average prediction {average[k]:6.1f}"
          f"   individual curves from {individual[:, k].min():6.1f} to {individual[:, k].max():6.1f}")

# %% pdpfast | Check the fast method against the definition
#: For tree ensembles, kind="average" switches to a fast traversal of the trees (method="recursion"). It leaves out the model's base value, and it is worth checking once per model. With scikit-learn 1.9.1 it returns a flat line for this model, because the model moves its categorical column to the front internally.
brute = partial_dependence(house, Xh_test, ["median_income"], grid_resolution=8, kind="average", method="brute")
fast = partial_dependence(house, Xh_test, ["median_income"], grid_resolution=8, kind="average")      # method="auto" picks "recursion"
print("median income   ", np.round(brute["grid_values"][0], 1))
print("brute force     ", np.round(brute["average"][0], 1))
print("fast (recursion)", np.round(fast["average"][0], 1))

# %% shap | SHAP values: split one prediction among the features
#: TreeExplainer computes exact Shapley values for tree ensembles. They are in the units of the model's raw output, here log-odds of churn.
import shap
explanation = shap.TreeExplainer(leave)(Xc_test)
values = explanation.values if explanation.values.ndim == 2 else explanation.values[:, :, 1]    # some versions return one slice per class
base_value = float(np.ravel(explanation.base_values[0])[-1])
i = 0
raw = leave.predict(Xc_test.iloc[[i]], raw_score=True)[0]
print(f"customer {i}: base value {base_value:.3f} + sum of SHAP values {values[i].sum():.3f} = {base_value + values[i].sum():.3f}"
      f"   model output {raw:.3f}   probability {1 / (1 + np.exp(-raw)):.3f}")
top = np.argsort(-np.abs(values[i]))[:4]
print("largest contributions:", {Xc.columns[j]: round(float(values[i][j]), 2) for j in top})
print("global importance, mean |SHAP|:", pd.Series(np.abs(values).mean(axis=0), index=Xc.columns).sort_values(ascending=False).head(6).round(3).to_dict())

# %% nb1 | Partial dependence and SHAP summary plots
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
PartialDependenceDisplay.from_estimator(house, Xh_test, ["median_income", "housing_median_age"], kind="both", subsample=60, random_state=0)
plt.gcf().set_size_inches(10, 4); plt.show()
shap.summary_plot(values, Xc_test, max_display=10, show=True)
