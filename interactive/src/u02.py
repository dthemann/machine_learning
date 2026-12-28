# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

housing = pd.read_csv("data/housing.csv")
X = housing.drop(columns="median_house_value")
y = housing["median_house_value"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print("rows:", len(housing), " missing values:", X.isna().sum()[lambda s: s > 0].to_dict())
print("ocean_proximity:", X["ocean_proximity"].value_counts().to_dict())

# %% pipe | One pipeline: impute, scale, encode, fit
#: Every preparation step is part of the model object. Cross-validation refits all of it inside each fold, so no statistic is ever computed from validation rows.
numeric = X.columns.drop("ocean_proximity")
prepare = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
])
model = make_pipeline(prepare, Ridge(alpha=1.0))

rmse = -cross_val_score(model, X_train, y_train, cv=5,
                        scoring="neg_root_mean_squared_error")
model.fit(X_train, y_train)
print("columns after preparation:", len(model[0].get_feature_names_out()))
print("median learned for total_bedrooms:",
      model[0].named_transformers_["num"][0].statistics_[4])
print(f"5-fold RMSE: {rmse.mean():,.0f} +/- {rmse.std():,.0f} dollars")

# %% scale | The same k-NN with and without scaling
#: Bill length is measured in millimetres, body mass in grams. Unscaled, a 100 g difference outweighs any difference in bill length.
penguins = pd.read_csv("data/penguins.csv").dropna()
Xp, yp = penguins[["bill_length_mm", "body_mass_g"]], penguins["species"]
raw = cross_val_score(KNeighborsClassifier(7), Xp, yp, cv=5).mean()
scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(7)), Xp, yp, cv=5).mean()
print(f"k-NN accuracy, raw units: {raw:.3f}   standardised: {scaled:.3f}")

# %% leak | A feature that knows the answer
#: `duration` is the length of the sales call. It is only known after the call, when the outcome is known too.
bank = pd.read_csv("data/bank_marketing.csv")
yb = (bank.pop("subscribed") == "yes").astype(int)
for c in bank.select_dtypes(exclude="number"):
    bank[c] = bank[c].astype("category")
gbm = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
folds = StratifiedKFold(5, shuffle=True, random_state=0)   # the file is sorted by date: shuffle
with_dur = cross_val_score(gbm, bank, yb, cv=folds, scoring="roc_auc").mean()
without = cross_val_score(gbm, bank.drop(columns="duration"), yb, cv=folds, scoring="roc_auc").mean()
print(f"ROC AUC with call duration: {with_dur:.3f}   without: {without:.3f}")

# %% select | Feature selection outside and inside cross-validation
#: 10,000 columns of random noise and real labels that the noise knows nothing about. Any accuracy above the majority rate is an artefact.
from sklearn.datasets import load_breast_cancer
labels = load_breast_cancer().target
noise = np.random.default_rng(0).normal(size=(len(labels), 10_000))

# wrong: pick the 20 "best" columns using all rows, then cross-validate
picked = SelectKBest(f_classif, k=20).fit_transform(noise, labels)
wrong = cross_val_score(LogisticRegression(), picked, labels, cv=5).mean()
# right: selection is a pipeline step, refitted inside every fold
right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()),
                        noise, labels, cv=5).mean()
print(f"majority class rate: {max(labels.mean(), 1 - labels.mean()):.3f}")
print(f"selection outside CV: {wrong:.3f}   selection inside CV: {right:.3f}")

# %% engineer | Features built from knowledge of the subject
#: Ratios per household, logarithms of skewed counts, and the distance to the two big cities. Five-fold cross-validated RMSE, thousand dollars.
from sklearn.compose import make_column_selector
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

def km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres."""
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))

def engineer(d, distances=True):
    d = d.copy()
    d["rooms_per_household"] = d["total_rooms"] / d["households"]
    d["bedrooms_per_room"] = d["total_bedrooms"] / d["total_rooms"]
    d["people_per_household"] = d["population"] / d["households"]
    for c in ["total_rooms", "total_bedrooms", "population", "households"]:
        d[c] = np.log(d[c])                                                # strongly skewed counts
    if distances:
        d["km_to_sf"] = km(d["latitude"], d["longitude"], 37.77, -122.42)   # San Francisco
        d["km_to_la"] = km(d["latitude"], d["longitude"], 34.05, -118.24)   # Los Angeles
    return d

prepare = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
                             ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number"))])
cv5 = KFold(5, shuffle=True, random_state=0)
for name, features in (("as given", X), ("+ ratios and logs", engineer(X, distances=False)), ("+ distances to two cities", engineer(X))):
    for model_name, m in (("linear regression", LinearRegression()), ("gradient boosting", HistGradientBoostingRegressor(random_state=0))):
        s = -cross_val_score(make_pipeline(prepare, m), features, y / 1000, cv=cv5, scoring="neg_root_mean_squared_error")
        print(f"{name:<27}{model_name:<19} CV RMSE {s.mean():5.1f} ± {s.std():.1f}")

# %% best | The best of many useless columns looks useful
#: 200 rows, a target of pure noise, and p columns of pure noise. The largest absolute correlation, averaged over 40 draws (10 for 10,000 columns), against the rule of thumb.
rng = np.random.default_rng(0)
z = lambda a: (a - a.mean(axis=0)) / a.std(axis=0)
for p in (10, 100, 1000, 10000):
    best = []
    for _ in range(40 if p < 10000 else 10):
        cols = rng.normal(size=(200, p)); target = rng.normal(size=200)
        best.append(np.abs(z(cols).T @ z(target) / 200).max())
    print(f"{p:>6} useless columns: best |r| {np.mean(best):.3f}   sqrt(2 ln p / n) = {np.sqrt(2 * np.log(p) / 200):.3f}")

# %% nb1 | Look at the skew that scaling has to deal with
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
X_train["total_rooms"].hist(bins=60, ax=ax[0]); ax[0].set_title("total_rooms, raw")
np.log1p(X_train["total_rooms"]).hist(bins=60, ax=ax[1]); ax[1].set_title("log(1 + total_rooms)")
X_train["median_income"].hist(bins=60, ax=ax[2]); ax[2].set_title("median_income")
plt.show()
