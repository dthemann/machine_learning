import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.datasets import load_breast_cancer
from util import *
h = pd.read_csv(DATA / "housing.csv")
X = h.drop(columns="median_house_value"); y = h.median_house_value
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
cols = ["total_rooms", "total_bedrooms", "households", "median_income", "ocean_proximity"]
# seven real training rows: one with a missing value, every category represented
pick = []
pick.append(Xtr[Xtr.total_bedrooms.isna()].index[0])
for cat in ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]:
    pick.append(Xtr[(Xtr.ocean_proximity == cat) & Xtr.total_bedrooms.notna()].index[1])
pick.append(Xtr[(Xtr.total_rooms > 9000) & Xtr.total_bedrooms.notna()].index[0])
rows = Xtr.loc[pick, cols]
imp = Xtr.total_bedrooms.median()
num = Xtr[["total_rooms", "total_bedrooms", "households", "median_income"]].copy(); num["total_bedrooms"] = num.total_bedrooms.fillna(imp)
num["rooms_per_household"] = num.total_rooms / num.households
stats = {c: [float(num[c].mean()), float(num[c].std(ddof=0))] for c in num}
# selection leak: noise features, real labels
labels = load_breast_cancer().target
grid = []
for p in [100, 300, 1000, 3000, 10000, 30000]:
    w, r_ = [], []
    for seed in range(5):
        noise = np.random.default_rng(seed).normal(size=(len(labels), p))
        picked = SelectKBest(f_classif, k=20).fit_transform(noise, labels)
        w.append(cross_val_score(LogisticRegression(), picked, labels, cv=5).mean())
        r_.append(cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()), noise, labels, cv=5).mean())
    grid.append({"p": p, "wrong": float(np.mean(w)), "right": float(np.mean(r_))}); print(grid[-1])
save("u02", {"rows": [[None if pd.isna(v) else (v if isinstance(v, str) else float(v)) for v in rw] for rw in rows.values.tolist()], "cols": cols,
             "median_bedrooms": float(imp), "stats": stats, "cats": ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"],
             "ntrain": len(Xtr), "leak": grid, "majority": float(max(labels.mean(), 1 - labels.mean()))})
