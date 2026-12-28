import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from util import *
ch = pd.read_csv(DATA / "telco_churn.csv"); ch["TotalCharges"] = pd.to_numeric(ch.TotalCharges, errors="coerce").fillna(0)
y = (ch.Churn == "Yes").astype(int); X = pd.get_dummies(ch.drop(columns=["customerID", "Churn"]), drop_first=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xtr, ytr)
al = np.unique(path.ccp_alphas[path.ccp_alphas > 0]); pick = np.unique(np.concatenate([[0], np.quantile(al, np.linspace(0, 1, 30)), al[-28:]]))
rows = []
for a in pick:
    t = DecisionTreeClassifier(random_state=0, ccp_alpha=a); r_ = cross_validate(t, Xtr, ytr, cv=cv, scoring=["accuracy", "roc_auc"], return_train_score=True)
    rows.append((int(t.fit(Xtr, ytr).get_n_leaves()), r_["train_accuracy"].mean(), r_["test_accuracy"].mean(), r_["test_roc_auc"].mean(), a))
rows = sorted({r_[0]: r_ for r_ in rows}.values())
save("u10", {"leaves": [r_[0] for r_ in rows], "train": r([r_[1] for r_ in rows], 4), "cv": r([r_[2] for r_ in rows], 4), "auc": r([r_[3] for r_ in rows], 4), "majority": float(1 - ytr.mean())})
print([(r_[0], round(r_[1], 3), round(r_[2], 3), round(r_[3], 3)) for r_ in rows][::4])
