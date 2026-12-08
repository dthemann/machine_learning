import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from util import *
ch = pd.read_csv(DATA / "telco_churn.csv").drop(columns="customerID"); ch["TotalCharges"] = pd.to_numeric(ch.TotalCharges, errors="coerce").fillna(0)
y = (ch.pop("Churn") == "Yes").astype(int); rng = np.random.default_rng(0)
ch["noise_number"] = rng.normal(size=len(ch)); ch["noise_category"] = rng.choice(["a", "b", "c"], size=len(ch))
cat = ch.select_dtypes(exclude="number").columns; ch[cat] = OrdinalEncoder().fit_transform(ch[cat])
Xtr, Xte, ytr, yte = train_test_split(ch, y, test_size=0.25, stratify=y, random_state=0)
out = {"cols": list(ch.columns)}
for leaf in (1, 20):
    f = RandomForestClassifier(300, min_samples_leaf=leaf, random_state=0, n_jobs=2).fit(Xtr, ytr)
    pt = permutation_importance(f, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=0)
    pa = permutation_importance(f, Xtr, ytr, scoring="roc_auc", n_repeats=5, random_state=0)
    out[str(leaf)] = {"mdi": r(f.feature_importances_, 4), "ptest": r(pt.importances_mean, 4), "ptest_sd": r(pt.importances_std, 4), "ptrain": r(pa.importances_mean, 4),
                      "auc_test": float(roc_auc_score(yte, f.predict_proba(Xte)[:, 1])), "auc_train": float(roc_auc_score(ytr, f.predict_proba(Xtr)[:, 1]))}
    print(leaf, out[str(leaf)]["auc_train"], out[str(leaf)]["auc_test"], dict(zip(ch.columns, f.feature_importances_.round(3)))["noise_number"], dict(zip(ch.columns, pa.importances_mean.round(3)))["noise_number"])
save("u11", out)
