"""Unit 22: fairness on the simulated loan applications of this repository (data/make_datasets.py documents the built-in bias).
Writes site/data/u22.json: rates in the history, models trained on past decisions or on repayment with and without the group and its proxy,
with and without reweighing, and score histograms per group and outcome for the threshold lab."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from util import *
loans = pd.read_csv(DATA / "loan_applications.csv"); loans["zip_prefix"] = loans["zip_prefix"].astype(str)
BASE = ["age", "education", "income", "employment_years", "credit_history_years", "existing_debt", "loan_amount", "purpose"]
SETS = {"all": BASE + ["group", "zip_prefix"], "nogroup": BASE + ["zip_prefix"], "noproxy": BASE}
def model(feats):
    cats = [f for f in feats if f in ("education", "purpose", "group", "zip_prefix")]; logs = [f for f in ("income", "existing_debt", "loan_amount") if f in feats]
    rest = [f for f in feats if f not in cats + logs]
    pre = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cats), (make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), logs), (StandardScaler(), rest))
    return make_pipeline(pre, LogisticRegression(max_iter=3000))
strata = loans.group + loans.repaid.astype(str)
tr, te = train_test_split(loans, test_size=0.4, stratify=strata, random_state=0)
g, y = te.group.to_numpy(), te.repaid.to_numpy(); share = loans.approved.mean()
out = {"n": len(loans), "ntest": len(te), "share": float(share), "history": {}}
for G in "AB":
    k = loans.group == G
    out["history"][G] = {"n": int(k.sum()), "approved": float(loans.approved[k].mean()), "repaid": float(loans.repaid[k].mean()),
                         "tpr": float(loans.approved[k & (loans.repaid == 1)].mean()), "fpr": float(loans.approved[k & (loans.repaid == 0)].mean()), "ppv": float(loans.repaid[k & (loans.approved == 1)].mean())}
def weights(df, label):
    pa, py = df.group.value_counts(normalize=True), df[label].value_counts(normalize=True); pay = df.groupby(["group", label]).size() / len(df)
    return np.array([pa[a] * py[v] / pay[(a, v)] for a, v in zip(df.group, df[label])]), {f"{a}{v}": float(pa[a] * py[v] / pay[(a, v)]) for a in "AB" for v in (0, 1)}
def rates(sel):
    return {G: {"sel": float(sel[g == G].mean()), "tpr": float(sel[(g == G) & (y == 1)].mean()), "fpr": float(sel[(g == G) & (y == 0)].mean()), "ppv": float(y[(g == G) & sel].mean())} for G in "AB"}
out["models"] = {}
for label in ("approved", "repaid"):
    for key, feats in SETS.items():
        for rw in ((False, True) if label == "approved" else (False,)):
            w = weights(tr, label)[0] if rw else None
            m = model(feats).fit(tr[feats], tr[label], logisticregression__sample_weight=w); p = m.predict_proba(te[feats])[:, 1]
            thr = float(np.quantile(p, 1 - share)); sel = p >= thr
            name = f"{label}-{key}" + ("-rw" if rw else "")
            out["models"][name] = {"auc": float(roc_auc_score(y, p)), "thr": thr, **rates(sel)}
            print(name, round(roc_auc_score(y, p), 3), {G: {k: round(v, 3) for k, v in r.items()} for G, r in rates(sel).items()})
out["weights"] = weights(loans, "approved")[1]
# the score of the repayment model without group and proxy, for the threshold lab
m = model(SETS["noproxy"]).fit(tr[SETS["noproxy"]], tr["repaid"]); p = m.predict_proba(te[SETS["noproxy"]])[:, 1]
edges = np.linspace(0, 1, 201)
out["hist"] = {G: {str(v): np.histogram(p[(g == G) & (y == v)], bins=edges)[0].tolist() for v in (0, 1)} for G in "AB"}
out["calib"] = {G: [[float(p[(g == G) & (p >= a) & (p < b)].mean()), float(y[(g == G) & (p >= a) & (p < b)].mean()), int(((g == G) & (p >= a) & (p < b)).sum())] for a, b in zip([0, .6, .7, .8, .9], [.6, .7, .8, .9, 1.01]) if ((g == G) & (p >= a) & (p < b)).sum()] for G in "AB"}
print("calibration by group", {G: [[round(a, 3), round(b, 3), c] for a, b, c in v] for G, v in out["calib"].items()})
save("u22", out)
