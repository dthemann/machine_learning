# %% setup | Imports and the loan applications
#: The data are simulated (data/make_datasets.py in this repository). Repayment depends only on financial factors; the historical decisions add a penalty for group B.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

loans = pd.read_csv("data/loan_applications.csv")
loans["zip_prefix"] = loans["zip_prefix"].astype(str)
print(loans.groupby("group").agg(applicants=("group", "size"), approved=("approved", "mean"), repaid=("repaid", "mean"),
                                 median_income=("income", "median")).round(3))
print("zip prefixes per group:", loans.groupby("group")["zip_prefix"].unique().map(sorted).to_dict())

# %% copy | A model that learns from past decisions copies their bias
#: Each model approves the same overall share as the bank did (76.65%), so the groups can be compared fairly.
base = ["age", "education", "income", "employment_years", "credit_history_years", "existing_debt", "loan_amount", "purpose"]
def model(features):
    cats = [f for f in features if f in ("education", "purpose", "group", "zip_prefix")]
    logs = [f for f in ("income", "existing_debt", "loan_amount") if f in features]
    rest = [f for f in features if f not in cats + logs]
    prepare = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cats),
                                      (make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), logs), (StandardScaler(), rest))
    return make_pipeline(prepare, LogisticRegression(max_iter=3000))

train, test = train_test_split(loans, test_size=0.4, stratify=loans.group + loans.repaid.astype(str), random_state=0)
g, y = test["group"].to_numpy(), test["repaid"].to_numpy()
share = loans["approved"].mean()
def approve(p):
    return p >= np.quantile(p, 1 - share)
print(f"{'trained on':<11}{'features':<26}{'approved A':>11}{'approved B':>11}{'B / A':>7}")
for label in ("approved", "repaid"):
    for name, feats in (("all, with group", base + ["group", "zip_prefix"]), ("without group", base + ["zip_prefix"]), ("without group and zip", base)):
        a = approve(model(feats).fit(train[feats], train[label]).predict_proba(test[feats])[:, 1])
        print(f"{label:<11}{name:<26}{a[g == 'A'].mean():>11.3f}{a[g == 'B'].mean():>11.3f}{a[g == 'B'].mean() / a[g == 'A'].mean():>7.2f}")

# %% metrics | Three families of fairness measures, from the confusion matrix of each group
features = base                                                    # the repayment model without the group and its proxy
p = model(features).fit(train[features], train["repaid"]).predict_proba(test[features])[:, 1]
def report(decision):
    rows = {}
    for G in ("A", "B"):
        k = g == G
        rows[G] = {"applicants": k.sum(), "base rate": y[k].mean(), "approval rate": decision[k].mean(),
                   "TPR": decision[k & (y == 1)].mean(), "FPR": decision[k & (y == 0)].mean(), "PPV": y[k & decision].mean()}
    return pd.DataFrame(rows).T
one = approve(p)
print(report(one).round(3))
print(f"ROC AUC for repayment: {roc_auc_score(y, p):.3f}   one threshold for both groups: {np.quantile(p, 1 - share):.3f}")

# %% impossible | Why equal precision and equal error rates cannot hold together
#: Chouldechova's identity links the four numbers of each group: FPR = p / (1 - p) * (1 - PPV) / PPV * TPR.
r = report(one)
for G in ("A", "B"):
    b, ppv, tpr = r.loc[G, "base rate"], r.loc[G, "PPV"], r.loc[G, "TPR"]
    print(f"group {G}: base rate {b:.3f}  PPV {ppv:.3f}  TPR {tpr:.3f}  ->  FPR from the identity {b / (1 - b) * (1 - ppv) / ppv * tpr:.3f}"
          f"   (measured {r.loc[G, 'FPR']:.3f})")

# %% thresholds | Equal opportunity with a threshold per group, and its price
#: Each group gets the threshold at which 82% of its applicants who would repay are approved.
def threshold_for_tpr(scores, target):
    return np.quantile(scores, 1 - target)                         # scores of the applicants who would repay
t = {G: threshold_for_tpr(p[(g == G) & (y == 1)], 0.82) for G in ("A", "B")}
two = np.where(g == "A", p >= t["A"], p >= t["B"])
print("thresholds:", {G: round(float(v), 3) for G, v in t.items()})
print(report(two).round(3))
for name, d in (("one threshold", one), ("two thresholds", two)):
    print(f"{name:<15} approved {d.mean():.3f}   defaults among approved {(d & (y == 0)).sum():>4}   repayers turned down {(~d & (y == 1)).sum():>4}")

# %% reweigh | Reweighing the training rows before learning from past decisions
#: Kamiran and Calders (2012): weight = P(group) x P(label) / P(group and label). Afterwards, approval and group are unrelated in the weighted data.
pa = train["group"].value_counts(normalize=True); pl = train["approved"].value_counts(normalize=True)
pal = train.groupby(["group", "approved"]).size() / len(train)
w = np.array([pa[a] * pl[l] / pal[(a, l)] for a, l in zip(train["group"], train["approved"])])
print("weights:", {f"{a}, approved={l}": round(float(pa[a] * pl[l] / pal[(a, l)]), 3) for a in ("A", "B") for l in (0, 1)})
feats = base + ["group", "zip_prefix"]
for name, weight in (("plain", None), ("reweighed", w)):
    a = approve(model(feats).fit(train[feats], train["approved"], logisticregression__sample_weight=weight).predict_proba(test[feats])[:, 1])
    print(f"{name:<10} approved A {a[g == 'A'].mean():.3f}   approved B {a[g == 'B'].mean():.3f}"
          f"   TPR A {a[(g == 'A') & (y == 1)].mean():.3f}   TPR B {a[(g == 'B') & (y == 1)].mean():.3f}")
