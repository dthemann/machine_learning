# %% setup | Imports and the calls in date order
import json
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

bank = pd.read_csv("data/bank_marketing.csv").drop(columns="duration")       # duration leaks the outcome (unit 2)
months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
m = bank["month"].map({name: i for i, name in enumerate(months)}).to_numpy()
year = 2008 + np.concatenate([[0], np.cumsum(np.diff(m) < 0)])               # the rows are in date order: a new year starts where the month number drops
bank["t"] = (year - 2008) * 12 + m - 4                                       # 0 = May 2008, 30 = November 2010
y = (bank.pop("subscribed") == "yes").astype(int).to_numpy()
t = bank.pop("t").to_numpy()
X = bank.drop(columns=["day", "month"])
for c in X.select_dtypes(exclude="number"):
    X[c] = X[c].astype("category")
train = t < 8                                                                 # the model is built at the end of 2008
model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0).fit(X[train], y[train])
print(f"training rows (May to December 2008): {train.sum():,}   share of yes: {y[train].mean():.3f}")
print(f"rows after deployment (January 2009 to November 2010): {(~train).sum():,}   share of yes: {y[~train].mean():.3f}")

# %% psi | Input drift: the population stability index and the KS test
#: The reference is the training data. Each feature of a new month is binned with the bins of the reference, and the shares are compared.
def psi(reference, current, bins=None, floor=1e-4):
    """Population stability index. Categories, or the deciles of the reference for numbers."""
    reference, current = pd.Series(reference), pd.Series(current)
    if bins is None and pd.api.types.is_numeric_dtype(reference):
        bins = np.unique(np.quantile(reference, np.linspace(0.1, 0.9, 9)))
    if bins is not None:
        reference = pd.Series(np.searchsorted(bins, reference, side="right"))
        current = pd.Series(np.searchsorted(bins, current, side="right"))
    e = reference.value_counts(normalize=True)
    a = current.value_counts(normalize=True).reindex(e.index, fill_value=0)
    e, a = np.maximum(e.to_numpy(), floor), np.maximum(a.to_numpy(), floor)  # an empty bin would make the logarithm infinite
    return float(np.sum((a - e) * np.log(a / e)))

check = {"age": None, "balance": None, "campaign": [2, 3, 4, 6], "previous": [1, 2, 4], "housing": None, "contact": None, "poutcome": None}
score = pd.Series(model.predict_proba(X)[:, 1])
for month, name in ((8, "January 2009"), (24, "May 2010")):
    now = t == month
    print(f"{name}: {now.sum()} calls, noise level of a 10-bin PSI about {9 * (1 / train.sum() + 1 / now.sum()):.3f}")
    for f, bins in check.items():
        line = f"  {f:<9} PSI {psi(X.loc[train, f], X.loc[now, f], bins):6.3f}"
        if pd.api.types.is_numeric_dtype(X[f]):
            line += f"   KS D {ks_2samp(X.loc[train, f], X.loc[now, f]).statistic:.3f}"
        print(line)
    print(f"  {'score':<9} PSI {psi(score[train], score[now]):6.3f}   KS D {ks_2samp(score[train], score[now]).statistic:.3f}")

# %% decay | What validation promised and what happened
#: Before deployment, a random quarter of the 2008 rows was held back. After deployment, every month is scored as it comes in.
Xa, Xb, ya, yb = train_test_split(X[train], y[train], test_size=0.25, stratify=y[train], random_state=0)
pb = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0).fit(Xa, ya).predict_proba(Xb)[:, 1]
print(f"validation on held-back 2008 rows: ROC AUC {roc_auc_score(yb, pb):.3f}   predicted share {pb.mean():.3f}   actual share {yb.mean():.3f}")
print(f"{'month':<10}{'calls':>6}{'predicted':>11}{'actual':>8}{'ROC AUC':>9}")
for month in (8, 9, 11, 12, 15, 18, 21, 24, 27, 30):
    now = t == month; p = model.predict_proba(X[now])[:, 1]
    label = f"{months[(month + 4) % 12].capitalize()} {2008 + (month + 4) // 12}"
    print(f"{label:<10}{now.sum():>6}{p.mean():>11.3f}{y[now].mean():>8.3f}{roc_auc_score(y[now], p):>9.3f}")

# %% retrain | Three ways to keep the model up to date
#: Each month the call centre calls the 20% of the list with the highest scores. Retraining uses only outcomes that are already known.
def follow(window=None, delay=0):
    current, rows = model, []
    for month in range(8, 31):
        if window is not None:                                      # retrain at the start of every month
            newest = month - 1 - delay                               # outcomes of later months are not known yet
            known = (t <= newest) & (t > newest - window)
            current = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0).fit(X[known], y[known])
        now = t == month; p = current.predict_proba(X[now])[:, 1]
        top = np.argsort(-p, kind="stable")[: int(np.ceil(0.2 * now.sum()))]
        rows.append((now.sum(), p.mean(), y[now].mean(), y[now][top].sum()))
    n, pm, rate, hits = map(np.array, zip(*rows))
    return np.sum(n * np.abs(pm - rate)) / n.sum(), hits.sum()

random_hits = sum(0.2 * y[t == month].sum() for month in range(8, 31))
print(f"{'policy':<38}{'calibration gap':>16}{'hits in the top 20%':>21}")
print(f"{'random 20% of each list':<38}{'':>16}{random_hits:>21.0f}")
for name, kw in (("never retrain", {}), ("last 6 months, outcomes known at once", {"window": 6}), ("last 6 months, outcomes 2 months late", {"window": 6, "delay": 2})):
    gap, hits = follow(**kw)
    print(f"{name:<38}{gap:>16.3f}{hits:>21.0f}")

# %% card | A model card in a few lines
#: The card travels with the model file. It says what the model is for, on which data it was checked, and when it must be looked at again.
card = {
    "model": "Term-deposit propensity, gradient boosting (scikit-learn HistGradientBoostingClassifier)",
    "intended use": "Rank the customers of one month's calling list; call the top 20%",
    "not for": "Credit decisions; customers outside the bank's retail portfolio",
    "training data": f"{train.sum():,} calls, May to December 2008, share of yes {y[train].mean():.3f}",
    "inputs": ", ".join(X.columns),
    "excluded": {"duration": "known only after the call", "day, month": "less than one year of history"},
    "validation": {"ROC AUC": round(roc_auc_score(yb, pb), 3), "data": "random 25% of the 2008 rows"},
    "monitoring": {"PSI per input, monthly": "watch at 0.1, act at 0.25, but compare with the noise level",
                   "predicted vs actual share": "as soon as outcomes arrive", "owner": "marketing analytics"},
    "retraining": "monthly on the last 6 months of known outcomes",
}
print(json.dumps(card, indent=1))
