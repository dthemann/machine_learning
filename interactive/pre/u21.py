"""Unit 21: a model trained on the 2008 calls of the bank, watched month by month through 2009 and 2010.
Writes site/data/u21.json: months, input drift per feature (binned shares, KS), score drift, and eight retraining policies x four label delays."""
import numpy as np, pandas as pd, time
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from util import *
t0 = time.time()
bank = pd.read_csv(DATA / "bank_marketing.csv").drop(columns="duration")       # duration leaks the outcome (unit 2)
MON = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
mi = bank.month.map({m: i for i, m in enumerate(MON)}).to_numpy()
year = 2008 + np.concatenate([[0], np.cumsum(np.diff(mi) < 0)])               # the file is in date order: the month number drops when a new year starts
bank["t"] = (year - 2008) * 12 + mi - 4                                        # 0 = May 2008 ... 30 = November 2010
y = (bank.pop("subscribed") == "yes").astype(int).to_numpy(); t = bank.t.to_numpy()
X = bank.drop(columns=["day", "month", "t"])
for c in X.select_dtypes(exclude="number"): X[c] = X[c].astype("category")
gb = lambda: HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
TRAIN, DEP = t < 8, sorted(set(t[t >= 8]))                                     # train on May-Dec 2008, deploy from January 2009
label = lambda m: f"{MON[(m + 4) % 12].capitalize()} {2008 + (m + 4) // 12}"
out = {"months": [{"t": int(m), "label": label(m), "n": int((t == m).sum()), "rate": float(y[t == m].mean())} for m in sorted(set(t))]}

# what the validation said before deployment: a random 25% of the 2008 rows held back
Xa, Xb, ya, yb = train_test_split(X[TRAIN], y[TRAIN], test_size=0.25, stratify=y[TRAIN], random_state=0)
pv = gb().fit(Xa, ya).predict_proba(Xb)[:, 1]
top = lambda yy, p, share=0.2: int(yy[np.argsort(-p, kind="stable")[:int(np.ceil(share * len(p)))]].sum())
out["validation"] = {"n": int(len(yb)), "auc": float(roc_auc_score(yb, pv)), "ap": float(average_precision_score(yb, pv)), "rate": float(yb.mean()), "pm": float(pv.mean())}
base = gb().fit(X[TRAIN], y[TRAIN]); s_tr = base.predict_proba(X[TRAIN])[:, 1]
print("validation", {k: round(v, 3) for k, v in out["validation"].items()}, f"{time.time()-t0:.0f}s")

# input drift: shares per bin, reference = the 2008 training rows
num = ["age", "balance", "campaign", "pdays", "previous"]; cat = ["job", "marital", "education", "default", "housing", "loan", "contact", "poutcome"]
drift = {}
FIXED = {"campaign": [2, 3, 4, 6], "pdays": [0, 91, 181, 366], "previous": [1, 2, 4]}      # features with many tied values get bins that mean something
NAMES = {"campaign": ["1 call", "2 calls", "3 calls", "4 or 5", "6 or more"], "pdays": ["not contacted before", "1 to 90 days ago", "91 to 180", "181 to 365", "more than a year"], "previous": ["no earlier contact", "1", "2 or 3", "4 or more"]}
def bins_for(f, v):
    return np.array(FIXED[f], float) if f in FIXED else np.unique(np.quantile(v, np.linspace(0, 1, 11)[1:-1]))
for f in num + cat + ["score"]:
    if f == "score": ref = s_tr; cur = {m: base.predict_proba(X[t == m])[:, 1] for m in DEP}
    else: ref = X.loc[TRAIN, f].to_numpy(); cur = {m: X.loc[t == m, f].to_numpy() for m in DEP}
    if f in cat:
        cats = list(X[f].cat.categories); labels = cats
        share = lambda v: np.array([(np.asarray(v) == c).mean() for c in cats])
    else:
        e = bins_for(f, ref); fm = (lambda v: f"{v:.3f}") if f == "score" else (lambda v: f"{v:,.0f}")
        labels = NAMES.get(f) or [f"below {fm(e[0])}"] + [f"{fm(a)} to {fm(b)}" for a, b in zip(e[:-1], e[1:])] + [f"{fm(e[-1])} or more"]
        share = lambda v, e=e: np.bincount(np.searchsorted(e, np.asarray(v, float), side="right"), minlength=len(e) + 1) / len(v)
    rec = {"kind": "cat" if f in cat else "num", "bins": labels, "ref": r(share(ref), 5), "cur": [r(share(cur[m]), 5) for m in DEP]}
    if f not in cat: rec["ks"] = [r([ks_2samp(ref, cur[m]).statistic, ks_2samp(ref, cur[m]).pvalue], 5) for m in DEP]
    drift[f] = rec
out["drift"] = drift; out["dep"] = [int(m) for m in DEP]; out["nref"] = int(TRAIN.sum())
print("drift done", f"{time.time()-t0:.0f}s")

# retraining policies, each with a delay of 0-3 months before the outcome of a call is known
def run(kind, W=None, every=1, delay=0):
    model, res = base, []
    for m in DEP:
        re = False
        if kind != "never" and (m - 8) % every == 0:
            hi = m - 1 - delay; mask = (t <= hi) & ((t >= hi - W + 1) if W else True)
            if mask.sum() >= 200 and y[mask].min() == 0 and y[mask].max() == 1: model, re = gb().fit(X[mask], y[mask]), True
        k = t == m; p = model.predict_proba(X[k])[:, 1]; yy = y[k]
        res.append([round(float(p.mean()), 4), round(float(roc_auc_score(yy, p)), 4), top(yy, p), int(re), int(mask.sum()) if re else 0])
    return res
POL = [("never", "Never retrain", dict(kind="never")), ("exp3", "All data so far, every 3 months", dict(kind="exp", every=3)), ("exp1", "All data so far, every month", dict(kind="exp")),
       ("w12", "Last 12 months, every month", dict(kind="win", W=12)), ("w6", "Last 6 months, every month", dict(kind="win", W=6)), ("w3", "Last 3 months, every month", dict(kind="win", W=3))]
out["policies"] = {}
for key, name, kw in POL:
    out["policies"][key] = {"name": name, "delay": [run(**kw, delay=dl) if kw["kind"] != "never" or dl == 0 else None for dl in range(4)]}
    if kw["kind"] == "never": out["policies"][key]["delay"] = [out["policies"][key]["delay"][0]] * 4
    print(key, "done", f"{time.time()-t0:.0f}s")
out["random_top"] = [float(0.2 * y[t == m].sum()) for m in DEP]
save("u21", out)
