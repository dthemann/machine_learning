# %% setup | Imports, data and the business assumptions
#: The value of a kept customer, the cost of an offer and the share of would-be leavers that an offer keeps are assumptions of this case, not data.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

customers = pd.read_csv("data/telco_churn.csv").drop(columns="customerID")
customers["TotalCharges"] = pd.to_numeric(customers["TotalCharges"], errors="coerce").fillna(0)   # 11 new customers without a bill yet
y = (customers.pop("Churn") == "Yes").astype(int).to_numpy()
X_train, X_test, y_train, y_test = train_test_split(customers, y, test_size=0.25, stratify=y, random_state=0)
VALUE_MONTHS, OFFER_COST, SUCCESS = 12, 50, 0.30          # a kept customer is worth a year of charges; an offer costs 50; it keeps 30% of leavers
print(f"customers: {len(customers):,}   left within the month: {y.mean():.3f}   training: {len(X_train):,}   test (kept aside): {len(X_test):,}")

# %% models | A baseline, a simple model and a tuned one, judged by cross-validation
prepare = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
                                  (StandardScaler(), make_column_selector(dtype_include="number")))
cats = lambda d: d.astype({c: "category" for c in d.select_dtypes(exclude="number").columns})
candidates = {"always the base rate": (DummyClassifier(strategy="prior"), X_train),
              "logistic regression": (make_pipeline(prepare, LogisticRegression(max_iter=3000)), X_train),
              "gradient boosting, default": (HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0), cats(X_train)),
              "gradient boosting, slower": (HistGradientBoostingClassifier(categorical_features="from_dtype", learning_rate=0.05, max_leaf_nodes=15, random_state=0), cats(X_train))}
folds = StratifiedKFold(5, shuffle=True, random_state=0)
print(f"{'':<28}{'avg precision':>14}{'ROC AUC':>9}{'Brier':>8}")
for name, (m, X) in candidates.items():
    oof = cross_val_predict(m, X, y_train, cv=folds, method="predict_proba")[:, 1]
    print(f"{name:<28}{average_precision_score(y_train, oof):>14.3f}{roc_auc_score(y_train, oof):>9.3f}{brier_score_loss(y_train, oof):>8.4f}")
model = candidates["logistic regression"][0].fit(X_train, y_train)          # as good as the tuned boosting, simpler to explain and to monitor
p = model.predict_proba(X_test)[:, 1]
print(f"test set: average precision {average_precision_score(y_test, p):.3f}   mean predicted {p.mean():.3f}   actual {y_test.mean():.3f}")

# %% decide | From probabilities to a contact list
#: Expected value of an offer: p x success x value - cost. Ranking by it puts valuable customers ahead of cheap ones with the same risk.
value = VALUE_MONTHS * X_test["MonthlyCharges"].to_numpy()
ev = p * SUCCESS * value - OFFER_COST
def profit(order, k):
    chosen = order[:k]                                              # realised on the test customers: only actual leavers can be kept
    return (y_test[chosen] * SUCCESS * value[chosen]).sum() - OFFER_COST * k
orders = {"by expected value": np.argsort(-ev, kind="stable"), "by churn probability": np.argsort(-p, kind="stable"),
          "random": np.random.default_rng(0).permutation(len(p))}
print(f"customers with positive expected value: {(ev > 0).sum()} of {len(p)}")
for name, order in orders.items():
    print(f"{name:<22} profit with 300 offers {profit(order, 300):>8,.0f}   with 500 {profit(order, 500):>8,.0f}"
          f"   with every positive-value customer ({(ev > 0).sum()}) {profit(order, (ev > 0).sum()):>8,.0f}")
mtm = np.where(X_test["Contract"] == "Month-to-month")[0]
print(f"{'rule: all month-to-month':<22} {len(mtm)} offers, profit {(y_test[mtm] * SUCCESS * value[mtm]).sum() - OFFER_COST * len(mtm):,.0f}")

# %% interval | How sure is the profit? A bootstrap over the test customers
rng = np.random.default_rng(0); chosen = ev > 0; boot = []
for _ in range(2000):
    i = rng.integers(0, len(p), len(p))
    boot.append((y_test[i] * chosen[i] * SUCCESS * value[i]).sum() - OFFER_COST * chosen[i].sum())
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"profit of the list on the test customers: {profit(orders['by expected value'], chosen.sum()):,.0f}   95% interval {lo:,.0f} to {hi:,.0f}")

# %% segments | Check the list by segment before it goes out
test = X_test.assign(left=y_test, p=p, offer=chosen)
for col in ("Contract", "SeniorCitizen"):
    g = test.groupby(col).agg(customers=("p", "size"), actual=("left", "mean"), predicted=("p", "mean"), offered=("offer", "mean"))
    g["leavers reached"] = test[test.left == 1].groupby(col)["offer"].mean()
    print(g.round(3), "\n")

# %% drivers | What drives the scores
r = permutation_importance(model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=0)
top = pd.Series(r.importances_mean, index=X_test.columns).sort_values(ascending=False).head(6)
print("drop in average precision when the column is shuffled:"); print(top.round(3).to_string())
