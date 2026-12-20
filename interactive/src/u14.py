# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, brier_score_loss, log_loss)

bank = pd.read_csv("data/bank_marketing.csv").drop(columns="duration")    # duration leaks the outcome (unit 2)
y = (bank.pop("subscribed") == "yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(bank, y, test_size=0.25, stratify=y, random_state=0)
prepare = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
                                  (StandardScaler(), make_column_selector(dtype_include="number")))
print("training rows:", len(X_train), "  test rows:", len(X_test), "  share of positives:", round(y.mean(), 3))

# %% paradox | High accuracy, useless model
#: With 11.7% positives, never predicting a subscription is right 88.3% of the time.
never = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
logit = make_pipeline(prepare, LogisticRegression(max_iter=2000)).fit(X_train, y_train)
p = logit.predict_proba(X_test)[:, 1]
for name, pred in (("always 'no'", never.predict(X_test)), ("logistic regression at 0.5", p >= 0.5)):
    print(f"{name:<27} accuracy {accuracy_score(y_test, pred):.3f}   recall {recall_score(y_test, pred):.3f}"
          f"   precision {precision_score(y_test, pred, zero_division=0):.3f}")
print(f"logistic regression: ROC AUC {roc_auc_score(y_test, p):.3f}   average precision {average_precision_score(y_test, p):.3f}"
      f"   (a random ranking would score {y_test.mean():.3f})")

# %% remedies | Class weights and resampling move the threshold; they do not improve the ranking
#: The resamplers come from imbalanced-learn and sit inside its pipeline, so they are applied to training folds only.
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
models = {
    "plain": make_pipeline(prepare, LogisticRegression(max_iter=2000)),
    "class_weight='balanced'": make_pipeline(prepare, LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random undersampling": make_imb_pipeline(prepare, RandomUnderSampler(random_state=0), LogisticRegression(max_iter=2000)),
    "SMOTE": make_imb_pipeline(prepare, SMOTE(random_state=0), LogisticRegression(max_iter=2000)),
}
print(f"{'':<25}{'avg precision':>14}{'ROC AUC':>9}{'recall@0.5':>12}{'precision@0.5':>15}{'mean p':>8}")
for name, m in models.items():
    p = m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    print(f"{name:<25}{average_precision_score(y_test, p):>14.3f}{roc_auc_score(y_test, p):>9.3f}"
          f"{recall_score(y_test, p >= 0.5):>12.3f}{precision_score(y_test, p >= 0.5):>15.3f}{p.mean():>8.3f}")
print("actual share of positives in the test set:", round(y_test.mean(), 3))

# %% cost | Pick the threshold from the economics, not from 0.5
#: A call costs 5, a subscription is worth 100. Calling pays whenever p x 100 > 5, so the threshold on a calibrated probability is 0.05.
for c in bank.select_dtypes(exclude="number"):
    X_train[c], X_test[c] = X_train[c].astype("category"), X_test[c].astype("category")
gbm = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0).fit(X_train, y_train)
p_gbm = gbm.predict_proba(X_test)[:, 1]
value, call = 100, 5
def profit(threshold):
    called = p_gbm >= threshold
    return (called & (y_test == 1)).sum() * value - called.sum() * call
grid = np.linspace(0.01, 0.99, 99)
best = grid[np.argmax([profit(t) for t in grid])]
for name, t in (("call nobody", 1.01), ("threshold 0.5", 0.5), (f"best threshold {best:.2f}", best), ("call everybody", 0.0)):
    called = p_gbm >= t
    print(f"{name:<21} calls {called.sum():>6}   subscriptions {(called & (y_test == 1)).sum():>5}   profit {profit(t):>8,.0f}")

# %% calib | Are the probabilities right? Brier score and calibration
#: Calibration fits a one-dimensional correction from scores to probabilities on held-out folds. Sigmoid has two parameters; isotonic is a free monotone curve.
forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
weighted = HistGradientBoostingClassifier(categorical_features="from_dtype", class_weight="balanced", random_state=0)
Xo_train, Xo_test = prepare.fit_transform(X_train), prepare.transform(X_test)
def report(name, model, Xa, Xb):
    p = model.fit(Xa, y_train).predict_proba(Xb)[:, 1]
    print(f"{name:<34} Brier {brier_score_loss(y_test, p):.4f}   log-loss {log_loss(y_test, p):.3f}"
          f"   ROC AUC {roc_auc_score(y_test, p):.3f}   mean p {p.mean():.3f}")
report("boosting", gbm, X_train, X_test)
report("boosting, balanced class weights", weighted, X_train, X_test)
report("  ... calibrated (isotonic)", CalibratedClassifierCV(weighted, method="isotonic", cv=5), X_train, X_test)
report("random forest", forest, Xo_train, Xo_test)
report("  ... calibrated (sigmoid)", CalibratedClassifierCV(forest, method="sigmoid", cv=5), Xo_train, Xo_test)

# %% conformal | Prediction sets with a guarantee: split conformal prediction
#: A quarter of the training rows is kept aside for calibration. The score of a row is 1 minus the probability that the model gives to its true class.
X_fit, X_cal, y_fit, y_cal = train_test_split(X_train, y_train, test_size=0.25, stratify=y_train, random_state=0)
model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0).fit(X_fit, y_fit)
p_cal, p_test = model.predict_proba(X_cal), model.predict_proba(X_test)
y_cal, y_true = np.asarray(y_cal), np.asarray(y_test)
score = 1 - p_cal[np.arange(len(y_cal)), y_cal]

def threshold(scores, alpha):
    """The k-th smallest calibration score, k = ceil((n + 1) * (1 - alpha))."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.sort(scores)[min(k, len(scores)) - 1]

print(f"calibration rows: {len(y_cal):,}   test rows: {len(y_true):,}")
for alpha in (0.1, 0.05):
    q_all = threshold(score, alpha)
    q_cls = [threshold(score[y_cal == k], alpha) for k in (0, 1)]
    for name, sets in (("one threshold", (1 - p_test) <= q_all),
                       ("one per class", np.column_stack([(1 - p_test[:, k]) <= q_cls[k] for k in (0, 1)]))):
        hit = sets[np.arange(len(y_true)), y_true]
        print(f"target {1 - alpha:.0%}, {name:<14} coverage {hit.mean():.3f}   no {hit[y_true == 0].mean():.3f}   yes {hit[y_true == 1].mean():.3f}"
              f"   sets: {{no}} {(sets[:, 0] & ~sets[:, 1]).mean():.3f}  {{yes}} {(~sets[:, 0] & sets[:, 1]).mean():.3f}"
              f"  both {(sets[:, 0] & sets[:, 1]).mean():.3f}  empty {(~sets[:, 0] & ~sets[:, 1]).mean():.3f}")

# %% nb1 | Reliability diagram
import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
fig, ax = plt.subplots(figsize=(5.5, 5))
CalibrationDisplay.from_predictions(y_test, gbm.predict_proba(X_test)[:, 1], n_bins=10, strategy="quantile", name="boosting", ax=ax)
CalibrationDisplay.from_predictions(y_test, weighted.fit(X_train, y_train).predict_proba(X_test)[:, 1], n_bins=10, strategy="quantile", name="balanced weights", ax=ax)
plt.show()
