# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report, precision_score, recall_score,
                             roc_auc_score, average_precision_score, log_loss, brier_score_loss)

data = load_breast_cancer(as_frame=True)
X = data.data
y = (data.target == 0).astype(int)        # 1 = malignant: the class we must not miss
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print(X.shape, " malignant:", int(y.sum()), " benign:", int((1 - y).sum()), " test tumours:", len(y_test))

# %% one | One feature: from a linear score to a probability
#: The model is linear in the log-odds. Dividing by the scaler's standard deviation turns the coefficient back into "per millimetre".
one = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train[["worst radius"]], y_train)
w = one[-1].coef_[0, 0] / one[0].scale_[0]
b = one[-1].intercept_[0] - w * one[0].mean_[0]
print(f"log-odds of malignancy = {b:.2f} + {w:.3f} x worst radius")
print(f"each extra unit of radius multiplies the odds by {np.exp(w):.2f}")
grid = pd.DataFrame({"worst radius": [12, 16, 20]})
print("P(malignant) at radius 12, 16, 20:", one.predict_proba(grid)[:, 1].round(3))

# %% fit | Two models, scored at the default threshold of 0.5
small = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train[["mean radius", "mean texture"]], y_train)
full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
p_small = small.predict_proba(X_test[["mean radius", "mean texture"]])[:, 1]
p_full = full.predict_proba(X_test)[:, 1]

print("two features, rows = actual (benign, malignant), columns = predicted:")
print(confusion_matrix(y_test, p_small >= 0.5))
print(classification_report(y_test, p_small >= 0.5, target_names=["benign", "malignant"], digits=3))

# %% thr | The threshold is a decision, not part of the model
#: Same fitted model, three thresholds. Lowering the threshold trades false alarms for fewer missed cancers.
for t in (0.5, 0.3, 0.1):
    pred = p_small >= t
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"threshold {t:.1f}   missed malignant {fn:>2}   false alarms {fp:>2}"
          f"   recall {recall_score(y_test, pred):.3f}   precision {precision_score(y_test, pred):.3f}")

# %% rank | Threshold-free metrics, and metrics for the probabilities themselves
for name, p in (("two features", p_small), ("all thirty", p_full)):
    print(f"{name:<13} ROC AUC {roc_auc_score(y_test, p):.3f}   average precision {average_precision_score(y_test, p):.3f}"
          f"   log-loss {log_loss(y_test, p):.3f}   Brier {brier_score_loss(y_test, p):.3f}"
          f"   accuracy {((p >= 0.5) == y_test).mean():.3f}")

# %% tune | Choosing C by cross-validated log-loss
#: A grid search over the penalty strength. Unit 13 covers smarter searches; for one parameter a grid is fine.
from sklearn.model_selection import GridSearchCV
search = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                      {"logisticregression__C": np.logspace(-3, 3, 13)},
                      cv=5, scoring="neg_log_loss").fit(X_train, y_train)
p_cv = search.predict_proba(X_test)[:, 1]
print("chosen C:", round(search.best_params_["logisticregression__C"], 3),
      "  cross-validated log-loss:", round(-search.best_score_, 3))
print(f"test log-loss {log_loss(y_test, p_cv):.3f}   ROC AUC {roc_auc_score(y_test, p_cv):.3f}"
      f"   accuracy {((p_cv >= 0.5) == y_test).mean():.3f}")

# %% nb1 | ROC and precision-recall curves
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for name, p in (("two features", p_small), ("all thirty", p_full)):
    RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax[0])
    PrecisionRecallDisplay.from_predictions(y_test, p, name=name, ax=ax[1])
plt.show()
