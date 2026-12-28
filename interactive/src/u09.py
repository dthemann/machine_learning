# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC, LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

data = load_breast_cancer(as_frame=True)
X, y = data.data, (data.target == 0).astype(int)        # 1 = malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print(X_train.shape, X_test.shape)

# %% two | The margin on two features: what C does
#: A small C tolerates points inside the margin and keeps it wide; a large C narrows the margin to classify more training points correctly.
two = ["worst radius", "worst concave points"]
for C in (0.01, 1, 100):
    svm = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X_train[two], y_train)
    width = 2 / np.linalg.norm(svm[-1].coef_)
    print(f"C={C:<6} margin width {width:.2f} sd   support vectors {svm[-1].n_support_.sum():>3}"
          f"   training accuracy {svm.score(X_train[two], y_train):.3f}   test accuracy {svm.score(X_test[two], y_test):.3f}")

# %% scale | Kernels on all thirty features, with and without scaling
for name, model in (("linear, scaled", make_pipeline(StandardScaler(), SVC(kernel="linear"))),
                    ("RBF, scaled", make_pipeline(StandardScaler(), SVC(kernel="rbf"))),
                    ("RBF, not scaled", SVC(kernel="rbf"))):
    acc = cross_val_score(model, X_train, y_train, cv=5)
    print(f"{name:<16} 5-fold accuracy {acc.mean():.3f}")

# %% grid | Tune C and gamma together on a logarithmic grid
#: gamma="scale" (the default) equals 1 / (number of features x variance of X); after standardising thirty features that is 1/30.
grid = {"svc__C": np.logspace(-2, 3, 6), "svc__gamma": np.logspace(-4, 0, 5)}
search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=5).fit(X_train, y_train)
table = pd.DataFrame(search.cv_results_).pivot(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")
print("5-fold accuracy; rows: C, columns: gamma")
print(table.round(3).to_string())
best = search.best_estimator_
print("best:", {k.split("__")[1]: float(v) for k, v in search.best_params_.items()},
      " CV accuracy", round(search.best_score_, 3), " test accuracy", round(search.score(X_test, y_test), 3),
      " support vectors", int(best[-1].n_support_.sum()), "of", len(X_train))

# %% score | An SVM returns distances, not probabilities
#: decision_function gives the signed distance to the boundary in margin units. Probabilities need an extra calibration step (unit 14).
scores = best.decision_function(X_test.iloc[:5])
print("signed scores of five test tumours:", scores.round(2))
print("predicted classes:                 ", best.predict(X_test.iloc[:5]), " actual:", y_test.iloc[:5].to_numpy())

# %% nb1 | Decision regions on two features
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, (g, C) in zip(ax, ((0.05, 1), (1, 1), (30, 1))):
    m = make_pipeline(StandardScaler(), SVC(gamma=g, C=C)).fit(X_train[two], y_train)
    DecisionBoundaryDisplay.from_estimator(m, X_train[two], response_method="decision_function", alpha=0.4, ax=a)
    a.scatter(X_train[two[0]], X_train[two[1]], c=y_train, s=8); a.set_title(f"gamma = {g}")
plt.show()
