# %% setup | Imports and data
#: Every notebook in this course reads its data from the `data/` folder next to it, so it runs offline.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

penguins = pd.read_csv("data/penguins.csv").dropna()
X = penguins[["bill_length_mm", "bill_depth_mm"]]
y = penguins["species"]
print(X.shape, y.value_counts().to_dict())

# %% split | Hold out a test set, then score a baseline
#: The test set is put aside before anything else happens. `stratify=y` keeps the species proportions equal in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("training rows:", len(X_train), "  test rows:", len(X_test))
print("baseline, always the most frequent species:",
      round(baseline.score(X_test, y_test), 3))

# %% fit | Three k-NN models of different flexibility
#: The pipeline standardises the two features with statistics from the training rows only, then fits k-NN.
for k in (1, 7, 150):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    model.fit(X_train, y_train)
    print(f"k={k:<4} training accuracy {model.score(X_train, y_train):.3f}"
          f"   test accuracy {model.score(X_test, y_test):.3f}")

# %% resplit | How much does the test score depend on the split?
#: Same model, 200 different random splits. The spread is the noise in a single 84-bird test set.
scores = []
for seed in range(200):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(7)).fit(Xa, ya)
    scores.append(m.score(Xb, yb))
print(f"200 splits: mean {np.mean(scores):.3f}  min {np.min(scores):.3f}"
      f"  max {np.max(scores):.3f}  sd {np.std(scores):.3f}")

# %% nb1 | Draw the decision regions
#: scikit-learn can draw the same kind of map as the lab on the course page.
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
codes = y_train.astype("category").cat.codes
for ax, k in zip(axes, (1, 7, 150)):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_train, y_train)
    DecisionBoundaryDisplay.from_estimator(model, X_train, response_method="predict", alpha=0.3, ax=ax)
    ax.scatter(X_train.iloc[:, 0], X_train.iloc[:, 1], c=codes, s=12)
    ax.set_title(f"k = {k}")
plt.show()
