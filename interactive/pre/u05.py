import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from util import *
d = load_breast_cancer(as_frame=True); X = d.data; y = (d.target == 0).astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
test = np.zeros(len(y), int); test[Xte.index] = 1
small = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr[["mean radius", "mean texture"]], ytr)
full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
save("u05", {"radius": r(X["worst radius"], 2), "y": y.tolist(), "test": test.tolist(),
             "yt": yte.tolist(), "p2": r(small.predict_proba(Xte[["mean radius", "mean texture"]])[:, 1], 5), "p30": r(full.predict_proba(Xte)[:, 1], 5)})
# features used by the SVM unit as well: two informative, standardisable features
save("bc2", {"x1": r(X["worst radius"], 2), "x2": r(X["worst concave points"], 4), "mr": r(X["mean radius"], 2), "mt": r(X["mean texture"], 2), "y": y.tolist(), "test": test.tolist()})
