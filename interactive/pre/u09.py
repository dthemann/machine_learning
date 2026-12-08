import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_validate
from util import *
d = load_breast_cancer(as_frame=True); X = d.data; y = (d.target == 0).astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
Cs = np.logspace(-2, 3, 11); Gs = np.logspace(-5, 1, 13)
cv, trn, nsv, tst = [], [], [], []
for C in Cs:
    a, b, c, e = [], [], [], []
    for g in Gs:
        m = make_pipeline(StandardScaler(), SVC(C=C, gamma=g)); r_ = cross_validate(m, Xtr, ytr, cv=5, return_train_score=True)
        m.fit(Xtr, ytr); a.append(r_["test_score"].mean()); b.append(r_["train_score"].mean()); c.append(int(m[-1].n_support_.sum())); e.append(m.score(Xte, yte))
    cv.append(a); trn.append(b); nsv.append(c); tst.append(e)
save("u09", {"C": r(Cs, 4), "gamma": r(Gs, 6), "cv": r(cv, 4), "train": r(trn, 4), "nsv": nsv, "test": r(tst, 4), "ntrain": len(Xtr)})
cv = np.array(cv); i, j = np.unravel_index(cv.argmax(), cv.shape); print("best", Cs[i], Gs[j], cv[i, j], "nsv", nsv[i][j])
