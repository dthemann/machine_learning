import numpy as np, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from util import *
d = load_diabetes(as_frame=True, scaled=False); X, y = d.data, d.target
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0)
test = np.zeros(len(y), int); test[te] = 1
Xs = StandardScaler().fit(X.iloc[tr]); Z = Xs.transform(X.iloc[tr]); yt = y.iloc[tr].values
rng = np.random.default_rng(0); B = []
for b in range(1000):
    i = rng.integers(0, len(tr), len(tr)); B.append(LinearRegression().fit(Z[i], yt[i]).coef_)
B = np.array(B); coef = LinearRegression().fit(Z, yt).coef_
names = {"age": "age", "sex": "sex", "bmi": "body-mass index", "bp": "blood pressure", "s1": "s1 total cholesterol", "s2": "s2 LDL", "s3": "s3 HDL", "s4": "s4 cholesterol / HDL", "s5": "s5 log triglycerides", "s6": "s6 blood sugar"}
save("diabetes", {"cols": list(X.columns), "names": [names[c] for c in X.columns], "X": r(X.values, 4), "y": y.astype(int).tolist(), "test": test.tolist(), "bad": int(te[0]),
                  "coef": r(coef, 2), "lo": r(np.percentile(B, 2.5, axis=0), 2), "hi": r(np.percentile(B, 97.5, axis=0), 2)})
print(dict(zip(X.columns, zip(np.round(coef,1), np.round(np.percentile(B,2.5,axis=0),1), np.round(np.percentile(B,97.5,axis=0),1)))))
