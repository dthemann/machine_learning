"""Reference values from scikit-learn for the JavaScript implementations in site/ml.js."""
import json, numpy as np, pandas as pd, pathlib
from sklearn import datasets, linear_model, neighbors, tree, ensemble, naive_bayes, discriminant_analysis, svm, cluster, metrics
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
R = pathlib.Path(__file__).resolve().parents[1]
out = {}
pg = pd.read_csv(R / "notebooks/data/penguins.csv").dropna()
Xp = StandardScaler().fit_transform(pg[["bill_length_mm", "bill_depth_mm"]].values)
yp = pg.species.map({"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}).values
tr, te = train_test_split(np.arange(len(yp)), test_size=0.25, stratify=yp, random_state=0)
out["peng"] = {"X": Xp.round(6).tolist(), "y": yp.tolist(), "tr": tr.tolist(), "te": te.tolist()}

d = datasets.load_diabetes()
out["diab"] = {"X": d.data.round(8).tolist(), "y": d.target.tolist(),
               "ridge": linear_model.Ridge(alpha=0.5).fit(d.data, d.target).coef_.tolist(),
               "lasso": linear_model.Lasso(alpha=0.5, tol=1e-10, max_iter=100000).fit(d.data, d.target).coef_.tolist()}

bc = datasets.load_breast_cancer()
Xb = StandardScaler().fit_transform(bc.data[:, [20, 27]])  # worst radius, worst concave points
yb = 1 - bc.target  # 1 = malignant
lr = linear_model.LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(Xb, yb)
s_rbf = svm.SVC(C=1.0, gamma=0.5, tol=1e-5).fit(Xb, yb)
s_lin = svm.SVC(C=1.0, kernel="linear", tol=1e-5).fit(Xb, yb)
out["bc"] = {"X": Xb.round(6).tolist(), "y": yb.tolist(), "lr_w": lr.coef_[0].tolist(), "lr_b": float(lr.intercept_[0]),
             "svm_rbf": s_rbf.decision_function(Xb[:40]).tolist(), "svm_rbf_nsv": int(s_rbf.n_support_.sum()),
             "svm_lin": s_lin.decision_function(Xb[:40]).tolist(), "svm_lin_nsv": int(s_lin.n_support_.sum()),
             "auc": metrics.roc_auc_score(yb, lr.decision_function(Xb)), "ap": metrics.average_precision_score(yb, lr.decision_function(Xb)),
             "scores": lr.decision_function(Xb).round(8).tolist()}

Xtr, Xte, ytr, yte = Xp[tr], Xp[te], yp[tr], yp[te]
mlr = linear_model.LogisticRegression(C=1.0, tol=1e-10, max_iter=2000).fit(Xtr, ytr)
out["peng"]["lr_proba"] = mlr.predict_proba(Xte[:20]).tolist()
out["peng"]["knn5"] = neighbors.KNeighborsClassifier(5).fit(Xtr, ytr).score(Xte, yte)
out["peng"]["knn15d"] = neighbors.KNeighborsClassifier(15, weights="distance").fit(Xtr, ytr).score(Xte, yte)
out["peng"]["knn9m"] = neighbors.KNeighborsClassifier(9, p=1).fit(Xtr, ytr).score(Xte, yte)
t3 = tree.DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
out["peng"]["tree3_pred"] = t3.predict(Xp).tolist(); out["peng"]["tree3_leaves"] = int(t3.get_n_leaves())
tf = tree.DecisionTreeClassifier(random_state=0, min_samples_leaf=3, criterion="entropy").fit(Xtr, ytr)
out["peng"]["treeE_pred"] = tf.predict(Xp).tolist(); out["peng"]["treeE_leaves"] = int(tf.get_n_leaves())
rf = ensemble.RandomForestClassifier(200, max_features=1, oob_score=True, random_state=0).fit(Xtr, ytr)
out["peng"]["rf_acc"] = rf.score(Xte, yte); out["peng"]["rf_oob"] = 1 - rf.oob_score_
gb = ensemble.GradientBoostingClassifier(n_estimators=40, learning_rate=0.1, max_depth=2, random_state=0).fit(Xtr, ytr)
out["peng"]["gbc_proba"] = gb.predict_proba(Xte[:20]).tolist(); out["peng"]["gbc_acc"] = gb.score(Xte, yte)
for name, m in [("nb", naive_bayes.GaussianNB()), ("lda", discriminant_analysis.LinearDiscriminantAnalysis()), ("qda", discriminant_analysis.QuadraticDiscriminantAnalysis())]:
    out["peng"][name] = m.fit(Xtr, ytr).predict_proba(Xte[:20]).tolist()
km = cluster.KMeans(3, n_init=20, random_state=0).fit(Xp)
out["peng"]["km_inertia"] = float(km.inertia_); out["peng"]["km_lab"] = km.labels_.tolist()
out["peng"]["sil"] = float(metrics.silhouette_score(Xp, km.labels_)); out["peng"]["ari"] = float(metrics.adjusted_rand_score(yp, km.labels_))
db = cluster.DBSCAN(eps=0.3, min_samples=6).fit(Xp)
out["peng"]["db_lab"] = db.labels_.tolist(); out["peng"]["db_core"] = db.core_sample_indices_.tolist()

bk = pd.read_csv(R / "notebooks/data/bike_day.csv")
xb, ybk = bk[["temp_c"]].values, bk.rentals.values.astype(float)
g = ensemble.GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=2, random_state=0).fit(xb, ybk)
grid = np.linspace(-5, 32, 60)
out["bike"] = {"x": xb[:, 0].tolist(), "y": ybk.tolist(), "grid": grid.tolist(), "gbr": g.predict(grid.reshape(-1, 1)).tolist(),
               "gbr10": list(g.staged_predict(grid.reshape(-1, 1)))[9].tolist()}
json.dump(out, open(R / "test/ref.json", "w"))
print("ref written", {k: list(v)[:4] for k, v in out.items()})
