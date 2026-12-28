# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV

penguins = pd.read_csv("data/penguins.csv").dropna()
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
Xp, yp = penguins[features], penguins["species"]
Xp_train, Xp_test, yp_train, yp_test = train_test_split(Xp, yp, test_size=0.25, stratify=yp, random_state=0)

churn = pd.read_csv("data/telco_churn.csv")
churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"], errors="coerce").fillna(0)
yc = (churn["Churn"] == "Yes").astype(int)
Xc = pd.get_dummies(churn.drop(columns=["customerID", "Churn"]), drop_first=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
print("penguins:", Xp_train.shape, "  churn:", Xc_train.shape, "  churn rate:", round(yc.mean(), 3))

# %% rules | A depth-3 tree is a set of rules you can read
#: No scaling, no encoding of units: a tree only compares one feature with one threshold at a time.
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xp_train, yp_train)
print(export_text(tree, feature_names=features, decimals=1))
print("leaves:", tree.get_n_leaves(), "  training accuracy:", round(tree.score(Xp_train, yp_train), 3),
      "  test accuracy:", round(tree.score(Xp_test, yp_test), 3))

# %% depth | An unrestricted tree memorises the training data
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for depth in (1, 2, 3, 5, 8, None):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xc_train, yc_train)
    auc = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=0), Xc_train, yc_train, cv=cv, scoring="roc_auc").mean()
    print(f"max_depth {str(depth):<5} leaves {t.get_n_leaves():>4}   training accuracy {t.score(Xc_train, yc_train):.3f}"
          f"   5-fold accuracy {cross_val_score(t, Xc_train, yc_train, cv=cv).mean():.3f}   5-fold AUC {auc:.3f}")

# %% prune | Cost-complexity pruning: grow fully, then cut back
#: ccp_alpha is the price per leaf. The pruning path lists every alpha at which the optimal subtree changes; cross-validation picks one.
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xc_train, yc_train)
alphas = np.unique(np.round(path.ccp_alphas[path.ccp_alphas > 0], 6))
candidates = np.quantile(alphas, np.linspace(0.5, 1, 25))          # the upper half: small trees
search = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": candidates}, cv=cv, scoring="roc_auc").fit(Xc_train, yc_train)
best = search.best_estimator_
print("distinct alphas on the path:", len(alphas))
print("chosen ccp_alpha:", round(search.best_params_["ccp_alpha"], 5), "  leaves:", best.get_n_leaves(),
      "  5-fold AUC:", round(search.best_score_, 3), "  test accuracy:", round(best.score(Xc_test, yc_test), 3))
top = pd.Series(best.feature_importances_, index=Xc.columns).sort_values(ascending=False).head(4)
print("largest impurity-based importances:", top.round(3).to_dict())

# %% unstable | The same algorithm on three resamples of the same data
#: Bootstrap samples differ in about a third of their rows. A single tree can change its structure completely.
rng = np.random.default_rng(1)
for run in range(3):
    idx = rng.integers(0, len(Xc_train), len(Xc_train))
    t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xc_train.iloc[idx], yc_train.iloc[idx])
    used = [Xc.columns[f] for f in t.tree_.feature[:3] if f >= 0]
    print(f"resample {run + 1}: root and its children split on {used}")

# %% nb1 | Draw the tree
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
plt.figure(figsize=(13, 5))
plot_tree(tree, feature_names=features, class_names=list(tree.classes_), filled=True, rounded=True, fontsize=9)
plt.show()
