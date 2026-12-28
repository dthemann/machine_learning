# %% setup | Imports and data
import numpy as np, pandas as pd
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import confusion_matrix, precision_score, recall_score, log_loss

penguins = pd.read_csv("data/penguins.csv").dropna()
Xp = penguins[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
yp = penguins["species"]
sms = pd.read_csv("data/sms_spam.csv")
print("penguins:", Xp.shape, "  messages:", len(sms), "  spam share:", round((sms.label == "spam").mean(), 3))

# %% gauss | Three Gaussian classifiers and logistic regression on the penguins
#: The three generative models differ only in what they assume about the covariance of each class.
cv = StratifiedKFold(10, shuffle=True, random_state=0)
for name, model in (("Gaussian naive Bayes", GaussianNB()),
                    ("LDA", LinearDiscriminantAnalysis()),
                    ("QDA", QuadraticDiscriminantAnalysis()),
                    ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))):
    acc = cross_val_score(model, Xp, yp, cv=cv)
    print(f"{name:<22} 10-fold accuracy {acc.mean():.3f}")

# %% spam | Naive Bayes on word counts
#: CountVectorizer turns each message into a vector of word counts; min_df=2 drops words that occur in a single message.
X_train, X_test, y_train, y_test = train_test_split(sms["text"], (sms["label"] == "spam").astype(int),
                                                    test_size=0.25, stratify=sms["label"], random_state=0)
nb = make_pipeline(CountVectorizer(min_df=2), MultinomialNB(alpha=1.0)).fit(X_train, y_train)
pred = nb.predict(X_test)
print("vocabulary size:", len(nb[0].vocabulary_))
print("confusion matrix (rows: ham, spam):"); print(confusion_matrix(y_test, pred))
print(f"spam precision {precision_score(y_test, pred):.3f}   spam recall {recall_score(y_test, pred):.3f}")

# %% words | Which words carry the evidence?
#: The model's evidence for a word is the log of how much more often it appears in spam than in ham.
words = np.array(nb[0].get_feature_names_out())
ratio = nb[1].feature_log_prob_[1] - nb[1].feature_log_prob_[0]
order = np.argsort(ratio)
print("most spam-like:", ", ".join(f"{words[i]} ({ratio[i]:+.1f})" for i in order[-8:][::-1]))
print("most ham-like: ", ", ".join(f"{words[i]} ({ratio[i]:+.1f})" for i in order[:8]))
msg = ["Congratulations, you have won a free prize! Call now to claim",
       "Are we still meeting for lunch tomorrow?",
       "Call me when you are free tonight"]
for m, p in zip(msg, nb.predict_proba(msg)[:, 1]):
    print(f"P(spam) = {p:.4f}   {m}")

# %% proba | Good ranking, overconfident probabilities
#: Naive Bayes multiplies the evidence of every word as if the words were independent. Correlated words are counted twice.
lr = make_pipeline(CountVectorizer(min_df=2), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
for name, m in (("naive Bayes", nb), ("logistic regression", lr)):
    p = m.predict_proba(X_test)[:, 1]
    wrong = (p >= 0.5) != y_test
    conf = np.maximum(p, 1 - p)
    print(f"{name:<20} accuracy {1 - wrong.mean():.3f}   log-loss {log_loss(y_test, p):.3f}"
          f"   errors: {wrong.sum()}, of which made with more than 95% confidence: {(conf[wrong] > 0.95).sum()}")

# %% nb1 | Smoothing: how alpha changes accuracy
import matplotlib.pyplot as plt
alphas = [0.001, 0.01, 0.1, 0.3, 1, 3, 10]
scores = [cross_val_score(make_pipeline(CountVectorizer(min_df=2), MultinomialNB(alpha=a)), X_train, y_train,
                          cv=5, scoring="neg_log_loss").mean() for a in alphas]
plt.semilogx(alphas, -np.array(scores), marker="o"); plt.xlabel("alpha"); plt.ylabel("5-fold log-loss"); plt.show()
