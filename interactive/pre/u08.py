import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from util import *
sms = pd.read_csv(DATA / "sms_spam.csv"); y = (sms.label == "spam").astype(int)
Xtr, Xte, ytr, yte = train_test_split(sms.text, y, test_size=0.25, stratify=sms.label, random_state=0)
cv = CountVectorizer(min_df=2); M = cv.fit_transform(Xtr); words = cv.get_feature_names_out()
s = np.asarray(M[ytr.values == 1].sum(0)).ravel(); h = np.asarray(M[ytr.values == 0].sum(0)).ravel()
save("u08", {"w": words.tolist(), "s": s.tolist(), "h": h.tolist(), "nspam": int(ytr.sum()), "nham": int((1 - ytr).sum())})
nb = MultinomialNB().fit(M, ytr)
for m in ["Congratulations, you have won a free prize! Call now to claim", "Are we still meeting for lunch tomorrow?", "Call me when you are free tonight", "Hi, the meeting moved to 3 pm, see you there"]:
    print(round(float(nb.predict_proba(cv.transform([m]))[0, 1]), 6), m)
