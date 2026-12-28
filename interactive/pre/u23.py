"""Unit 23, the capstone: the logistic-regression churn model of the unit, scored on the 1,761 test customers.
Writes site/data/u23.json with one entry per test customer (probability, outcome, monthly charge, contract, senior, tenure)."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from util import *
c = pd.read_csv(DATA / "telco_churn.csv").drop(columns="customerID"); c["TotalCharges"] = pd.to_numeric(c["TotalCharges"], errors="coerce").fillna(0)
y = (c.pop("Churn") == "Yes").astype(int).to_numpy()
Xtr, Xte, ytr, yte = train_test_split(c, y, test_size=0.25, stratify=y, random_state=0)
prep = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")), (StandardScaler(), make_column_selector(dtype_include="number")))
p = make_pipeline(prep, LogisticRegression(max_iter=3000)).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
K = {"Month-to-month": 0, "One year": 1, "Two year": 2}
out = {"p": [round(float(v), 5) for v in p], "y": "".join(map(str, yte)), "monthly": Xte.MonthlyCharges.round(2).tolist(),
       "contract": "".join(str(K[v]) for v in Xte.Contract), "senior": "".join(map(str, Xte.SeniorCitizen)), "tenure": Xte.tenure.astype(int).tolist()}
v = 12 * Xte.MonthlyCharges.to_numpy(); ev = p * 0.3 * v - 50
print("test customers", len(p), "positive EV", int((ev > 0).sum()), "profit", round(float((yte * (ev > 0) * 0.3 * v).sum() - 50 * (ev > 0).sum())))
save("u23", out)
