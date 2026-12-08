"""Datasets shared by several units' labs."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from util import *

pg = penguins()
tr, te = train_test_split(np.arange(len(pg)), test_size=0.25, stratify=pg.y, random_state=0)
test = np.zeros(len(pg), int); test[te] = 1
save("penguins", {
    "names": ["Adelie", "Chinstrap", "Gentoo"], "y": pg.y.tolist(), "test": test.tolist(),
    "bl": pg.bill_length_mm.tolist(), "bd": pg.bill_depth_mm.tolist(), "fl": pg.flipper_length_mm.astype(int).tolist(),
    "bm": pg.body_mass_g.astype(int).tolist(), "sex": (pg.sex == "male").astype(int).tolist(),
    "island": pg.island.map({"Biscoe": 0, "Dream": 1, "Torgersen": 2}).tolist(), "islands": ["Biscoe", "Dream", "Torgersen"]})
print("penguins", len(pg), "train", len(tr), "test", len(te))
