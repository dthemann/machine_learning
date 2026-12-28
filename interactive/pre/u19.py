# Runs the page cells of src/u19.py and exports their results for the charts and labs.
import os, numpy as np, warnings
warnings.simplefilter("ignore")
from util import *
src = (ROOT / "src" / "u19.py").read_text(); src = src[:src.index("# %% nb1")]
os.chdir(ROOT / "notebooks"); ns = {}; exec(compile(src, "u19", "exec"), ns)
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
d = load_digits(); idx = np.arange(len(d.target))
itr, ite = train_test_split(idx, test_size=0.25, stratify=d.target, random_state=0)
ifit, ival = train_test_split(itr, test_size=0.2, stratify=d.target[itr], random_state=0)
assert np.allclose(d.data[ifit] / 16, ns["X_fit"]) and np.allclose(d.data[ival] / 16, ns["X_val"])
out = {"fit": ifit.tolist(), "val": ival.tolist(), "history": r(ns["history"], 4),
       "rates": list(ns["rates"]), "sweep": {o: [round(float(ns["sweep"][o, lr]), 4) for lr in ns["rates"]] for o in ("sgd", "momentum", "adam")},
       "curves": {k: {"train": r(v[:, 0], 5), "val": r(v[:, 1], 4), "acc": r(v[:, 2], 4)} for k, v in ns["curves"].items()},
       "scores": {k: round(float(v), 4) for k, v in ns["scores"].items()}, "test_acc": round(float(ns["accuracy"](ns["net"], ns["Xt"], ns["yt"])), 4)}
for k, v in ns["curves"].items(): print(k, "best epoch", int(v[:, 1].argmin()) + 1, "val", v[:, 1].min().round(4), "final val", v[-1, 1].round(4), "val at 100", v[99, 1].round(4), "acc final", v[-1, 2].round(3), "acc best", v[:, 2].max().round(3))
save("u19", out)
