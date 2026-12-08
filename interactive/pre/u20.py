# Runs the page cells of src/u20.py and exports their results for the charts and labs.
import os, numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from util import *
src = (ROOT / "src" / "u20.py").read_text(); src = src[:src.index("# %% nb1")]
os.chdir(ROOT / "notebooks"); ns = {}; exec(compile(src, "u20", "exec"), ns)
curve, sts, scores = ns["curve"], ns["sts"], ns["scores"]
from scipy.stats import spearmanr
M = ["TF-IDF + logistic regression", "scratch", "probe", "finetune", "lora"]; g = curve.groupby("labelled")
out = {"sizes": [int(v) for v in ns["sizes"]], "methods": M, "mean": {m: r(g[m].mean().values, 4) for m in M}, "lo": {m: r(g[m].min().values, 4) for m in M}, "hi": {m: r(g[m].max().values, 4) for m in M},
       "rate_sweep": {str(k): round(float(v), 4) for k, v in ns["rate_sweep"].items()}, "rank_sweep": {str(k): round(float(v), 4) for k, v in ns["rank_sweep"].items()}, "best_rate": ns["best_rate"], "best_rank": int(ns["best_rank"]),
       "vocab": int(len(ns["pretrained"])), "spam_share": round(float(ns["test"].spam.mean()), 4),
       "sts": {"human": r(sts.human_score.values, 2), "f1": r(np.array(scores["token F1"]), 3), "rl": r(np.array(scores["ROUGE-L"]), 3), "bleu": r(np.array(scores["BLEU"]), 3),
               "rho": {k: round(float(spearmanr(v, sts.human_score)[0]), 3) for k, v in scores.items()}}}
save("u20", out)
save("u20_sts", {"s1": sts.sentence1.tolist(), "s2": sts.sentence2.tolist()})       # the sentence texts: optional for the page, not stored in the repository
d = sts.assign(f1=scores["token F1"], rl=scores["ROUGE-L"], bleu=scores["BLEU"]).reset_index(drop=True); d["len"] = d.sentence1.str.len() + d.sentence2.str.len()
short = d[(d.len < 130)]
pd.set_option("display.width", 250, "display.max_colwidth", 80)
print("HIGH overlap, LOW human:"); print(short[(short.human_score <= 1.5)].nlargest(14, "f1")[["sentence1", "sentence2", "human_score", "f1"]].to_string())
print("LOW overlap, HIGH human:"); print(short[(short.human_score >= 4.2)].nsmallest(14, "f1")[["sentence1", "sentence2", "human_score", "f1"]].to_string())
