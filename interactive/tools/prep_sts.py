# usage: python3 -I tools/prep_sts.py <dir with stsb-en-{train,dev,test}.csv> <output csv> [<glove .gz> <output npz>]
# Cleans the English STS Benchmark (Cer et al. 2017): sentence pairs with a human similarity rating from 0 to 5,
# and (optionally) keeps the pretrained GloVe vectors of the words that occur in it.
import sys, re, gzip, numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
parts = []
for split in ("train", "dev", "test"):
    d = pd.read_csv(f"{src}/stsb-en-{split}.csv", header=None, names=["sentence1", "sentence2", "human_score"], encoding="utf-8").dropna()
    for c in ("sentence1", "sentence2"): d[c] = d[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    d = d[(d.sentence1.str.len() > 0) & (d.sentence2.str.len() > 0) & d.human_score.between(0, 5)]; d.insert(0, "split", split); parts.append(d)
d = pd.concat(parts, ignore_index=True); d.to_csv(dst, index=False)
print(d.split.value_counts().to_dict(), "mean score", round(d.human_score.mean(), 2))
if len(sys.argv) > 4:
    tok = lambda s: re.findall(r"[a-z]+|\d+", s.lower())
    vocab = {t for c in ("sentence1", "sentence2") for s in d[c] for t in tok(s)}; found = {}
    with gzip.open(sys.argv[3], "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            w, rest = line.split(" ", 1)
            if w in vocab: found[w] = np.array(rest.split(), dtype=np.float32)
    words = sorted(found); np.savez_compressed(sys.argv[4], words=np.array(words), vectors=np.stack([found[w] for w in words]).astype(np.float16))
    ntok = sum(len(tok(s)) for c in ("sentence1", "sentence2") for s in d[c]); cov = sum(t in found for c in ("sentence1", "sentence2") for s in d[c] for t in tok(s))
    print(f"{len(vocab)} distinct tokens, {len(words)} with a pretrained vector; {cov / ntok:.1%} of all token occurrences covered")
