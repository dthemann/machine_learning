# usage: python3 -I tools/prep_glove.py <glove-wiki-gigaword-50.gz> <sms_spam.csv> <out.npz>
# Keeps the pretrained 50-dimensional GloVe vectors (Pennington, Socher and Manning 2014; Wikipedia + Gigaword, 6 billion tokens)
# for the words that occur in the SMS data, so that the notebooks run without the 69 MB download.
import sys, gzip, re, numpy as np, pandas as pd
src, sms, dst = sys.argv[1:4]
tok = lambda s: re.findall(r"[a-z]+|\d+|[£$!?]", s.lower())
texts = pd.read_csv(sms)["text"].astype(str)
vocab = sorted({t for s in texts for t in tok(s)})
want = set(vocab); found = {}
with gzip.open(src, "rt", encoding="utf-8") as f:
    f.readline()
    for line in f:
        w, rest = line.split(" ", 1)
        if w in want: found[w] = np.array(rest.split(), dtype=np.float32)
words = sorted(found)
np.savez_compressed(dst, words=np.array(words), vectors=np.stack([found[w] for w in words]).astype(np.float16))
ntok = sum(len(tok(s)) for s in texts); cov = sum(t in found for s in texts for t in tok(s))
print(f"{len(vocab)} distinct tokens in the messages, {len(words)} with a pretrained vector; {cov / ntok:.1%} of all token occurrences covered")
print("examples without a vector:", [w for w in vocab if w not in found][:40])
