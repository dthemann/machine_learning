"""Download the sentence pairs of the STS Benchmark (Cer and others, 2017) that unit 20 uses.

The sentence texts are not stored in this repository: the benchmark is a collection of several corpora,
and the text of each corpus has terms of its own. The ratings and everything computed from them are stored.
This script fetches the English files once from the stsb_multi_mt repository and writes

  notebooks/data/sts.csv      all 8,628 pairs; read by the last code cell of unit 20
  site/data/u20_sts.json      the 1,379 test pairs; shown when you point at a dot in the last lab of unit 20

Usage:  python tools/fetch_sts.py
Both files are listed in .gitignore. The cleaning steps are the same as in tools/prep_sts.py.
"""
import json, pathlib, sys, tempfile, urllib.request
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/PhilipMay/stsb-multi-mt/main/data/stsb-en-{}.csv"


def download(folder):
    for split in ("train", "dev", "test"):
        url = BASE.format(split)
        print("downloading", url)
        with urllib.request.urlopen(url, timeout=60) as response:
            (folder / f"stsb-en-{split}.csv").write_bytes(response.read())


def clean(folder):
    parts = []
    for split in ("train", "dev", "test"):
        d = pd.read_csv(folder / f"stsb-en-{split}.csv", header=None, names=["sentence1", "sentence2", "human_score"], encoding="utf-8").dropna()
        for c in ("sentence1", "sentence2"):
            d[c] = d[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        d = d[(d.sentence1.str.len() > 0) & (d.sentence2.str.len() > 0) & d.human_score.between(0, 5)]
        d.insert(0, "split", split)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        download(pathlib.Path(tmp))
        d = clean(pathlib.Path(tmp))
    out = ROOT / "notebooks" / "data" / "sts.csv"
    d.to_csv(out, index=False)
    print(f"wrote {out.relative_to(ROOT)}: {len(d):,} pairs", d.split.value_counts().to_dict())

    test = d[d.split == "test"]
    stored = json.loads((ROOT / "site" / "data" / "u20.json").read_text(encoding="utf-8"))["sts"]["human"]
    if len(test) != len(stored) or any(abs(a - b) > 0.006 for a, b in zip(test.human_score, stored)):
        sys.exit("The downloaded test pairs do not match the ratings stored in site/data/u20.json. "
                 "The source files have changed; the course page keeps working without the sentence texts.")
    page = ROOT / "site" / "data" / "u20_sts.json"
    page.write_text(json.dumps({"s1": test.sentence1.tolist(), "s2": test.sentence2.tolist()}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {page.relative_to(ROOT)}: {len(test):,} test pairs, same order as the stored ratings")
