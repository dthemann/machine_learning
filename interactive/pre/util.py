"""Shared helpers for the precompute scripts (run from anywhere; paths are absolute)."""
import json, pathlib, numpy as np, pandas as pd, warnings
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "data"
OUT = ROOT / "site" / "data"
OUT.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")


def r(a, nd=4):
    """Round arrays / nested lists to nd significant decimals and convert to plain Python."""
    a = np.asarray(a, dtype=float)
    return np.round(a, nd).tolist()


def save(name, obj):
    def default(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(obj, default=default, separators=(",", ":"), ensure_ascii=False))
    print(f"saved {p.name}: {p.stat().st_size/1e3:.1f} kB")


def penguins():
    pg = pd.read_csv(DATA / "penguins.csv").dropna().reset_index(drop=True)
    pg["y"] = pg.species.map({"Adelie": 0, "Chinstrap": 1, "Gentoo": 2})
    return pg
