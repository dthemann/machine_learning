"""Execute src/uNN.py cell files and capture real output.
Cell header:  # %% id | Title      (id starting with 'nb' = notebook-only, not shown on the page)
Notebook prose: lines starting with '#: ' directly under the header.
Usage: python tools/run_cells.py 07 [08 ...]   (or 'all')
Writes site/code/uNN.json = {"cells":[{"id","title","src","out"}]}"""
import sys, io, os, re, json, time, pathlib, contextlib, warnings, traceback
ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")


def parse(path):
    cells, cur = [], None
    for line in path.read_text().splitlines():
        m = re.match(r"# %%\s*([\w-]+)\s*\|\s*(.*)", line)
        if m:
            cur = {"id": m.group(1), "title": m.group(2).strip(), "md": [], "src": []}
            cells.append(cur)
        elif cur is None:
            continue
        elif line.startswith("#: ") and not cur["src"]:
            cur["md"].append(line[3:])
        else:
            cur["src"].append(line)
    for c in cells:
        c["src"] = "\n".join(c["src"]).strip("\n")
        c["md"] = " ".join(c["md"])
    return cells


def run(unit, quiet=False):
    path = ROOT / "src" / f"u{unit}.py"
    cells = parse(path)
    ns = {"__name__": "__main__"}
    os.chdir(ROOT / "notebooks")
    out_cells = []
    for c in cells:
        buf = io.StringIO()
        t0 = time.time()
        with contextlib.redirect_stdout(buf), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                exec(compile(c["src"], f"u{unit}:{c['id']}", "exec"), ns)
            except Exception:
                print(buf.getvalue()); traceback.print_exc(); sys.exit(f"FAILED u{unit}:{c['id']}")
        dt = time.time() - t0
        out = "\n".join(l.rstrip() for l in buf.getvalue().rstrip().splitlines())
        wm = sorted({f"{x.category.__name__}: {str(x.message)[:110]}" for x in w})
        if not quiet:
            print(f"--- u{unit}:{c['id']} ({dt:.1f}s) {c['title']}")
            if out: print(out)
            for x in wm[:4]: print("   [warn]", x)
        if not c["id"].startswith("nb"):
            out_cells.append({"id": c["id"], "title": c["title"], "src": c["src"], "out": out})
    (ROOT / "site" / "code").mkdir(parents=True, exist_ok=True)
    (ROOT / "site" / "code" / f"u{unit}.json").write_text(json.dumps({"cells": out_cells}, ensure_ascii=False))
    import matplotlib.pyplot as plt; plt.close("all")


if __name__ == "__main__":
    args = sys.argv[1:]
    quiet = "-q" in args; args = [a for a in args if a != "-q"]
    if args == ["all"]:
        args = sorted(p.stem[1:] for p in (ROOT / "src").glob("u[0-9][0-9].py"))
    for u in args:
        run(u, quiet)
        if quiet: print(f"u{u} ok")
