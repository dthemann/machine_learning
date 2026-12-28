"""Build one Jupyter notebook per unit from src/uNN.py, execute it, and compare what it prints with the output shown on the course page.
Usage: python3 tools/build_nb.py 01 02 ...   (or 'all');  add --no-run to write the notebooks without executing them."""
import sys, re, json, time, pathlib, nbformat
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_cells import parse
import os; os.environ.pop("MPLBACKEND", None)        # run_cells sets a file backend for itself; the notebooks should draw inline
PARTS = ["Foundations", "Model families", "Tuning and trust", "Structure and time", "Neural networks", "In practice"]

def units():
    js = (ROOT / "site" / "app.js").read_text(); block = js[js.index("C.UNITS = ["):js.index("].map(([id, part, min, t, s, data])")]
    return {m[0]: {"part": int(m[1]), "min": int(m[2]), "title": m[3], "sub": m[4], "data": m[5]} for m in re.findall(r"\['(\d\d)', (\d), (\d+), '((?:[^'\\]|\\.)*)', '((?:[^'\\]|\\.)*)', '((?:[^'\\]|\\.)*)'\]", block)}

def name(u, info): return f"{u}_{re.sub(r'[^a-z0-9]+', '_', info['title'].lower().split(':')[0]).strip('_')}.ipynb"

def build(u, info):
    cells = parse(ROOT / "src" / f"u{u}.py"); nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells.append(nbformat.v4.new_markdown_cell(f"# Unit {int(u)}: {info['title']}\n\n*{info['sub']}*\n\nPart {'I II III IV V VI'.split()[info['part']]}, {PARTS[info['part']]} · about {info['min']} minutes in the course · data: {info['data']}\n\n"
        f"Companion notebook of the interactive Machine Learning Course in the folder `../site` (start it with `python -m http.server --directory site 8000` in the folder above and open http://localhost:8000/#unit-{u}). The code cells are the ones shown in the unit, in the same order. The last cells draw plots that the course shows as live charts. "
        "Run the cells from top to bottom; the data files are read from the `data` folder next to this notebook."))
    for c in cells:
        nb.cells.append(nbformat.v4.new_markdown_cell(f"## {c['title']}" + (f"\n\n{c['md']}" if c["md"] else "")))
        code = nbformat.v4.new_code_cell(c["src"]); code.metadata["course_cell"] = c["id"]; nb.cells.append(code)
    return nb

def execute(nb):
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=3600, kernel_name="python3", record_timing=False, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()

def check(u, nb):
    page = {c["id"]: c["out"] for c in json.loads((ROOT / "site" / "code" / f"u{u}.json").read_text())["cells"]}; problems = []
    norm = lambda s: re.sub(r"\b\d+(\.\d+)? s\b", "<time> s", "\n".join(l.rstrip() for l in s.rstrip().splitlines()))      # run times differ between runs
    for cell in nb.cells:
        if cell.cell_type != "code": continue
        cid = cell.metadata.get("course_cell", ""); out = "".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream" and o.name == "stdout")
        err = "".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream" and o.name == "stderr")
        if err.strip(): problems.append(f"u{u}:{cid} writes to stderr: {err.strip().splitlines()[0][:160]}")
        if any(o.output_type == "error" for o in cell.outputs): problems.append(f"u{u}:{cid} raised an error")
        if cid in page and norm(out) != norm(page[cid]):
            a, b = norm(out).splitlines(), norm(page[cid]).splitlines(); k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            problems.append(f"u{u}:{cid} output differs from the page at line {k + 1}:\n     notebook: {(a[k] if k < len(a) else '<end>')[:150]}\n     page:     {(b[k] if k < len(b) else '<end>')[:150]}")
    return problems

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; run = "--no-run" not in sys.argv; U = units()
    if "--check" in sys.argv:        # compare the stored notebooks with the page without running anything
        bad = [x for u in (sorted(U) if args in ([], ["all"]) else args) for x in check(u, nbformat.read(ROOT / "notebooks" / name(u, U[u]), as_version=4))]
        print("\n".join(bad) if bad else f"ALL CONSISTENT: printed output of the notebooks equals the page output, apart from run times"); sys.exit(1 if bad else 0)
    if args == ["all"]: args = sorted(U)
    bad = []
    for u in args:
        t0 = time.time(); nb = build(u, U[u]); path = ROOT / "notebooks" / name(u, U[u])
        if run: execute(nb)
        nbformat.write(nb, path); p = check(u, nb) if run else []; bad += p
        print(f"u{u} {path.name} {time.time() - t0:.0f}s  {path.stat().st_size // 1024} kB  {'OK' if not p else str(len(p)) + ' PROBLEM(S)'}", flush=True)
        for x in p: print("  ", x, flush=True)
    print("ALL CONSISTENT" if not bad else f"{len(bad)} problem(s)")
