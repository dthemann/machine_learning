"""Copy KaTeX into site/vendor/katex as two files, so that formulas render offline and inside a hosted page.

Usage:  npm pack katex && tar xzf katex-*.tgz && python tools/vendor_katex.py package
Writes katex.min.js unchanged and katex.css with the needed fonts embedded as data URIs (woff2 only).
Fonts for \\mathfrak, \\mathsf, \\mathscr and \\texttt are left out; the course does not use them.
"""
import base64, json, pathlib, re, sys
src = pathlib.Path(sys.argv[1]) / "dist"
out = pathlib.Path(__file__).resolve().parents[1] / "site" / "vendor" / "katex"
out.mkdir(parents=True, exist_ok=True)
KEEP = ("AMS", "Caligraphic", "Main", "Math", "Size1", "Size2", "Size3", "Size4")
css = (src / "katex.min.css").read_text(encoding="utf-8")

def face(m):
    block = m.group(0)
    name = re.search(r"fonts/(KaTeX_[\w-]+)\.woff2", block).group(1)
    if not any(name.startswith("KaTeX_" + k) for k in KEEP):
        return ""
    data = base64.b64encode((src / "fonts" / f"{name}.woff2").read_bytes()).decode()
    return re.sub(r"src:[^}]*", f"src:url(data:font/woff2;base64,{data}) format('woff2')", block)

css = re.sub(r"@font-face\{[^}]*\}", face, css)
(out / "katex.css").write_text(css, encoding="utf-8")
(out / "katex.min.js").write_bytes((src / "katex.min.js").read_bytes())
version = json.loads((src.parent / "package.json").read_text())["version"]
(out / "LICENSE.txt").write_text(f"KaTeX {version}, https://katex.org, copied from the npm package by tools/vendor_katex.py.\nkatex.css is the distributed style sheet with the fonts embedded.\n\n" + (src.parent / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8")
print("KaTeX", version, {p.name: p.stat().st_size for p in sorted(out.iterdir())}, "font faces kept:", css.count("@font-face"))
