"""List the formula cards of all units in site/data/formulas.json (shown on the page "How to read the formulas").
Usage: python tools/formula_index.py      Run it after adding or renaming a formula card."""
import json, pathlib, re, html
ROOT = pathlib.Path(__file__).resolve().parents[1]
out = []
for path in sorted((ROOT / "site" / "units").glob("u[0-9][0-9].html")):
    cards = re.findall(r'<div class="fx"[^>]*>\s*(?:<h4>(.*?)</h4>)?', path.read_text(encoding="utf-8"), re.S)
    for no, title in enumerate(cards, 1):
        out.append({"unit": path.stem[1:], "no": no, "title": html.unescape(re.sub(r"<[^>]+>", "", title)).strip() or f"Formula {no}"})
(ROOT / "site" / "data" / "formulas.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(len(out), "formula cards in", len({o["unit"] for o in out}), "units")
