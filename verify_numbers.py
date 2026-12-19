"""Check that the paper and site use only generated numbers.

1. Regenerates paper/numbers.tex from data/ and fails if it differs from the committed copy.
2. Fails if paper.tex uses a macro that numbers.tex does not define.
3. Fails if a percentage in the paper body is a literal rather than a macro, except
   pre-registered thresholds and values quoted from cited sources (ALLOWED).
4. Fails if a site number is not in site/numbers.json.
Run: python3 verify_numbers.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
tex = (ROOT / "paper" / "paper.tex").read_text()
committed = (ROOT / "paper" / "numbers.tex").read_text()

subprocess.run([sys.executable, str(ROOT / "paper" / "gen_numbers.py")], check=True, capture_output=True)
fresh = (ROOT / "paper" / "numbers.tex").read_text()
errors = []
if fresh != committed:
    errors.append("numbers.tex is stale: rerun paper/gen_numbers.py and commit")

defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", fresh))
used = set(re.findall(r"\\([A-Z][A-Za-z]+[A-Z][A-Za-z]*)\b", tex))
latex_builtins = {"Large", "newcommand"}
for m in sorted(used - defined - latex_builtins):
    errors.append(f"undefined macro \\{m}")

# Literal percentages allowed: gates, the r4 claimed figure, and numbers quoted from the cited first study.
ALLOWED = {"30\\%", "50\\%", "92.9\\%", "56.14\\%", "0.24\\%", "0.05\\%", "69\\%"}
body = tex.split("\\begin{document}")[1].split("\\begin{thebibliography}")[0]
for lit in re.findall(r"(?<![\\A-Za-z])\d+(?:\.\d+)?\\%", body):
    if lit not in ALLOWED:
        errors.append(f"literal percentage in paper body: {lit}")
# 56.14 must also match the data
if "56.14\\%" not in fresh:
    errors.append("56.14% quoted in text but not produced from data")

site = ROOT / "site" / "index.html"
if site.exists():
    vals = set(json.loads((ROOT / "site" / "numbers.json").read_text()).values())
    html = site.read_text()
    for num in re.findall(r'data-n="([^"]+)"', html):
        if num not in vals:
            errors.append(f"site number not generated: {num}")

n = len(used & defined)
if errors:
    print("FAIL")
    print("\n".join(errors))
    sys.exit(1)
print(f"OK: {n} macros used, all generated from data/; no stray literals")
