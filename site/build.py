"""Render site/index.html from site/template.html and site/numbers.json."""
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
nums = json.loads((HERE / "numbers.json").read_text())
tpl = (HERE / "template.html").read_text()


def sub(m):
    v = nums[m.group(1)]
    return f'<span data-n="{v}">{v}</span>'


html = re.sub(r"\{\{(\w+)\}\}", sub, tpl)
# placeholders inside attributes are not allowed; numbers only appear in text
(HERE / "index.html").write_text(html)
pdf = HERE.parent / "paper" / "paper.pdf"
if pdf.exists():
    shutil.copy(pdf, HERE / "paper.pdf")
print("wrote site/index.html")
