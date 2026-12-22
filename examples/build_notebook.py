"""Regenerate the downloadable notebook from the tutorial page."""
import json
from pathlib import Path
import re

docs = Path(__file__).resolve().parents[1] / "docs"
parts = re.split(r"^```python\n(.*?)^```$", (docs / "tutorial.md").read_text(), flags=re.M | re.S)
cells = []
for i, text in enumerate(parts):
    # The notebook renders the contact sheet itself, even when downloaded alone.
    text = re.sub(r"^!\[.*?\]\(gallery/hierarchy.png\)$", "", text, flags=re.M)
    text = text.replace("[Download the runnable notebook](hierarchy.ipynb). ", "")
    if not text.strip():
        continue
    cell = dict(cell_type="code" if i % 2 else "markdown", metadata={},
                source=text.strip().splitlines(keepends=True))
    if i % 2:
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)
kernel = dict(display_name="Python 3", language="python", name="python3")
book = dict(cells=cells, metadata=dict(kernelspec=kernel), nbformat=4, nbformat_minor=4)
(docs / "hierarchy.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n")
