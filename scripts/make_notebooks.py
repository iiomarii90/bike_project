"""Convert percent-format sources in notebooks_src/*.py into executed notebooks in notebooks/.
Usage: python scripts/make_notebooks.py [01_name ...]   (no args = all)"""
import re, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "notebooks_src", ROOT / "notebooks"

def convert(path):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell((SRC / "00_setup.inc").read_text().strip()))
    for chunk in re.split(r"^# %%", path.read_text(), flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        if "[markdown]" in head:
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip("\n").split("\n"))
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
        elif body.strip():
            nb.cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
    return nb

if __name__ == "__main__":
    names = sys.argv[1:] or [p.stem for p in sorted(SRC.glob("*.py"))]
    for n in names:
        nb = convert(SRC / f"{n}.py")
        NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(OUT)}}).execute()
        nbformat.write(nb, OUT / f"{n}.ipynb")
        print("executed", n, len(nb.cells), "cells")
