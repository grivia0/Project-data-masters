"""Assemble project14.ipynb from the plain-python cell files in tools/cells/.

Every file in tools/cells/ is one notebook cell, ordered by file name:
    *.md  -> Markdown cell
    *.py  -> Code cell
The content is inserted verbatim (no f-string/template escaping), which keeps
the notebook sources readable and reviewable in a normal editor.

Usage:  python tools/build_nb.py [out.ipynb]
"""
import pathlib
import sys

import nbformat

HERE = pathlib.Path(__file__).resolve().parent
CELLS = HERE / "cells"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "project14.ipynb"

NB = nbformat.v4.new_notebook()
NB.metadata = {
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.15", "pygments_lexer": "ipython3"},
}

for path in sorted(CELLS.iterdir()):
    if path.suffix not in (".md", ".py") or path.name.startswith("_"):
        continue
    source = path.read_text(encoding="utf-8").rstrip("\n") + "\n"
    if path.suffix == ".md":
        NB.cells.append(nbformat.v4.new_markdown_cell(source))
    else:
        NB.cells.append(nbformat.v4.new_code_cell(source, execution_count=None, outputs=[]))

nbformat.validate(NB)
nbformat.write(NB, str(OUT))
print(f"wrote {OUT} with {len(NB.cells)} cells "
      f"({sum(c.cell_type == 'code' for c in NB.cells)} code, "
      f"{sum(c.cell_type == 'markdown' for c in NB.cells)} markdown)")
