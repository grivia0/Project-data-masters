"""Quick test harness: execute the notebook code cells in one namespace with a small N.

Usage:  .venv/bin/python tools/test_run.py [N] [stop_marker]
"""
import pathlib
import re
import sys
import time
import traceback
import warnings

import matplotlib

matplotlib.use("Agg")

import nbformat

warnings.filterwarnings("ignore")

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000
STOP = sys.argv[2] if len(sys.argv) > 2 else None

ROOT = pathlib.Path(__file__).resolve().parent.parent
nb = nbformat.read(str(ROOT / "project14.ipynb"), as_version=4)

ns = {"__name__": "__main__"}
total = time.perf_counter()
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    src = cell.source
    src = re.sub(r"^N = 1_000_000", f"N = {N}", src, flags=re.M)
    first = next((ln for ln in src.splitlines() if ln.strip()), "")
    t0 = time.perf_counter()
    try:
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    except Exception:
        print(f"\n### FAILED in cell {i}: {first}")
        traceback.print_exc()
        sys.exit(1)
    dt = time.perf_counter() - t0
    print(f"--- cell {i:3d} ok  {dt:7.2f}s  | {first[:70]}")
    if STOP and STOP in src:
        print(f"stopped after cell {i}")
        break

print(f"\nALL OK in {time.perf_counter() - total:.1f}s with N = {N:,}")
