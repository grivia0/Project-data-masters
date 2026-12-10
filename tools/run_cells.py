"""Execute the plain-python cell files in tools/cells/ in one namespace - a fast smoke test.

usage:  python tools/run_cells.py [N] [spec ...]

    N       override the data size N from 001_config.py (default: leave as configured)
    spec    numeric file prefixes or ranges, e.g. "1-10" "48" "68-89"; default: everything

Cells are executed in file-name order exactly as build_nb.py would put them in the notebook, so an
exception here is an exception there. Nothing is written to the notebook: this only checks that the
stage cells run and prints their own output.
"""
import pathlib
import re
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")                      # no GUI in a headless smoke test

HERE = pathlib.Path(__file__).resolve().parent
CELLS = HERE / "cells"


def wanted(name, specs):
    """True when the numeric prefix of a cell file is covered by one of the "a-b" / "a" specs."""
    if not specs:
        return True
    num = int(re.match(r"(\d+)", name).group(1))
    for spec in specs:
        lo, _, hi = spec.partition("-")
        if int(lo) <= num <= int(hi or lo):
            return True
    return False


def main(argv):
    n_override = int(argv[1]) if len(argv) > 1 and argv[1].isdigit() else None
    specs = [a for a in argv[1:] if not a.isdigit()]
    ns = {"__name__": "__main__"}
    files = [p for p in sorted(CELLS.iterdir())
             if p.suffix in (".md", ".py") and not p.name.startswith("_") and wanted(p.name, specs)]
    print(f"running {len(files)} cell files"
          + (f" at N = {n_override:,}" if n_override else "") + "\n", flush=True)
    t_all = time.perf_counter()
    for path in files:
        src = path.read_text(encoding="utf-8")
        if n_override is not None and path.name.startswith("01_"):
            src = src.replace("N = 1_000_000", f"N = {n_override}")
        if path.suffix == ".md":
            print(f"--- {path.name} (markdown, skipped)", flush=True)
            continue
        print(f"--- {path.name}", flush=True)
        t0 = time.perf_counter()
        try:
            exec(compile(src, str(path), "exec"), ns)
        except Exception:
            print(f"\n!! {path.name} FAILED after {time.perf_counter() - t0:.2f} s", flush=True)
            traceback.print_exc()
            return 1
        print(f"    ok, {time.perf_counter() - t0:.2f} s", flush=True)
    print(f"\nALL OK - {len(files)} files in {time.perf_counter() - t_all:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
