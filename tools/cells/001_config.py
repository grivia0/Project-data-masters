# ==========================================================================
#  Imports and global parameters
#  (this is the only place where the data size is configured)
# ==========================================================================
import os, sys, csv, math, time, random, heapq, bisect, hashlib
import itertools, multiprocessing, tracemalloc, statistics, string
from collections import deque, defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# ---------------------------------------------------------------- data size
N = 1_000_000                          # rows of the main table (views.csv)
SEED = 42                              # fixed seed -> data can be regenerated exactly
N_LISTINGS = max(2_000, N // 20)       # listings.csv   (50 000 for N = 1 000 000)
N_USERS = max(1_000, N // 10)          # users.csv      (100 000 for N = 1 000 000)

DATA_DIR = "data"                      # full-size CSV files (not submitted)
SAMPLE_DIR = "data_sample"             # first 1 000 rows of each CSV (submitted)
PLOT_DIR = "plots"                     # PNG figures (submitted)
for _d in (DATA_DIR, SAMPLE_DIR, PLOT_DIR):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------ display
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 60)
plt.rcParams.update({"figure.figsize": (9, 4.2), "figure.dpi": 110, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 9, "figure.autolayout": False})

CPU_COUNT = multiprocessing.cpu_count()
print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} "
      f"| matplotlib {matplotlib.__version__}")
print(f"N = {N:,} view events | {N_LISTINGS:,} listings | {N_USERS:,} users | {CPU_COUNT} CPU cores")
