# Project 14 — Real estate portal

**Algorithms and Data Structures for Large Data — individual project**

| | |
|---|---|
| **Student** | Naghi Humbat |
| **Group** | ________________ |
| **Project** | No. 14 — Real estate portal |
| **Notebook** | `project14.ipynb` |
| **Data size** | `N = 1 000 000` rows in the main table (`views.csv`), see the cell below |

**Project goal.** A system that stores flat and house listings, buyers, views and deals and performs search
and price analysis. Every stage applies one lecture topic to the same domain: listings (flats, houses,
studios), users (buyers), view events and deals.

**How the notebook is organised**

| Section | Topic | Applied to the real estate portal |
|---|---|---|
| Stage 0 | Data generation | `listings.csv`, `users.csv`, `views.csv` (1 000 000 rows, fixed seed) |
| Stage 1 | Complexity | listing lookup by ID (linear / hash / binary), amortised `list.append`, skip list of listings by date |
| Stage 2 | Fundamentals | moderation queue, filter-change stack, last 20 viewed listings, favourites linked list |
| Stage 3 | Hashing | polynomial hash, chaining / linear / quadratic probing, consistent hashing of listing photos |
| Stage 4 | Trees | BST, AVL, B+ tree on price, segment tree of new listings and average price per day |
| Stage 5 | Composite | LRU cache of search filters, Trie of street / residential-complex names, indexed PQ of most-viewed listings |
| Stage 6 | Sorting | 7 hand-written sorts on price per m², comparison counts, recursion analysis |
| Stage 7 | Graphs | districts + metro stations, BFS / DFS / Dijkstra / A* / Kahn topological sort |
| Stage 8 | Storage | LSM tree (memtable → SSTable → compaction), amplification, row vs columnar, OLTP vs OLAP |
| Stage 9 | Streams | Bloom (blocked listings), Count-Min (district searches), HyperLogLog (unique buyers), sliding window |
| Stage 10 | Search | inverted index + TF-IDF, MinHash + LSH duplicates, kd-tree to the metro, R-tree map window |
| Stage 11 | Graph analysis | centralities, PageRank, label propagation, Edmonds–Karp, buyer–listing matching, process mining |
| Stage 12 | Optimisation | greedy interval scheduling, DP knapsack, LP ad budget, TSP: exact vs NN vs GA vs ACO |
| Stage 13 | Parallel | mini MapReduce, hash/range partitioning, hash vs broadcast join, skew + salting, speed-up vs Amdahl |
| Final | `final()` | Stages 0–13 re-run on a small data set, then the summary table of measurements |

**Rules followed** (from the assignment): classes are **not** used — all nodes are dictionaries, all
collections are lists/dicts and all operations are functions; data is generated with Python only
(`random`, NumPy) using a fixed seed; the only file format is CSV; all structures and algorithms are
hand-written; only the standard library, NumPy, Pandas, Matplotlib and `scipy.optimize.linprog` are used
(`networkx` appears only to *check* our own results); every stage measures something and compares it with
the theoretical complexity.

**How to run.** `Kernel → Restart & Run All`. The variable `N` in the next cell controls the data size
(`100_000` gives a quick run, `1_000_000` the submitted run). The full notebook is executed top to bottom;
`final()` at the end re-runs all stages on a smaller data set (its figures go to `plots/_final/`, so the
figures measured at the full `N` are never overwritten) and prints the summary table: one row per structure,
theory against measurement.
