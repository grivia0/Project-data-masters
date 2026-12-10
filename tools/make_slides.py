"""Build presentation.pdf - the slides - with matplotlib, one page per slide.

HTML -> PDF through LibreOffice does not honour page breaks reliably, so the deck is drawn directly:
each slide is a figure on a 16:9 page, with a title bar, wrapped bullets, an optional table and an
optional figure taken from plots/.  usage:  python tools/make_slides.py
"""
import pathlib
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "presentation.pdf"

W, H = 13.333, 7.5                       # 16:9, inches
INK, ACCENT, MUTED = "#111827", "#a4420a", "#4b5563"


def new_slide(title, subtitle=None):
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")
    fig.text(0.045, 0.915, title, fontsize=25, weight="bold", color=INK, va="top")
    fig.add_artist(plt.Line2D([0.045, 0.955], [0.855, 0.855], color=INK, lw=2.2))
    if subtitle:
        fig.text(0.045, 0.805, subtitle, fontsize=14, color=MUTED, va="top")
    return fig


def bullets(fig, items, x=0.05, y=0.76, width=92, size=14.5, color=INK):
    """Draw a list of bullet strings, wrapped; returns the next free y (figure fraction)."""
    for item in items:
        text = textwrap.fill(item, width=width)
        n = text.count("\n") + 1
        fig.text(x, y, "•", fontsize=size, color=ACCENT, va="top")
        fig.text(x + 0.022, y, text, fontsize=size, color=color, va="top", linespacing=1.55)
        y -= n * (size / 540) * 1.55 + 0.045
    return y


def table(fig, rows, x=0.05, y=0.72, col_w=None, size=13, header=True):
    col_w = col_w or [1.0 / len(rows[0])] * len(rows[0])
    total_w = 0.9
    yy = y
    for r, row in enumerate(rows):
        xx = x
        h = 0.055
        for c, cell in enumerate(row):
            w = total_w * col_w[c]
            fig.patches.append(plt.Rectangle((xx, yy - h), w, h, transform=fig.transFigure,
                                             facecolor="#eef2ff" if (header and r == 0) else "white",
                                             edgecolor="#9aa3b2", lw=0.6, zorder=0))
            fig.text(xx + 0.008, yy - h / 2, str(cell), fontsize=size, va="center",
                     weight="bold" if (header and r == 0) else "normal", color=INK)
            xx += w
        yy -= h
    return yy


def image(fig, name, x=0.06, y=0.06, w=0.88, h=0.42):
    path = ROOT / "plots" / name
    if path.exists():
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(plt.imread(path))
        ax.axis("off")


def page(fig, n, total):
    fig.text(0.955, 0.035, f"{n}/{total}", fontsize=11, color=MUTED, ha="right")


def build(slides):
    with PdfPages(OUT) as pdf:
        for i, s in enumerate(slides, 1):
            fig = new_slide(s["title"], s.get("sub"))
            y = 0.76
            if s.get("lead"):
                n_lines = 0
                for para in s["lead"].split("\n"):
                    line = textwrap.fill(para, width=104)
                    fig.text(0.05, y, line, fontsize=15, color=INK, va="top", linespacing=1.5)
                    n_lines += line.count("\n") + 1
                    y -= (line.count("\n") + 1) * (15 / 540) * 1.5
                y -= 0.03
            if s.get("table"):
                y = table(fig, s["table"], y=y - 0.02, col_w=s.get("col_w"), size=s.get("table_size", 13)) - 0.03
            if s.get("bullets"):
                y = bullets(fig, s["bullets"], y=y, width=s.get("width", 92), size=s.get("size", 14.5))
            if s.get("image"):
                image(fig, s["image"], y=0.05, h=s.get("image_h", 0.36), x=s.get("image_x", 0.06),
                      w=s.get("image_w", 0.88))
            if s.get("note"):
                fig.text(0.05, 0.09, textwrap.fill(s["note"], width=110), fontsize=13.5, color=ACCENT,
                         va="top", linespacing=1.5)
            page(fig, i, len(slides))
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {OUT} with {len(slides)} slides")



SLIDES = [
    {"title": "Project 14 — Real estate portal",
     "sub": "Fourteen stages of algorithms on one data set, and the measurement that goes with each",
     "lead": "Naghi Humbat · group ________ · Algorithms and Data Structures for Large Data\n"
             "1 000 000 view events · 50 000 listings · 100 000 buyers · 91 code cells · 87 measurements",
     "note": "project14.ipynb — Kernel → Restart & Run All"},

    {"title": "One domain, one data set, fourteen questions",
     "lead": "The same twenty districts are a graph in Stage 7, a partition key in Stage 9, a media budget in "
             "Stage 12 and a skewed reducer in Stage 13 — so the structures can be judged against each other.",
     "table": [["stage", "question", "stage", "question"],
               ["0", "generate the data, reproducibly", "7", "how do I get from A to B?"],
               ["1", "how fast is a lookup?", "8", "how is it stored on disk?"],
               ["2", "which container for which order?", "9", "what can a stream tell me in 1 KB?"],
               ["3", "how do I find an exact key?", "10", "how do I search text and map?"],
               ["4", "how do I find a range?", "11", "what is the shape of the network?"],
               ["5", "what do I keep in memory?", "12", "what is a fast answer worth?"],
               ["6", "how do I order a million prices?", "13", "what changes across processes?"]],
     "col_w": [0.07, 0.40, 0.07, 0.46], "table_size": 12.5},

    {"title": "The method: theory, then measurement, then a check",
     "bullets": ["One structure, written by hand — no classes, no library that would do the work: nodes are "
                 "dicts, collections are lists, algorithms are functions.",
                 "A theory column — the Θ is stated before the measurement, and both end up in the same row of "
                 "record(stage, structure, operation, theory, measured).",
                 "A correctness check before any timing — weighted-interval DP against enumeration, knapsack DP "
                 "against 2ⁿ, Held–Karp against 2-opt, max-flow against its own cut, all three joins against "
                 "each other, every parallel run against the single-process result.",
                 "87 measurements collected in one table that final() prints at the end."],
     "note": "If a claim in the report were wrong, the notebook raises instead of printing."},

    {"title": "Stages 1–3: complexity, containers, hashing",
     "table": [["lookup of one listing, n = 10⁶", "measured", "theory"],
               ["linear scan", "23.30 ms", "Θ(n)"],
               ["binary search, sorted array", "370 ns", "Θ(log n)"],
               ["dict", "150 ns", "Θ(1)"]],
     "bullets": ["Linear / (c·n) ≈ 1 and binary / (c·log₂n) ≈ 1 at every size — the model confirmed, not "
                 "assumed.",
                 "α = 0.95: linear probing 15.97 probes against a theoretical 10.50, double hashing 2.92 "
                 "against 3.15, chaining 1.47 against 1.48.",
                 "Consistent hashing: 150 virtual nodes cut the ring imbalance from 17.0× to 1.31×; one new "
                 "server moves 18.7 % of the keys where modulo moves 83.4 %."]},
]

SLIDES += [
    {"title": "Stages 4–6: trees, composites, sorting",
     "bullets": ["The wrong tree is a chain — a BST built from price-sorted keys has height m − 1 and a Θ(m²) "
                 "build; the AVL from the same keys has height 14 against the bound 21.6.",
                 "The right structure at the right size — top-10 of 42 516 listings: 4.46 ms with a heap of ten "
                 "keys, 32.18 ms to sort everything; an LRU hit costs 0.60 µs against 17.18 µs for a scanned "
                 "list.",
                 "Duplicates break the textbook bound — Lomuto's stack follows the duplicate runs (229 distinct "
                 "values in 2 000 keys), the 3-way partition stays at 14 frames, and a first-element pivot on "
                 "sorted input raises RecursionError at n > 985."],
     "image": "stage6_sorting.png", "image_h": 0.28, "image_w": 0.60, "image_x": 0.20, "size": 13},

    {"title": "Stages 7–8: graphs and storage",
     "table": [["question on the city graph", "result"],
               ["heap Dijkstra vs scan, V = 1 600", "2.72 ms vs 85.31 ms (31×)"],
               ["Bellman-Ford vs Dijkstra, same lattice", "40.65 ms vs 2.72 ms — you pay for the generality"],
               ["A* with a straight-line heuristic", "6 of 19 nodes settled, same distance"],
               ["LSM: 16 000 inserts + 3 200 edits", "write amplification 3.32×, space 1.20×"],
               ["the same OLAP query, row vs column", "19× faster columnar"]],
     "bullets": ["Kahn with a queue is 34× faster than rescanning; multi-source Dijkstra replaces 60 runs with "
                 "one and saves 63×."]},

    {"title": "Stages 9–10: sketches and search",
     "bullets": ["Bloom — 2 500 blocked ids of 50 000 listings in 0.1 KB: 9.6 bits per key, k = 7, 1.42 % false "
                 "positives, no false negatives; the formula m = −n ln p / (ln 2)² checked on the data.",
                 "HyperLogLog — 300 000 views → 88 790 distinct buyers, inside the theoretical band, from 1 KB "
                 "instead of a 55 KB set.",
                 "Search — 674 096 tokens, 89 terms, 620 199 postings, index built in 356 ms; a query costs "
                 "71 µs against 954 µs for a scan (13×).",
                 "Duplicates — MinHash + LSH finds the planted pairs with 12 814× fewer comparisons than all "
                 "pairs."]},

    {"title": "Stage 11: the network as a whole",
     "bullets": ["Four centralities by hand on 80 nodes — degree Θ(V), closeness Θ(V(V+E)), betweenness by "
                 "Brandes Θ(VE), PageRank Θ(iters·E) — and they disagree, which is the point.",
                 "Closing the node every corridor crosses costs +17.1 % on the average district-to-district "
                 "trip and disconnects 38 ordered pairs; a random node costs +0.79 %.",
                 "Brandes: 80 BFS runs instead of 3 160 — 13× saved, printed, not asserted.",
                 "Max flow 88.5 buyers/min through 7 augmenting paths = the capacity of the 7-arc min cut; "
                 "widening one arc buys nothing, because a cut is a set.",
                 "A null result, reported — the α-miner finds 0 causal arcs, because the next activity in this "
                 "log is independent of the previous one. A miner that found a process would be the bug."]},

    {"title": "Stage 12: greedy — right for one problem, wrong for its neighbour",
     "lead": "Booking the broker's day (interval scheduling):",
     "table": [["rule", "appointments", "value"],
               ["first come, first served", "136", "—"],
               ["greedy by earliest start", "140", "—"],
               ["greedy by earliest finish", "151 (the maximum)", "10 736k"],
               ["DP over intervals (max value)", "122", "18 308k  (+70.5 %)"]],
     "note": "The exchange argument explains the count. It says nothing about the value — and the DP is where "
             "that shows up, for a constant factor of time (232 µs against 79 µs)."},
]


SLIDES += [
    {"title": "Stage 12: the knapsack, and the LP bound",
     "bullets": ["60 pieces, a 1 440-kilo van: the exact DP fills 86 400 table cells in 4.5 ms.",
                 "Greedy by utility per ruble is only 0.3 % short here — not wrong, simply unproven.",
                 "So the experiment searches 300 nine-piece vans for the worst case for that rule and finds "
                 "one where it loses 36 %. The guarantee is what differs, not the code.",
                 "The fractional (LP) bound sits 0.4 % above the exact answer: both ends of the integrality "
                 "gap.",
                 "Coarsening the weights by 20 shrinks the table 20× and costs 2.2 % of value.",
                 "Ad budget: LP 727 909 views, integer DP 726 965 (+0.13 %), greedy 726 066; the dual prices one "
                 "more dollar of budget at 1 843 views."]},

    {"title": "Stage 12: a heuristic, measured against a proof",
     "table": [["ten stops across the city", "distance", "gap"],
               ["nearest neighbour", "46.08 km", "+11.1 %"],
               ["2-opt", "41.49 km", "0.0 %"],
               ["Held–Karp (exact)", "41.49 km", "proven in 6.5 ms"]],
     "bullets": ["Above 12 stops Held–Karp is unaffordable (Θ(k²2ᵏ)), so the yardstick becomes a lower bound: "
                 "the 1-tree, provable and slightly tighter than the MST.",
                 "At 160 stops the best of three 2-opt restarts is still +28.1 % above that bound, with a 1.5 % "
                 "spread between the starts — the bound is loose, and the restarts say how loose."],
     "image": "stage12_optimisation.png", "image_h": 0.26, "image_w": 0.56, "image_x": 0.22, "size": 13},

    {"title": "Stage 13: splitting the work has its own cost",
     "bullets": ["A hand-written MapReduce on 400 000 rows: 4 workers 601 ms, 1 worker 883 ms — 1.47×. A plain "
                 "Python loop does the same aggregation in 62 ms.",
                 "That is the honest result and it is printed: the framework buys scale, not speed. What it "
                 "buys is that the same code survives when the rows no longer fit on one machine.",
                 "Skew — hash on price 1.07× the average bucket, hash on district 2.9×. The hot district owns "
                 "28.7 % of the rows, so salting the key brings the worst reducer from 2.3× to 1.74×, at the "
                 "price of a second aggregation pass.",
                 "Joins — hash 85.5 ms, sort-merge 137.4 ms, broadcast 170.9 ms on 200 000 × 50 000 rows; all "
                 "three are asserted to return identical rows before any timing is read."]},

    {"title": "Stage 13: Amdahl's law, with the serial share measured",
     "lead": "S(p) = 1 / (s + (1−s)/p), with s the measured shuffle-and-reduce tail: 34.2 % → ceiling 1/s = 2.9×.",
     "table": [["workers p", "measured", "Amdahl", "efficiency"],
               ["1", "1.00×", "1.00×", "100 %"],
               ["2", "1.06×", "1.49×", "53 %"],
               ["4", "1.66×", "1.98×", "41 %"],
               ["6", "1.79×  (best)", "2.22×", "30 %"],
               ["8", "1.65× — slower than p = 6", "2.36×", "21 %"]],
     "note": "The gap between the columns is the fork, the pipe and the merge; the curve turns over at p = 8 — "
             "oversubscription on 12 cores, reported rather than dropped."},

    {"title": "Three things the numbers say",
     "bullets": ["Complexity explains the shape, not the constant — a NumPy scan beats an AVL tree, dict beats a "
                 "hand-written hash table by 146× at the same Θ(1), an array beats a linked list below 4 000 "
                 "elements, a plain loop beats the MapReduce framework by more than 10×.",
                 "A measured claim beats a correct one — \u201cusually a few percent above optimal\u201d becomes "
                 "+11.1 % on a tour Held–Karp proves, +28.1 % where only a bound exists, and 36 % for greedy on "
                 "a nine-piece knapsack.",
                 "Splitting work adds a term — fork, serialise, shuffle, merge: 1.79× measured against 2.22× "
                 "predicted, and that difference is the split, not the computation."],
     "note": "Everything here was produced by project14.ipynb — 87 rows of theory against measurement, figures "
             "in plots/.  Thank you."},
]


if __name__ == "__main__":
    build(SLIDES)

