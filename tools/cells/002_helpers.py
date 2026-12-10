# ==========================================================================
#  Measurement and reporting helpers (plain functions, no classes)
# ==========================================================================
RESULTS = []      # every stage appends its key measurements here -> final() summary table


def record(stage, structure, operation, theory, measured):
    """Register one line of the final summary table and return the value."""
    RESULTS.append({"Stage": stage, "Structure": structure, "Operation / key": operation,
                    "Theory": theory, "Measured": measured})
    return measured


def timed(fn, *args, repeat=1, **kwargs):
    """Execute fn(*args) `repeat` times and return (result, best_seconds)."""
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return out, best


def median_time(fn, *args, repeat=5, **kwargs):
    """Median of `repeat` executions - more robust for very short operations."""
    ts = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        ts.append(time.perf_counter() - t0)
    return out, statistics.median(ts)


def mem_used(fn, *args, **kwargs):
    """Peak Python memory allocated while running fn (tracemalloc), in bytes."""
    tracemalloc.start()
    out = fn(*args, **kwargs)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, peak


def size_of(obj):
    """Deep size of nested lists / dicts / tuples / arrays (approximate, in bytes).

    Iterative (an explicit stack), so linked structures thousands of nodes long
    - a skip list, a Trie built from all the addresses - can be measured too.
    For NumPy arrays the exact buffer size (nbytes) is used.
    """
    total, seen, stack = 0, set(), [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, np.ndarray):
            total += o.nbytes
            continue
        if id(o) in seen:
            continue
        seen.add(id(o))
        if o is None:
            total += 16
        elif isinstance(o, (bytes, bytearray)):
            total += len(o)
        elif isinstance(o, str):
            total += 49 + len(o)
        elif isinstance(o, dict):
            total += 64
            for k, v in o.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(o, (list, tuple, set, frozenset)):
            total += 56
            stack.extend(o)
        elif isinstance(o, (bool, int, float)):
            total += 28
        else:
            total += sys.getsizeof(o)
    return total


def human(nbytes):
    """Bytes -> readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(nbytes) < 1024 or unit == "GB":
            return f"{nbytes:,.1f} {unit}"
        nbytes /= 1024.0


def fmt_s(seconds):
    """Seconds -> readable string with a sensible prefix."""
    if seconds < 1e-6:
        return f"{seconds * 1e9:,.0f} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:,.1f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:,.2f} ms"
    return f"{seconds:,.2f} s"


def save_plot(fig, name):
    """Save a figure into plots/ (PNG, submitted) and show it inline."""
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.show()
    plt.close(fig)
    return path


def table(df, index=False, caption=None):
    """Display a DataFrame with rounded floats."""
    if caption:
        print(caption)
    with pd.option_context("display.float_format", lambda v: f"{v:,.4f}"):
        print(df.to_string(index=index))
    print()


def cap(base, n=None, floor=200):
    """Scale the size of a stage experiment with N.

    With the full data set (n == N) the base size is used; final() on a small
    data set scales the experiments down proportionally so that the demo stays fast.
    """
    n = N if n is None else n
    return int(max(floor, min(base, round(base * n / N))))


def summary_table():
    """The table printed by final(): structure, theory and measurement per stage."""
    return pd.DataFrame(RESULTS)


print("helpers ready:",
      ", ".join(["timed", "median_time", "mem_used", "size_of", "human", "fmt_s", "save_plot",
                 "cap", "record", "summary_table"]))
