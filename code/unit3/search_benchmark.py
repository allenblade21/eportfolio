"""
Unit 3: Algorithm Analysis and Implementation
Binary search vs linear search on a sorted watchlist of ID numbers.

Run:  python search_benchmark.py
Needs: Python 3.8+ and matplotlib (pip install matplotlib)
Output: a results table in the terminal and performance.png
"""

import random
import time

import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# 1. The two algorithms
# ---------------------------------------------------------------

def linear_search(items, target):
    """Check every element in turn. Works on sorted or unsorted lists.
    Returns the index of target, or -1 if it is not present."""
    for index, value in enumerate(items):
        if value == target:
            return index
    return -1


def binary_search(items, target):
    """Repeatedly halve the search range. The list MUST be sorted.
    Returns the index of target, or -1 if it is not present."""
    low, high = 0, len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            low = mid + 1       # target can only be in the right half
        else:
            high = mid - 1      # target can only be in the left half
    return -1


# Counting versions: same logic, but they return the number of
# comparisons made, which is independent of the computer's speed.

def linear_comparisons(items, target):
    count = 0
    for value in items:
        count += 1
        if value == target:
            break
    return count


def binary_comparisons(items, target):
    low, high, count = 0, len(items) - 1, 0
    while low <= high:
        mid = (low + high) // 2
        count += 1
        if items[mid] == target:
            break
        if items[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return count


# ---------------------------------------------------------------
# 2. Test data: a sorted watchlist of unique 9-digit ID numbers
# ---------------------------------------------------------------

def make_watchlist(n, rng):
    return sorted(rng.sample(range(100_000_000, 1_000_000_000), n))


def make_queries(watchlist, count, rng):
    """Half the queries are on the list (a hit), half are not (a miss)."""
    hits = rng.sample(watchlist, count // 2)
    on_list = set(watchlist)
    misses = []
    while len(misses) < count - len(hits):
        candidate = rng.randrange(100_000_000, 1_000_000_000)
        if candidate not in on_list:
            misses.append(candidate)
    queries = hits + misses
    rng.shuffle(queries)
    return queries


def check_correctness(rng):
    """Both algorithms must agree, including on edge cases."""
    assert binary_search([], 5) == -1
    assert binary_search([5], 5) == 0
    assert binary_search([1, 3, 5, 7], 1) == 0
    assert binary_search([1, 3, 5, 7], 7) == 3
    assert binary_search([1, 3, 5, 7], 4) == -1
    watchlist = make_watchlist(10_000, rng)
    for target in make_queries(watchlist, 500, rng):
        assert linear_search(watchlist, target) == binary_search(watchlist, target)
    print("Correctness checks passed.\n")


# ---------------------------------------------------------------
# 3. Benchmark
# ---------------------------------------------------------------

def time_per_search(search, watchlist, queries, repeats=3):
    """Average time per search in milliseconds (best of several runs)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for target in queries:
            search(watchlist, target)
        best = min(best, time.perf_counter() - start)
    return best / len(queries) * 1000


def main():
    rng = random.Random(42)          # fixed seed so results can be repeated
    check_correctness(rng)

    sizes = [1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
    results = []
    print(f"{'n':>10} {'linear ms':>11} {'binary ms':>11} {'linear cmp':>11} {'binary cmp':>11}")
    for n in sizes:
        watchlist = make_watchlist(n, rng)
        queries = make_queries(watchlist, 100, rng)
        lin_ms = time_per_search(linear_search, watchlist, queries)
        bin_ms = time_per_search(binary_search, watchlist, queries)
        lin_cmp = sum(linear_comparisons(watchlist, q) for q in queries) / len(queries)
        bin_cmp = sum(binary_comparisons(watchlist, q) for q in queries) / len(queries)
        results.append((n, lin_ms, bin_ms, lin_cmp, bin_cmp))
        print(f"{n:>10,} {lin_ms:>11.4f} {bin_ms:>11.5f} {lin_cmp:>11,.0f} {bin_cmp:>11.1f}")

    plot(results)


# ---------------------------------------------------------------
# 4. Graph
# ---------------------------------------------------------------

def plot(results):
    n = [r[0] for r in results]
    lin_ms, bin_ms = [r[1] for r in results], [r[2] for r in results]
    lin_cmp, bin_cmp = [r[3] for r in results], [r[4] for r in results]
    blue, orange = "#257de0", "#f47230"
    ink, quiet, grid = "#191919", "#666666", "#e6e6e6"

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle("Binary search stays fast as the watchlist grows; linear search slows in proportion",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=ink)

    panels = [
        (left, lin_ms, bin_ms, "Time per search (ms)", "linear", "A. Measured time"),
        (right, lin_cmp, bin_cmp, "Comparisons per search (log scale)", "log", "B. Comparisons made"),
    ]
    for ax, lin, bin_, ylabel, yscale, title in panels:
        ax.plot(n, lin, color=orange, linewidth=2, marker="o", markersize=5, label="Linear search, O(n)")
        ax.plot(n, bin_, color=blue, linewidth=2, marker="o", markersize=5, label="Binary search, O(log n)")
        ax.set_yscale(yscale)
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("Watchlist size, n (records)", color=quiet)
        ax.set_ylabel(ylabel, color=quiet)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if v == 0 else (f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")))
        ax.grid(True, color=grid, linewidth=0.8)
        ax.tick_params(colors=quiet)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        # direct labels at the last point
        ax.annotate("Linear", (n[-1], lin[-1]), xytext=(-6, 8), textcoords="offset points",
                    ha="right", color=ink, fontsize=10)
        ax.annotate("Binary", (n[-1], bin_[-1]), xytext=(-6, 8), textcoords="offset points",
                    ha="right", color=ink, fontsize=10)

    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.93), ncol=2, frameon=False,
               labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig("performance.png", dpi=160)
    print("\nGraph saved as performance.png")


if __name__ == "__main__":
    main()
