"""assess-validation: how many usable pairings each held-out (validation) query has in a dataset.

For every query of a held-out split (``dev`` by default) the reference pool is scanned
(``<split>/all_pairs`` + ``all_cc``: the query against every other window at its station). A query
is "green" if at least one reference has cc >= ``min_pos_cc`` and "red" if not. Two modes:

- ``--cc_thresh T``: k = references with cc >= T (pairings above the unrelated-earthquake level,
  so with a usable similarity label). Stacked green/red histogram of queries per k bin, plus a
  per-station table.
- ``--k K [K ...]``: for every threshold T on a grid, the number of queries that are green AND have
  at least K references with cc >= T. One line per K: how many validation queries remain usable as
  the noise threshold rises.
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

GREEN, RED = "#1a7f37", "#cf222e"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
CHUNK = 10_000_000   # pairs read at a time (bounded memory on large datasets)


def _decode(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])


def _scan(path, split, pool, per_chunk):
    """Stream ``<split>/all_pairs`` + ``all_cc`` in chunks, calling ``per_chunk(q, cc)`` with the
    query index and cc of every pair whose reference is in ``pool`` ("train": training windows
    only, as the notebook's REF_POOL = "train"; "all": every other window at the station).
    Returns (query window indices, their stations, number of split windows, dataset attrs)."""
    import h5py

    with h5py.File(path, "r") as f:
        if f"{split}/all_pairs" not in f:
            raise ValueError(f"{path} has no {split}/all_pairs (no {split} split, or built by an "
                             f"older create-dataset)")
        win_split = _decode(f["windows/split"][()])
        station = _decode(f["windows/station"][()])
        is_train = win_split == "train"
        seen = np.zeros(len(win_split), bool)
        P, C = f[f"{split}/all_pairs"], f[f"{split}/all_cc"]
        for s in range(0, len(C), CHUNK):
            pr = P[s:s + CHUNK]
            cc = C[s:s + CHUNK]
            q, r = pr[:, 0], pr[:, 1]
            seen[q] = True
            m = np.isfinite(cc)
            if pool == "train":
                m &= is_train[r]
            per_chunk(q[m], cc[m])
        attrs = {a: f.attrs[a] for a in ("pos_cc", "neg_cc", "val_fraction") if a in f.attrs}
        n_split = int((win_split == split).sum())
    qi = np.nonzero(seen)[0]
    return qi, station[qi], n_split, attrs, len(win_split)


def _n_windows(path):
    import h5py

    with h5py.File(path, "r") as f:
        return len(f["windows/split"])


def count_pairings(path, split="dev", pool="train", noise=0.3, min_pos=0.9):
    """Per query of ``split``: (query window indices, k >= noise, n >= min_pos, station, ...)."""
    n_win = _n_windows(path)
    k = np.zeros(n_win, np.int64)
    npos = np.zeros(n_win, np.int64)

    def per_chunk(q, cc):
        k[:] += np.bincount(q[cc >= noise], minlength=n_win)
        npos[:] += np.bincount(q[cc >= min_pos], minlength=n_win)

    qi, sta, n_split, attrs, _ = _scan(path, split, pool, per_chunk)
    return qi, k[qi], npos[qi], sta, n_split, attrs


def count_above_thresholds(path, thresholds, split="dev", pool="train", min_pos=0.9):
    """Per query: references with cc >= each of ``thresholds`` (ascending) -> [n_queries, n_t],
    and the number of references with cc >= ``min_pos``. One pass: each pair is binned on the
    threshold grid, then a reverse cumulative sum gives the counts at or above every threshold."""
    n_win = _n_windows(path)
    T = np.asarray(thresholds, float)
    nt = len(T)
    hist = np.zeros(n_win * nt, np.int64)
    npos = np.zeros(n_win, np.int64)

    def per_chunk(q, cc):
        b = np.searchsorted(T, cc.astype(np.float64), side="right") - 1   # T[b] <= cc < T[b + 1]
        ok = b >= 0
        hist[:] += np.bincount(q[ok] * nt + b[ok], minlength=n_win * nt)
        npos[:] += np.bincount(q[cc >= min_pos], minlength=n_win)

    qi, sta, n_split, attrs, _ = _scan(path, split, pool, per_chunk)
    h = hist.reshape(n_win, nt)[qi]
    n_ge = np.cumsum(h[:, ::-1], axis=1)[:, ::-1]                       # count of cc >= T[t]
    return qi, n_ge, npos[qi], sta, n_split, attrs


def k_bins(kmax):
    """Edges [0, 1, 2, 3, 5, 10, 20, 50, ...] covering kmax; bin i holds edges[i] <= k < edges[i+1]."""
    edges = [0, 1, 2, 3, 5]
    step = 10
    while edges[-1] <= kmax:
        for m in (1, 2, 5):
            edges.append(m * step)
        step *= 10
    edges = [e for e in edges if e <= kmax] + [next(e for e in edges if e > kmax)]
    return np.array(edges)


def bin_label(lo, hi):
    return str(lo) if hi - lo == 1 else f"{lo}–{hi - 1}"


def plot(k, good, edges, title, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.searchsorted(edges, k, side="right") - 1
    nb = len(edges) - 1
    g = np.bincount(idx[good], minlength=nb)
    r = np.bincount(idx[~good], minlength=nb)
    x = np.arange(nb)
    fig, ax = plt.subplots(figsize=(max(7, 0.55 * nb + 2), 4.4), constrained_layout=True)
    ax.bar(x, g, width=0.8, color=GREEN, edgecolor="white", linewidth=1,
           label=f"has a pair ≥ min_pos_cc ({int(good.sum()):,})")
    # red also hatched, so the two groups stay distinguishable without colour
    ax.bar(x, r, width=0.8, bottom=g, color=RED, edgecolor="white", linewidth=1, hatch="///",
           label=f"no pair ≥ min_pos_cc ({int((~good).sum()):,})")
    for xi, (gi, ri) in enumerate(zip(g, r)):
        if gi + ri:
            ax.text(xi, gi + ri, f"{gi + ri:,}", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x, [bin_label(a, b) for a, b in zip(edges[:-1], edges[1:])], rotation=45,
                  ha="right", fontsize=8)
    ax.set_xlabel("k = references with cc ≥ cc_noise_threshold", color=INK)
    ax.set_ylabel("validation queries", color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out, dpi=150)
    plt.close(fig)


SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def plot_k(T, curves, n_green, n_queries, min_pos, title, out):
    """One line per k: queries that are green and have >= k references with cc >= T."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    ax.axhline(n_green, color=MUTED, lw=1, ls=":")
    ax.annotate(f"all queries with a pair ≥ min_pos_cc ({n_green:,} of {n_queries:,})",
                (T[0], n_green), xytext=(4, 5), textcoords="offset points", va="bottom",
                ha="left", fontsize=8, color=MUTED)
    ax.axvline(min_pos, color=GRID, lw=1)
    half = 0.5 * n_green
    for i, (k, y) in enumerate(curves.items()):
        color = SERIES[i % len(SERIES)] if len(curves) <= len(SERIES) else INK
        ax.plot(T, y, color=color, lw=2, label=f"k = {k}")
        # direct label where the line drops through half of the green queries (curves spread most there)
        if len(curves) <= 4 and (y <= half).any() and (y > half).any():
            j = int(np.argmax(y <= half))
            ax.annotate(f"k = {k}", (T[j], y[j]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    ax.set_xlim(T[0], T[-1])
    ax.set_ylim(0, n_green * 1.12 if n_green else 1)
    ax.set_xlabel("cc_thresh (a reference counts if its cc ≥ cc_thresh)", color=INK)
    ax.set_ylabel("usable validation queries", color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED)
    if len(curves) > 1:
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _assess_k(args, path, outdir) -> int:
    ks = sorted(set(args.k))
    if min(ks) < 1:
        raise ValueError("--k values must be >= 1")
    T = np.round(np.arange(args.t_min, 1.0 + args.step / 2, args.step), 6)
    qi, n_ge, npos, sta, n_split, attrs = count_above_thresholds(path, T, args.split, args.pool,
                                                                 args.min_pos_cc)
    if not len(qi):
        print(f"{path}: no {args.split} queries")
        return 1
    good = npos > 0
    curves = {k: (good[:, None] & (n_ge >= k)).sum(0) for k in ks}

    ktag = "-".join(map(str, ks))
    tag = f"{path.stem}_{args.split}_{args.pool}_k{ktag}_pos{args.min_pos_cc:g}"
    png, table = outdir / f"{tag}.png", outdir / f"{tag}.csv"
    title = (f"{path.name}: {args.split} queries with a pair ≥ {args.min_pos_cc:g} and ≥ k pairs "
             f"≥ cc_thresh (pool = {args.pool})")
    plot_k(T, curves, int(good.sum()), len(qi), args.min_pos_cc, title, png)
    with open(table, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cc_thresh"] + [f"queries_k{k}" for k in ks])
        for t, row in zip(T, zip(*curves.values())):
            w.writerow([f"{t:g}"] + [int(v) for v in row])

    pos_cc = attrs.get("pos_cc")
    print(f"{path}: {n_split:,} {args.split} windows, {len(qi):,} of them queries (a partner with "
          f"cc >= the dataset's pos_cc {pos_cc if pos_cc is not None else '?'}); pool = {args.pool}")
    print(f"{int(good.sum()):,} queries have a reference with cc >= {args.min_pos_cc:g}; of those, "
          f"the number with >= k references at cc >= cc_thresh:\n")
    print(f"{'cc_thresh':>9} " + " ".join(f"{'k=' + str(k):>8}" for k in ks))
    for t in np.arange(0.1, 1.0, 0.1):
        i = int(np.argmin(np.abs(T - t)))
        if abs(T[i] - t) < 1e-6:
            print(f"{T[i]:>9.2f} " + " ".join(f"{int(curves[k][i]):>8,}" for k in ks))
    print(f"\nwrote {png}\n      {table}")
    return 0


def _pos_cc(path):
    import h5py

    with h5py.File(path, "r") as f:
        return float(f.attrs["pos_cc"]) if "pos_cc" in f.attrs else None


def assess_validation(args) -> int:
    path = Path(args.dataset)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    outdir = Path(args.outdir) if args.outdir else path.parent / "assess_validation"
    outdir.mkdir(parents=True, exist_ok=True)
    pos_cc = _pos_cc(path)
    if pos_cc is not None and args.min_pos_cc < pos_cc:
        log.warning("min_pos_cc %g is below this dataset's pos_cc %g: %s windows whose best "
                    "partner is in [%g, %g) are not queries and are missing here",
                    args.min_pos_cc, pos_cc, args.split, args.min_pos_cc, pos_cc)
    if args.k is not None:
        return _assess_k(args, path, outdir)
    args.cc_noise_threshold = args.cc_thresh
    if args.min_pos_cc < args.cc_noise_threshold:
        log.warning("min_pos_cc %g is below cc_noise_threshold %g: a 'positive' pair could then "
                    "be a noise-level one", args.min_pos_cc, args.cc_noise_threshold)
    qi, k, npos, sta, n_split, attrs = count_pairings(path, args.split, args.pool,
                                                      args.cc_noise_threshold, args.min_pos_cc)
    if not len(qi):
        print(f"{path}: no {args.split} queries")
        return 1
    good = npos > 0
    tag = f"{path.stem}_{args.split}_{args.pool}_noise{args.cc_noise_threshold:g}_pos{args.min_pos_cc:g}"
    png, table = outdir / f"{tag}.png", outdir / f"{tag}.csv"

    edges = k_bins(int(k.max()))
    title = (f"{path.name}: {len(qi):,} {args.split} queries, pool = {args.pool}  "
             f"(cc_noise_threshold {args.cc_noise_threshold:g}, min_pos_cc {args.min_pos_cc:g})")
    plot(k, good, edges, title, png)

    # per-station summary (+ overall)
    rows = []
    for s in list(np.unique(sta)) + ["all"]:
        m = np.ones(len(sta), bool) if s == "all" else sta == s
        kg = k[m & good]
        rows.append(dict(station=s, queries=int(m.sum()), green=int((m & good).sum()),
                         red=int((m & ~good).sum()),
                         k0=int((m & (k == 0)).sum()),
                         median_k_green=float(np.median(kg)) if len(kg) else float("nan"),
                         median_k_all=float(np.median(k[m]))))
    with open(table, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{path}: {n_split:,} {args.split} windows, {len(qi):,} of them queries (a partner with "
          f"cc >= the dataset's pos_cc {pos_cc if pos_cc is not None else '?'}); pool = {args.pool}")
    print(f"k = references with cc >= {args.cc_noise_threshold:g}; green = at least one "
          f"reference with cc >= {args.min_pos_cc:g}\n")
    print(f"{'station':>9} {'queries':>8} {'green':>7} {'red':>7} {'k=0':>6} {'median k (green)':>17} "
          f"{'median k (all)':>15}")
    for r in rows:
        print(f"{r['station']:>9} {r['queries']:>8,} {r['green']:>7,} {r['red']:>7,} {r['k0']:>6,} "
              f"{r['median_k_green']:>17.0f} {r['median_k_all']:>15.0f}")
    print(f"\nwrote {png}\n      {table}")
    return 0


def run(argv=None) -> int:
    from .utils import setup_logging

    p = argparse.ArgumentParser(
        prog="assess-validation",
        description="How many usable pairings a dataset's validation queries have. A query is "
                    "green if some reference has cc >= min_pos_cc. With --cc_thresh: histogram "
                    "of queries by k, the number of references with cc >= cc_thresh (green/red). "
                    "With --k: line plot of the number of green queries with >= k references at "
                    "cc >= cc_thresh, as a function of cc_thresh.",
        epilog="input     a create-dataset file (needs <split>/all_pairs and all_cc).\n"
               "queries   the split's windows with a partner at cc >= the dataset's pos_cc\n"
               "          (only those have all_pairs); other split windows are counted but\n"
               "          not plotted.\n"
               "output    in <outdir> (default: assess_validation/ next to the dataset):\n"
               "            --cc_thresh: <dataset>_<split>_<pool>_noise<t>_pos<p>.png, .csv\n"
               "                         (per-station counts)\n"
               "            --k:         <dataset>_<split>_<pool>_k<k>_pos<p>.png, .csv\n"
               "                         (usable queries per cc_thresh, one column per k)\n"
               "examples  assess-validation dataset_5.h5 0.9 --cc_thresh 0.3\n"
               "          assess-validation dataset_5.h5 0.9 --k 1 5 10 20",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="dataset .h5 written by create-dataset")
    p.add_argument("min_pos_cc", type=float,
                   help="a query is green if some reference has cc >= this (e.g. 0.9)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cc_thresh", "--cc-thresh", type=float, metavar="T",
                      help="histogram of queries by the number of references with cc >= T")
    mode.add_argument("--k", type=int, nargs="+", metavar="K",
                      help="line plot: green queries with >= K references at cc >= cc_thresh, "
                           "vs. cc_thresh (several K: one line each)")
    p.add_argument("--step", type=float, default=0.01,
                   help="--k: cc_thresh grid spacing (default 0.01)")
    p.add_argument("--t_min", "--t-min", type=float, default=0.0,
                   help="--k: lowest cc_thresh on the grid (default 0); the grid runs to 1")
    p.add_argument("--split", default="dev", choices=("dev", "test"),
                   help="held-out split to assess (default dev)")
    p.add_argument("--pool", default="train", choices=("train", "all"),
                   help="references: training windows only (default, as the notebook's "
                        "REF_POOL) or every other window at the station")
    p.add_argument("--outdir", help="output directory (default: assess_validation/ next to "
                                    "the dataset)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = p.parse_args(argv)
    setup_logging(args.verbose)
    try:
        return assess_validation(args)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        return 130
