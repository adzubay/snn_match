"""Helpers for the station-specific siamese (triplet) notebook: loading, tf.data, evaluation, plots.

The model itself lives in the notebook. Everything here works on one station's part of a
``create-dataset`` file.
"""

from collections import Counter
from dataclasses import dataclass, field, replace

import h5py
import numpy as np


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def list_stations(path) -> Counter:
    """NET.STA -> number of windows in a create-dataset file."""
    with h5py.File(path, "r") as f:
        return Counter(f["windows/station"].asstr()[:])


@dataclass
class StationData:
    """One station's windows, triplets and validation queries (indices refer to ``X``)."""
    station: str
    X: np.ndarray                 # [n, npts, 3] float32, peak-normalised (Z, N/1, E/2)
    event_id: np.ndarray
    split: np.ndarray             # "train" | "dev" | "test" per window
    magnitude: np.ndarray
    p_time: np.ndarray            # epoch seconds
    triplets: np.ndarray          # [m, 3] anchor, positive, negative
    cc_ap: np.ndarray
    cc_an: np.ndarray
    query_pairs: np.ndarray       # [k, 2] query, reference (every reference at the station)
    query_cc: np.ndarray          # [k] their cc
    attrs: dict = field(default_factory=dict)
    eval_split: str = "dev"       # which held-out events query_pairs belong to
    held_out: dict = field(default_factory=dict)  # "dev" / "test" -> (pairs, cc)

    def for_split(self, name: str) -> "StationData":
        """The same data (arrays shared, not copied) with the queries of ``name`` ("dev" or
        "test")."""
        if name not in self.held_out:
            raise ValueError(f"no {name!r} queries in this dataset (have: "
                             f"{', '.join(self.held_out) or 'none'})")
        pairs, cc = self.held_out[name]
        return replace(self, query_pairs=pairs, query_cc=cc, eval_split=name)

    @property
    def queries(self) -> np.ndarray:
        return np.unique(self.query_pairs[:, 0])

    def summary(self) -> str:
        n = Counter(self.split)
        q = {s: len(np.unique(p[:, 0])) for s, (p, _) in self.held_out.items()}
        return (f"{self.station}: {len(self.X)} windows ({n['train']} train, {n['dev']} dev, "
                f"{n['test']} test), {len(self.triplets)} triplets from "
                f"{len(np.unique(self.triplets[:, :2]))} anchor/positive windows; queries: "
                + ", ".join(f"{q[s]} {s}" for s in q)
                + f"; window {self.X.shape[1]} samples x 3 at "
                f"{self.attrs.get('sr', float('nan')):g} Hz")


def load_station(path, netsta) -> StationData:
    """Load the windows of ``netsta`` and re-index its triplets and dev/test query pairs.

    ``query_pairs`` hold the dev queries; ``data.for_split("test")`` gives the test ones.
    Datasets from before the dev/test split (group ``val``) load with ``val`` as dev.
    """
    with h5py.File(path, "r") as f:
        stations = f["windows/station"].asstr()[:]
        if netsta not in set(stations):
            have = ", ".join(f"{s} ({n})" for s, n in Counter(stations).most_common())
            raise ValueError(f"{netsta} is not in {path}; stations there: {have}")
        keep = np.flatnonzero(stations == netsta)
        new = np.full(len(stations), -1, dtype=np.int64)
        new[keep] = np.arange(len(keep))

        tri = f["train/triplets"][:]
        sel = stations[tri[:, 0]] == netsta
        tri = tri[sel]
        assert (stations[tri] == netsta).all(), "a triplet mixes stations"
        held = {}
        for name, group in (("dev", "dev"), ("test", "test"), ("dev", "val")):
            if name in held or group not in f:
                continue
            if "all_pairs" not in f[group]:
                raise ValueError(f"{path} has no {group}/all_pairs; rebuild it with the current "
                                 "create-dataset")
            ap, acc = f[f"{group}/all_pairs"][:], f[f"{group}/all_cc"][:]
            qsel = stations[ap[:, 0]] == netsta if len(ap) else np.zeros(0, bool)
            held[name] = (new[ap[qsel]].astype(np.int32).reshape(-1, 2), acc[qsel])
        held.setdefault("dev", (np.zeros((0, 2), np.int32), np.zeros(0, np.float32)))
        split = f["windows/split"].asstr()[:][keep]
        split = np.where(split == "val", "dev", split)  # older files

        return StationData(
            station=netsta,
            X=f["X"][np.sort(keep)].astype(np.float32),
            event_id=f["windows/event_id"].asstr()[:][keep],
            split=split,
            magnitude=f["windows/magnitude"][:][keep],
            p_time=f["windows/p_time"][:][keep],
            triplets=new[tri].astype(np.int32),
            cc_ap=f["train/cc_ap"][:][sel],
            cc_an=f["train/cc_an"][:][sel],
            query_pairs=held["dev"][0],
            query_cc=held["dev"][1],
            attrs={k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()},
            held_out=held,
        )


def check_no_leakage(data: StationData) -> None:
    """Held-out (dev/test) windows must not appear in any training triplet, and each split's
    queries must be windows of that split."""
    used = np.unique(data.triplets)
    bad = used[data.split[used] != "train"]
    assert not len(bad), f"{len(bad)} held-out windows appear in training triplets"
    for name, (pairs, _) in data.held_out.items():
        q = np.unique(pairs[:, 0])
        assert (data.split[q] == name).all(), f"a {name} query is not a {name} window"
    ev = {s: set(data.event_id[data.split == s]) for s in ("train", "dev", "test")}
    assert not (ev["train"] & ev["dev"]) and not (ev["train"] & ev["test"]) \
        and not (ev["dev"] & ev["test"]), "an event is in more than one split"


def split_monitor(data: StationData, fraction: float, seed: int = 0):
    """(train rows, monitor rows) of ``data.triplets``, split by unordered positive pair.

    Both orderings of a positive pair (and all their negatives) go to the same side. The monitor
    rows only drive early stopping; the real test is the held-out validation queries.
    """
    pairs = np.sort(data.triplets[:, :2], axis=1)
    keys, inv = np.unique(pairs, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    n_mon = max(1, int(round(fraction * len(keys)))) if fraction > 0 else 0
    mon_keys = set(rng.choice(len(keys), size=n_mon, replace=False).tolist()) if n_mon else set()
    is_mon = np.array([k in mon_keys for k in inv.ravel()])
    return np.flatnonzero(~is_mon), np.flatnonzero(is_mon)


# ---------------------------------------------------------------------------
# tf.data and cropping
# ---------------------------------------------------------------------------
def crop_length(npts: int, max_shift: int) -> int:
    return npts - 2 * max_shift


def random_crop(x, max_shift: int, training: bool):
    """Crop [B, npts, 3] to [B, npts - 2*max_shift, 3]: random offset in training, centred else.

    The random offset (up to +-max_shift samples around the P-aligned centre) teaches the encoder
    to tolerate small pick errors, like the lag search in calculate-cc.
    """
    import tensorflow as tf

    if max_shift <= 0:
        return x
    n = tf.shape(x)[1] - 2 * max_shift
    if not training:
        return x[:, max_shift:max_shift + n]
    b = tf.shape(x)[0]
    off = tf.random.uniform([b], 0, 2 * max_shift + 1, dtype=tf.int32)
    idx = off[:, None] + tf.range(n)[None, :]
    return tf.gather(x, idx, batch_dims=1)


def triplet_dataset(X, triplets, batch_size, shuffle=False, seed=0):
    """tf.data of (anchor, positive, negative) batches gathered from X by index (no copies)."""
    import tensorflow as tf

    Xt = tf.constant(X)
    ds = tf.data.Dataset.from_tensor_slices(triplets.astype(np.int32))
    if shuffle:
        ds = ds.shuffle(len(triplets), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda t: (tf.gather(Xt, t[:, 0]), tf.gather(Xt, t[:, 1]), tf.gather(Xt, t[:, 2])),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def embed(encoder, X, max_shift: int, batch_size: int = 256) -> np.ndarray:
    """Encodings of every window (centred crop), [n, emb_dim]."""
    out = []
    for i in range(0, len(X), batch_size):
        xb = random_crop(X[i:i + batch_size], max_shift, training=False)
        out.append(np.asarray(encoder(xb, training=False)))
    return np.concatenate(out)


def raw_vectors(X, max_shift: int) -> np.ndarray:
    """Baseline 'encoding': the centred-crop waveform itself, flattened and unit-normalised.

    Squared distance between two of these is 2 - 2 * (zero-lag correlation), a no-learning
    reference for the trained encoder.
    """
    v = X[:, max_shift:X.shape[1] - max_shift].reshape(len(X), -1).astype(np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Retrieval evaluation
# ---------------------------------------------------------------------------
def _ndcg(gains_in_rank_order, ideal_gains, k):
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains_in_rank_order[:k] * disc[:len(gains_in_rank_order[:k])]))
    ideal = np.sort(ideal_gains)[::-1][:k]
    idcg = float(np.sum(ideal * disc[:len(ideal)]))
    return dcg / idcg if idcg > 0 else np.nan


def query_table(emb, data: StationData, pool="train", ks=(1, 5, 10), pos_cc=None,
                rank=None) -> list:
    """Per-query retrieval scores.

    For each held-out query, references are the other windows at the station (``pool="train"``:
    training events only, i.e. the known catalogue; ``"all"``: also other held-out events), ranked
    by squared embedding distance (nearest first). Scores per query:

    - ndcg@k: graded by cc (gain = max(cc, 0)); 1 when the k nearest references are the k with
      the highest cc, in that order.
    - recall@k: share of the references with cc >= pos_cc found among the k nearest.
    - best_rank: distance rank of the reference with the highest cc (1 = it is the nearest).
    - nn_cc / best_cc: cc of the nearest reference vs. the highest cc available.
    - auc: probability that a reference with cc >= pos_cc is nearer than one with cc < neg_cc
      (0.5 = no separation, 1 = every high-cc reference is nearer than every dissimilar one).

    ``rank`` overrides the ordering: a function (query, refs) -> refs in rank order (used for
    the random baseline).
    """
    pos_cc = data.attrs.get("pos_cc", 0.8) if pos_cc is None else pos_cc
    neg_cc = data.attrs.get("neg_cc", 0.5)
    rows = []
    for q in data.queries:
        sel = data.query_pairs[:, 0] == q
        refs, cc = data.query_pairs[sel, 1], data.query_cc[sel]
        if pool == "train":
            m = data.split[refs] == "train"
            refs, cc = refs[m], cc[m]
        if len(refs) < 2 or cc.max() < pos_cc:
            continue  # nothing highly correlated to retrieve in this pool
        if rank is None:
            d = np.sum((emb[refs] - emb[q]) ** 2, axis=1)
            order = np.argsort(d, kind="stable")
        else:
            order = rank(q, np.arange(len(refs)))
        pos_at = np.empty(len(refs), int)
        pos_at[order] = np.arange(len(refs))  # rank position of each reference
        hi, lo = pos_at[cc >= pos_cc], pos_at[cc < neg_cc]
        auc = float(np.mean(hi[:, None] < lo[None, :])) if len(hi) and len(lo) else np.nan
        gains = np.clip(cc, 0, None)
        best = int(np.argmax(cc))
        row = dict(query=int(q), event_id=data.event_id[q], n_refs=len(refs),
                   n_pos=int((cc >= pos_cc).sum()), best_cc=float(cc.max()),
                   nn_cc=float(cc[order[0]]),
                   best_rank=int(np.flatnonzero(order == best)[0]) + 1, auc=auc)
        for k in ks:
            row[f"ndcg@{k}"] = _ndcg(gains[order], gains, k)
            # share of the highly correlated references that are among the k nearest
            row[f"recall@{k}"] = float(np.isin(np.flatnonzero(cc >= pos_cc), order[:k]).mean())
        rows.append(row)
    return rows


def summarize(rows, ks=(1, 5, 10)) -> dict:
    if not rows:
        return {}
    out = {"queries": len(rows)}
    for k in ks:
        out[f"ndcg@{k}"] = float(np.nanmean([r[f"ndcg@{k}"] for r in rows]))
        out[f"recall@{k}"] = float(np.mean([r[f"recall@{k}"] for r in rows]))
    out["auc"] = float(np.nanmean([r["auc"] for r in rows]))
    out["median best_rank"] = float(np.median([r["best_rank"] for r in rows]))
    return out


def random_baseline(data, pool="train", ks=(1, 5, 10), n_draws=200, seed=0) -> dict:
    """Average scores of a random ranking (what an encoder that learned nothing would get)."""
    rng = np.random.default_rng(seed)
    draws = [summarize(query_table(None, data, pool, ks, rank=lambda q, r: rng.permutation(r)),
                       ks) for _ in range(n_draws)]
    return {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}


def compare_table(results: dict):
    """Print {method: summarize(...)} side by side."""
    keys = [k for k in next(iter(results.values())) if k != "queries"]
    width = max(len(m) for m in results) + 2
    cols = [max(9, len(k) + 2) for k in keys]
    print(f"{'':<{width}}" + "".join(f"{k:>{c}}" for k, c in zip(keys, cols)))
    for m, s in results.items():
        fmt = lambda k, c: (f"{s.get(k, np.nan):>{c}.1f}" if "rank" in k else f"{s.get(k, np.nan):>{c}.3f}")
        print(f"{m:<{width}}" + "".join(fmt(k, c) for k, c in zip(keys, cols)))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_history(history, title=""):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, key, label in ((axes[0], "loss", "triplet loss"),
                           (axes[1], "triplet_acc", "fraction d(a,p) < d(a,n)")):
        ax.plot(history[key], label="train")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label="monitor (held-out positive pairs)")
        ax.set(xlabel="epoch", ylabel=label, title=f"{title} {label}".strip())
        ax.grid(True, linestyle=":")
        ax.legend()
    if "triplet_acc" in history:
        axes[1].axhline(0.5, color="0.6", ls="--", lw=1)
    fig.tight_layout()
    plt.show()


def _pooled_auc(d_hi, d_lo):
    """P(d_hi < d_lo) over all (hi, lo) pairs, in O(n log n) instead of an n_hi x n_lo matrix."""
    if not len(d_hi) or not len(d_lo):
        return np.nan
    lo_sorted = np.sort(d_lo)
    n_greater = len(lo_sorted) - np.searchsorted(lo_sorted, d_hi, side="right")
    return n_greater.sum() / (len(d_hi) * len(d_lo))


def plot_distance_vs_cc(results: dict, data: StationData, pool="train", max_points=50_000,
                        seed=0):
    """Squared distance vs. cc for every query-reference pair, one panel per method.

    The AUC uses every pair; only the drawing is thinned to ``max_points`` low-cc pairs
    (high-cc pairs are always drawn). ``max_points=None`` draws everything."""
    import matplotlib.pyplot as plt

    sel = np.ones(len(data.query_pairs), bool)
    if pool == "train":
        sel = data.split[data.query_pairs[:, 1]] == "train"
    q, r = data.query_pairs[sel, 0], data.query_pairs[sel, 1]
    cc = data.query_cc[sel]
    pos = data.attrs.get("pos_cc", 0.8)
    hi = cc >= pos
    lo = cc < data.attrs.get("neg_cc", 0.5)
    bg = np.flatnonzero(~hi)
    if max_points is not None and len(bg) > max_points:
        bg = np.random.default_rng(seed).choice(bg, max_points, replace=False)
    n_bg = int((~hi).sum())
    bg_label = f"cc < {pos:g}" + (f" ({len(bg):,} of {n_bg:,} shown)" if len(bg) < n_bg else "")
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4.2), squeeze=False)
    for ax, (name, emb) in zip(axes[0], results.items()):
        diff = emb[r] - emb[q]
        d = np.einsum("ij,ij->i", diff, diff)
        ax.scatter(cc[bg], d[bg], s=4, alpha=0.3, color="0.5", edgecolors="none",
                   rasterized=True, label=bg_label)
        ax.scatter(cc[hi], d[hi], s=18, color="#d1495b", edgecolors="k", linewidths=0.3,
                   rasterized=True, label=f"cc >= {pos:g}")
        auc = _pooled_auc(d[hi], d[lo])
        ax.set(xlabel="cross-correlation with the query", ylabel="squared distance",
               title=f"{name} (pooled AUC {auc:.2f})")
        ax.grid(True, linestyle=":")
        ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def _ranked_refs(emb, data: StationData, query: int, pool="train"):
    """(refs, cc, d, dist_rank, cc_rank) for one query; ranks are 1-based over the pool."""
    sel = data.query_pairs[:, 0] == query
    refs, cc = data.query_pairs[sel, 1], data.query_cc[sel]
    if pool == "train":
        m = data.split[refs] == "train"
        refs, cc = refs[m], cc[m]
    d = np.sum((emb[refs] - emb[query]) ** 2, axis=1)
    dist_rank = np.empty(len(refs), int)
    dist_rank[np.argsort(d, kind="stable")] = np.arange(1, len(refs) + 1)
    cc_rank = np.empty(len(refs), int)
    cc_rank[np.argsort(-cc, kind="stable")] = np.arange(1, len(refs) + 1)
    return refs, cc, d, dist_rank, cc_rank


def neighbour_table(emb, data: StationData, query: int, n=5, pool="train") -> list:
    """The ``n`` nearest references of a query (plus the highest-cc one if it is not among
    them): distance rank, squared distance, cc with the query and that cc's rank in the pool."""
    refs, cc, d, dist_rank, cc_rank = _ranked_refs(emb, data, query, pool)
    show = list(np.argsort(d, kind="stable")[:n])
    best = int(np.argmin(cc_rank))
    if best not in show:
        show.append(best)
    return [dict(ref=int(refs[j]), event_id=data.event_id[refs[j]],
                 magnitude=float(data.magnitude[refs[j]]), dist_rank=int(dist_rank[j]),
                 distance=float(d[j]), cc=float(cc[j]), cc_rank=int(cc_rank[j]),
                 hours_apart=float((data.p_time[refs[j]] - data.p_time[query]) / 3600))
            for j in show]


def plot_neighbours(emb, data: StationData, query: int, n=3, pool="train"):
    """The query (black) and its n nearest references (red), labelled with distance rank,
    squared distance, cc and cc rank. Also the highest-cc reference if it is not among them."""
    import matplotlib.pyplot as plt

    table = neighbour_table(emb, data, query, n, pool)
    sr = data.attrs.get("sr", 100.0)
    t = np.arange(data.X.shape[1]) / sr - data.attrs.get("pre_pick", 0.0)
    comps = ["Z", "N/1", "E/2"]
    fig, axes = plt.subplots(len(table), 3, figsize=(14, 1.9 * len(table)), sharex=True,
                             squeeze=False)
    for row, r in enumerate(table):
        for c in range(3):
            ax = axes[row, c]
            ax.plot(t, data.X[query, :, c], color="k", lw=0.6)
            ax.plot(t, data.X[r["ref"], :, c], color="#d1495b", lw=0.6, alpha=0.85)
            ax.set_yticks([])
            if row == 0:
                ax.set_title(comps[c])
        extra = "\n(best cc)" if row == n else ""
        axes[row, 0].set_ylabel(f"#{r['dist_rank']}  d={r['distance']:.2f}\n"
                                f"cc={r['cc']:.2f}  cc #{r['cc_rank']}{extra}", rotation=0,
                                ha="right", va="center", fontsize=8)
    for c in range(3):
        axes[-1, c].set_xlabel("time from P (s)")
    fig.suptitle(f"{data.station}: held-out event {data.event_id[query]} (black, "
                 f"M{data.magnitude[query]:.2f}) vs. nearest references (red); "
                 f"#distance rank, squared distance, cc, cc rank", fontsize=10)
    fig.tight_layout()
    plt.show()


def show_query(emb, data: StationData, query: int, n=5, pool="train", label=""):
    """Print a query's nearest references with their actual cc rank, then plot them."""
    table = neighbour_table(emb, data, query, n, pool)
    refs = _ranked_refs(emb, data, query, pool)[0]
    print(f"{label}held-out event {data.event_id[query]} (M{data.magnitude[query]:.2f}), "
          f"ranked against {len(refs)} references (pool = {pool})")
    print(f"{'dist rank':>9} {'sq dist':>8} {'cc':>6} {'cc rank':>8} {'event':>12} {'M':>5} "
          f"{'hours apart':>11}")
    for i, r in enumerate(table):
        if i == n:
            print("  ... highest-cc reference, not among the nearest:")
        print(f"{r['dist_rank']:>9} {r['distance']:>8.3f} {r['cc']:>6.2f} {r['cc_rank']:>8} "
              f"{r['event_id']:>12} {r['magnitude']:>5.2f} {r['hours_apart']:>+11.1f}")
    hits = sum(r["cc_rank"] <= n for r in table[:n])
    print(f"{hits} of the {n} nearest are among the {n} highest-cc references")
    plot_neighbours(emb, data, query, n, pool)
