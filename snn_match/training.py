"""Helpers for the siamese (triplet) notebook: loading, tf.data, evaluation, plots.

The model itself lives in the notebook. Everything here works on one or several stations of a
``create-dataset`` file. With several stations one encoder is trained on all of them, but every
triplet uses windows of a single station, and every held-out query is only ranked against
windows of its own station.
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
    """The windows, triplets and held-out queries of one or more stations (indices refer to
    ``X``). Triplets and query pairs never mix stations (see ``check_no_leakage``)."""
    stations: tuple               # the NET.STA codes loaded
    window_station: np.ndarray    # NET.STA of each window
    X: np.ndarray                 # [n, npts, 3] float32, peak-normalised (Z, N/1, E/2)
    event_id: np.ndarray
    split: np.ndarray             # "train" | "dev" | "test" per window
    magnitude: np.ndarray
    p_time: np.ndarray            # epoch seconds
    triplets: np.ndarray          # [m, 3] anchor, positive, negative
    cc_ap: np.ndarray
    cc_an: np.ndarray
    query_pairs: np.ndarray       # [k, 2] query, reference (every reference at its station)
    query_cc: np.ndarray          # [k] their cc
    attrs: dict = field(default_factory=dict)
    eval_split: str = "dev"       # which held-out events query_pairs belong to
    held_out: dict = field(default_factory=dict)  # "dev" / "test" -> (pairs, cc)
    path: str = ""                # the dataset file

    @property
    def station(self) -> str:
        """The station code if one is loaded, else a short label like "3 stations"."""
        return self.stations[0] if len(self.stations) == 1 else f"{len(self.stations)} stations"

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
        head = (f"{self.station}: {len(self.X)} windows ({n['train']} train, {n['dev']} dev, "
                f"{n['test']} test), {len(self.triplets)} triplets from "
                f"{len(np.unique(self.triplets[:, :2]))} anchor/positive windows; queries: "
                + ", ".join(f"{q[s]} {s}" for s in q)
                + f"; window {self.X.shape[1]} samples x 3 at "
                f"{self.attrs.get('sr', float('nan')):g} Hz")
        if len(self.stations) == 1:
            return head
        tri = Counter(self.window_station[self.triplets[:, 0]])
        qs = {s: Counter(self.window_station[np.unique(p[:, 0])])
              for s, (p, _) in self.held_out.items()}
        lines = [head, f"  {'station':<12} {'windows':>8} {'train':>6} {'dev':>5} {'test':>5} "
                       f"{'triplets':>9} " + " ".join(f"{s + ' q':>7}" for s in qs)]
        for sta in self.stations:
            m = self.window_station == sta
            c = Counter(self.split[m])
            lines.append(f"  {sta:<12} {int(m.sum()):>8} {c['train']:>6} {c['dev']:>5} "
                         f"{c['test']:>5} {tri[sta]:>9} "
                         + " ".join(f"{qs[s][sta]:>7}" for s in qs))
        return "\n".join(lines)


def _station_list(stations, have) -> list:
    """None / "all" -> every station in ``have``; "A,B" or a list -> those (checked)."""
    if stations is None or (isinstance(stations, str) and stations.strip().lower() == "all"):
        return sorted(have)
    if isinstance(stations, str):
        stations = [s.strip() for s in stations.split(",") if s.strip()]
    sel = list(dict.fromkeys(stations))
    missing = [s for s in sel if s not in have]
    if missing or not sel:
        listing = ", ".join(f"{s} ({n})" for s, n in have.most_common())
        raise ValueError(f"not in the dataset: {', '.join(missing) or '(no station given)'}; "
                         f"stations there: {listing}")
    return sel


def _read_rows(ds, idx) -> np.ndarray:
    """ds[idx] for sorted indices, read as contiguous runs (a station's windows are one block
    in create-dataset files, so this is a few slices instead of one read per window)."""
    if len(idx) == ds.shape[0]:
        return ds[:]
    out = np.empty((len(idx),) + ds.shape[1:], dtype=ds.dtype)
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    pos = 0
    for run in np.split(idx, breaks):
        if len(run):
            out[pos:pos + len(run)] = ds[int(run[0]):int(run[-1]) + 1]
            pos += len(run)
    return out


def load_stations(path, stations=None) -> StationData:
    """Load the windows of ``stations`` (None or "all": every station; or "NET.STA,NET.STA" or a
    list) with their triplets and dev/test query pairs, re-indexed into the loaded ``X``.

    Every triplet and query pair in a create-dataset file belongs to one station, so selecting
    stations keeps them whole. ``query_pairs`` hold the dev queries; ``data.for_split("test")``
    gives the test ones. Datasets from before the dev/test split (group ``val``) load with
    ``val`` as dev.
    """
    with h5py.File(path, "r") as f:
        win_sta = f["windows/station"].asstr()[:]
        sel = _station_list(stations, Counter(win_sta))
        keep = np.flatnonzero(np.isin(win_sta, sel))
        new = np.full(len(win_sta), -1, dtype=np.int64)
        new[keep] = np.arange(len(keep))

        tri = f["train/triplets"][:]
        tsel = np.isin(win_sta[tri[:, 0]], sel)
        tri = tri[tsel]
        held = {}
        for name, group in (("dev", "dev"), ("test", "test"), ("dev", "val")):
            if name in held or group not in f:
                continue
            if "all_pairs" not in f[group]:
                raise ValueError(f"{path} has no {group}/all_pairs; rebuild it with the current "
                                 "create-dataset")
            ap, acc = f[f"{group}/all_pairs"][:], f[f"{group}/all_cc"][:]
            qsel = np.isin(win_sta[ap[:, 0]], sel) if len(ap) else np.zeros(0, bool)
            held[name] = (new[ap[qsel]].astype(np.int32).reshape(-1, 2), acc[qsel])
        held.setdefault("dev", (np.zeros((0, 2), np.int32), np.zeros(0, np.float32)))
        split = f["windows/split"].asstr()[:][keep]
        split = np.where(split == "val", "dev", split)  # older files

        data = StationData(
            stations=tuple(sel),
            window_station=win_sta[keep],
            X=_read_rows(f["X"], keep).astype(np.float32),
            event_id=f["windows/event_id"].asstr()[:][keep],
            split=split,
            magnitude=f["windows/magnitude"][:][keep],
            p_time=f["windows/p_time"][:][keep],
            triplets=new[tri].astype(np.int32).reshape(-1, 3),
            cc_ap=f["train/cc_ap"][:][tsel],
            cc_an=f["train/cc_an"][:][tsel],
            query_pairs=held["dev"][0],
            query_cc=held["dev"][1],
            attrs={k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()},
            held_out=held,
            path=str(path),
        )
    if (data.triplets < 0).any() or any((p < 0).any() for p, _ in held.values()):
        raise ValueError("a triplet or query pair refers to a window of an unloaded station; "
                         "the dataset mixes stations (rebuild it with the current create-dataset)")
    return data


def load_station(path, netsta) -> StationData:
    """One station's data (``load_stations(path, [netsta])``)."""
    return load_stations(path, [netsta])


def check_no_leakage(data: StationData) -> None:
    """Held-out (dev/test) windows must not appear in any training triplet, each split's
    queries must be windows of that split, no event may be in two splits, and no triplet or
    query pair may mix stations."""
    used = np.unique(data.triplets)
    bad = used[data.split[used] != "train"]
    assert not len(bad), f"{len(bad)} held-out windows appear in training triplets"
    for name, (pairs, _) in data.held_out.items():
        q = np.unique(pairs[:, 0])
        assert (data.split[q] == name).all(), f"a {name} query is not a {name} window"
    ev = {s: set(data.event_id[data.split == s]) for s in ("train", "dev", "test")}
    assert not (ev["train"] & ev["dev"]) and not (ev["train"] & ev["test"]) \
        and not (ev["dev"] & ev["test"]), "an event is in more than one split"
    ws = data.window_station
    t = ws[data.triplets]
    n_mix = int(np.sum((t[:, 0] != t[:, 1]) | (t[:, 0] != t[:, 2])))
    assert not n_mix, f"{n_mix} triplets mix stations"
    for name, (pairs, _) in data.held_out.items():
        assert (ws[pairs[:, 0]] == ws[pairs[:, 1]]).all(), \
            f"a {name} query is paired with another station's window"


def cap_per_station(data: StationData, rows, max_per_station, seed: int = 0,
                    pos_cc_bin: float = None) -> np.ndarray:
    """At most ``max_per_station`` of the triplet ``rows`` per station, drawn at random.

    The number of triplets grows with the square of a station's event count, so one busy
    station can dominate training. ``None`` keeps every row.

    ``pos_cc_bin`` (optional, a cc width such as 0.05): within each station, spread the draw as
    evenly as possible over anchor-positive cc bins of that width, counted up from the dataset's
    pos_cc ([pos_cc, pos_cc + w), [pos_cc + w, pos_cc + 2w), ...). A bin with too few triplets
    gives all it has and its unused share goes to the other bins. Positive pairs just above
    pos_cc far outnumber near-repeats close to cc 1, so the uniform draw is mostly the former;
    balanced, the near-repeats are drawn as often. Without it the draw is exactly as before.
    """
    rows = np.asarray(rows)
    if max_per_station is None:
        return rows
    rng = np.random.default_rng(seed)
    sta = data.window_station[data.triplets[rows, 0]]
    if pos_cc_bin is not None:
        from .sampling import balanced_draw

        lo = data.attrs.get("pos_cc", float(np.min(data.cc_ap[rows])) if len(rows) else 0.0)
        pbin = np.floor((data.cc_ap[rows] - lo) / pos_cc_bin).astype(np.int64)
    out = []
    for s in np.unique(sta):
        m = sta == s
        r = rows[m]
        if len(r) <= max_per_station:
            out.append(r)
        elif pos_cc_bin is None:
            out.append(rng.choice(r, size=max_per_station, replace=False))
        else:
            out.append(balanced_draw(rng, r, pbin[m], max_per_station))
    return np.sort(np.concatenate(out)) if out else rows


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


def _cc_file(data: StationData, cc_values=None):
    """calculate-cc's cc_matrix.h5 for ``data``: ``cc_values`` if given, else cc/cc_matrix.h5 in
    the dataset's folder or the one above it (<outdir>/dataset.h5 or <outdir>/datasets/*.h5)."""
    from pathlib import Path

    from .cc import CC_FILE

    if cc_values:
        path = Path(cc_values)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found")
        return path
    here = Path(data.path).resolve().parent
    tried = [d / "cc" / CC_FILE for d in (here, here.parent)]
    for path in tried:
        if path.is_file():
            return path
    raise FileNotFoundError(f"no {CC_FILE} at {' or '.join(map(str, tried))}; pass cc_values= "
                            "(calculate-cc output)")


def graded_triplets(data: StationData, per_anchor: int = 10, min_gap: float = 0.1,
                    cc_floor: float = 0.2, bin_width: float = 0.1, seed: int = 0,
                    cc_values=None, verbose: bool = True) -> StationData:
    """The same data with ``triplets`` / ``cc_ap`` / ``cc_an`` replaced by triplets drawn from
    the whole cc range, for a triplet loss whose margin grows with the cc gap.

    create-dataset's triplets only cover the tails (cc >= pos_cc vs. cc < neg_cc), so nothing
    teaches the order of the pairs in between. Here every pair of *training* windows at a
    station with a cc in calculate-cc's cc_matrix.h5 is a candidate (``cc_values`` defaults to
    cc/cc_matrix.h5 next to the dataset or one folder up; windows overlapping in time are left out, as in
    create-dataset). For each training window as anchor, ``2 x per_anchor`` references are
    drawn from its row with weights 1 / (number of its references in that ``bin_width`` cc
    bin), so the rare high- and mid-cc partners are not swamped by the low-cc bulk. They are
    paired up, the higher-cc one becoming the positive. A triplet is kept when
    ``max(cc_ap, cc_floor) - max(cc_an, cc_floor) >= min_gap``: below ``cc_floor`` the cc is
    mostly lag-search noise, so two low-cc references are never ordered against each other.

    Held-out (dev/test) windows never appear, so ``check_no_leakage`` still holds. One
    station's matrix is in memory at a time (float16).
    """
    from .cc import iter_cc

    path = _cc_file(data, cc_values)
    rng = np.random.default_rng(seed)
    index = {(st, e): k for k, (st, e) in enumerate(zip(data.window_station, data.event_id))
             if data.split[k] == "train"}
    span = data.attrs.get("pre_pick", 0.0) + data.attrs.get("post_pick", 0.0)
    triplets, cc_ap, cc_an = [], [], []
    for s in iter_cc(path, stations=set(data.stations), dtype=np.float16):
        idx = np.array([index.get((s.station, e), -1) for e in s.events], dtype=np.int64)
        ok = np.flatnonzero(idx >= 0)
        C = s.cc[np.ix_(ok, ok)]
        del s
        win, n = idx[ok], len(ok)
        pt = data.p_time[win]
        for a in range(n):
            c = C[a].astype(np.float32)
            valid = np.isfinite(c) & (np.abs(pt - pt[a]) >= span)   # also drops a itself
            refs = np.flatnonzero(valid)
            if len(refs) < 2:
                continue
            cf = np.maximum(c[refs], cc_floor)
            b = np.floor((cf - cc_floor) / bin_width).astype(np.int64)
            w = 1.0 / np.bincount(b)[b]
            r = rng.choice(len(refs), size=(per_anchor, 2), p=w / w.sum())
            c1, c2 = cf[r[:, 0]], cf[r[:, 1]]
            good = np.abs(c1 - c2) >= min_gap
            if not good.any():
                continue
            r, first = r[good], (c1 >= c2)[good]
            p = refs[np.where(first, r[:, 0], r[:, 1])]
            q = refs[np.where(first, r[:, 1], r[:, 0])]
            triplets.append(np.column_stack([np.full(len(p), win[a]), win[p], win[q]]))
            cc_ap.append(c[p])
            cc_an.append(c[q])
        del C
    if not triplets:
        raise RuntimeError("no graded triplets: no pairs of training windows with a cc found")
    out = replace(data, triplets=np.concatenate(triplets).astype(np.int32),
                  cc_ap=np.concatenate(cc_ap).astype(np.float32),
                  cc_an=np.concatenate(cc_an).astype(np.float32))
    if verbose:
        gap = np.maximum(out.cc_ap, cc_floor) - np.maximum(out.cc_an, cc_floor)
        print(f"graded triplets: {len(out.triplets):,} (dataset had {len(data.triplets):,}); "
              f"cc gap (floored at {cc_floor:g}) median {np.median(gap):.2f}, 10-90% "
              f"{np.percentile(gap, 10):.2f}-{np.percentile(gap, 90):.2f}")
    return out


def cc_gap_margin(data: StationData, rows, scale: float, cc_floor: float = 0.2) -> np.ndarray:
    """Per-triplet margin ``scale x (max(cc_ap, floor) - max(cc_an, floor))`` for ``rows``.

    Encodings lie on the unit sphere, where squared distance is 2 - 2 cos, so ``scale = 2``
    asks for cos similarity to follow cc exactly (d(a,n) - d(a,p) >= 2 x the cc gap);
    smaller scales ask only for the order with a proportionally smaller gap."""
    rows = np.asarray(rows)
    return (scale * (np.maximum(data.cc_ap[rows], cc_floor)
                     - np.maximum(data.cc_an[rows], cc_floor))).astype(np.float32)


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
    T = tf.constant(triplets.astype(np.int32))
    if shuffle:
        # Permute the whole index array in one op per epoch (a fresh seed each iteration),
        # instead of ds.shuffle(len(triplets)), which fills a ~1M-element buffer one element
        # at a time at the start of every epoch.
        ds = tf.data.Dataset.random(seed=seed, rerandomize_each_iteration=True).take(1)
        ds = ds.flat_map(lambda s: tf.data.Dataset.from_tensor_slices(
            tf.random.experimental.stateless_shuffle(T, seed=tf.stack([s, 0]))))
    else:
        ds = tf.data.Dataset.from_tensor_slices(T)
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


_GROUPS = {}  # id(query_pairs) -> (weakref to it, grouping): reused by repeated query_table calls


def _group_by_query(pairs):
    """(queries, starts, counts, order) of ``pairs`` grouped by query: the pairs of queries[i]
    are rows order[starts[i]:starts[i] + counts[i]] (order None: pairs already sorted by query,
    as subsample_by_cc returns them). Cached per array, so random_baseline's draws and
    station_breakdown's stations don't regroup millions of pairs every time."""
    import weakref

    hit = _GROUPS.get(id(pairs))
    if hit is not None and hit[0]() is pairs:
        return hit[1]
    qcol = pairs[:, 0]
    order = (None if len(qcol) < 2 or np.all(qcol[1:] >= qcol[:-1])
             else np.argsort(qcol, kind="stable"))
    queries, starts, counts = np.unique(qcol if order is None else qcol[order],
                                        return_index=True, return_counts=True)
    out = (queries, starts, counts, order)
    for k in [k for k, (ref, _) in _GROUPS.items() if ref() is None]:
        del _GROUPS[k]  # arrays that no longer exist
    try:
        _GROUPS[id(pairs)] = (weakref.ref(pairs), out)
    except TypeError:  # a view type that can't be weak-referenced: just don't cache
        pass
    return out


def _avg_rank(x):
    """Ranks 1..n of x, ties sharing their average rank (cc is float16, so ties are common)."""
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(cnt)
    return ((ends - cnt + 1 + ends) / 2.0)[inv.ravel()]


def _spearman(pos_at, cc, q, bin_width=None, per_bin=None, seed=0):
    """Rank correlation of nearness with cc over a query's references (1 = the distance order is
    the cc order, 0 = unrelated). With ``bin_width`` / ``per_bin`` set, at most ``per_bin``
    references per cc bin take part (chosen at random, fixed by seed and query), so the bulk of
    noise-level references doesn't decide the score. NaN with fewer than 3 references or no
    spread in cc."""
    idx = np.arange(len(cc))
    if bin_width is not None and per_bin is not None:
        rng = np.random.default_rng([seed, int(q)])
        b = np.floor(cc / bin_width).astype(np.int64)
        idx = np.concatenate([rng.choice(g, per_bin, replace=False) if len(g) > per_bin else g
                              for g in (idx[b == u] for u in np.unique(b))])
    if len(idx) < 3:
        return np.nan
    rc, rn = _avg_rank(cc[idx]), _avg_rank(-pos_at[idx])   # nearer = higher rank
    rc, rn = rc - rc.mean(), rn - rn.mean()
    den = np.sqrt((rc ** 2).sum() * (rn ** 2).sum())
    return float((rc * rn).sum() / den) if den > 0 else np.nan


def query_table(emb, data: StationData, pool="train", ks=(1, 5, 10), pos_cc=None,
                rank=None, station=None, recall="pos_cc", k_pos_cc=None,
                gain_floor=0.0, spearman_bin=None, spearman_per_bin=None,
                spearman_seed=0, query_emb=None) -> list:
    """Per-query retrieval scores.

    For each held-out query, references are the other windows at the query's own station
    (never another station's) (``pool="train"``:
    training events only, i.e. the known catalogue; ``"all"``: also other held-out events), ranked
    by squared embedding distance (nearest first). Scores per query:

    - ndcg@k: graded by cc (gain = max(cc - gain_floor, 0), so references at or below the floor
      earn nothing: a noise-level nearest neighbour is a miss, not partial credit); 1 when the
      k nearest references are the k with the highest cc, in that order. A query with no
      reference above the floor gets NaN (not counted in the averages).
    - recall@k, ``recall="pos_cc"``: share of the references with cc >= pos_cc found among the
      k nearest. ``recall="top_cc"``: share of the k highest-cc references that are among the k
      nearest (no threshold; references tied with the k-th highest cc all count as top-k, at
      most k hits; k is capped at the number of references).
    - best_rank: distance rank of the reference with the highest cc (1 = it is the nearest).
    - nn_cc / best_cc: cc of the nearest reference vs. the highest cc available.
    - auc: probability that a reference with cc >= pos_cc is nearer than one with cc < neg_cc
      (0.5 = no separation, 1 = every high-cc reference is nearer than every dissimilar one).
    - spearman: rank correlation between nearness and cc over the query's references (1 = the
      distance order is exactly the cc order, 0 = unrelated, as for a random ranking). With
      ``spearman_bin`` / ``spearman_per_bin`` set, at most ``spearman_per_bin`` references per
      ``spearman_bin``-wide cc bin take part, so every part of the cc range counts alike instead
      of the noise-level bulk deciding the score.

    ``k_pos_cc`` set: recall uses a per-query k instead of ``ks``, the number of the query's
    references with cc >= ``k_pos_cc`` (stored as ``k_pos``). recall@k_pos is the share of its
    k_pos nearest references that have cc >= k_pos_cc (1 = every highly similar reference is
    ranked first); a query with none gets NaN (not counted in the averages). ndcg stays at ``ks``.

    ``rank`` overrides the ordering: a function (query, refs) -> refs in rank order (used for
    the random baseline). ``station`` limits the queries to one NET.STA. ``query_emb`` (same
    shape as ``emb``) encodes the queries differently from the references: query q is
    ``query_emb[q]``, its references stay ``emb[refs]`` (e.g. queries cropped off-centre, to
    test pick-error tolerance).
    """
    if recall not in ("pos_cc", "top_cc"):
        raise ValueError(f"recall must be 'pos_cc' or 'top_cc', not {recall!r}")
    ks = tuple(k for k in ks if k != "k_pos")   # per-query k is set by k_pos_cc alone
    pos_cc = data.attrs.get("pos_cc", 0.8) if pos_cc is None else pos_cc
    neg_cc = data.attrs.get("neg_cc", 0.5)
    rows = []
    queries, starts, counts, by_q = _group_by_query(data.query_pairs)
    if station is not None:
        m = data.window_station[queries] == station
        queries, starts, counts = queries[m], starts[m], counts[m]
    for q, s0, n in zip(queries, starts, counts):
        sel = slice(s0, s0 + n) if by_q is None else by_q[s0:s0 + n]
        refs, cc = data.query_pairs[sel, 1], data.query_cc[sel]
        if pool == "train":
            m = data.split[refs] == "train"
            refs, cc = refs[m], cc[m]
        if len(refs) < 2 or cc.max() < pos_cc:
            continue  # nothing highly correlated to retrieve in this pool
        if rank is None:
            qv = (emb if query_emb is None else query_emb)[q]
            d = np.sum((emb[refs] - qv) ** 2, axis=1)
            order = np.argsort(d, kind="stable")
        else:
            order = rank(q, np.arange(len(refs)))
        pos_at = np.empty(len(refs), int)
        pos_at[order] = np.arange(len(refs))  # rank position of each reference
        hi, lo = pos_at[cc >= pos_cc], pos_at[cc < neg_cc]
        auc = float(np.mean(hi[:, None] < lo[None, :])) if len(hi) and len(lo) else np.nan
        gains = np.clip(cc - gain_floor, 0, None)   # ndcg gain: cc above the floor
        best = int(np.argmax(cc))
        row = dict(query=int(q), station=str(data.window_station[q]),
                   event_id=data.event_id[q], n_refs=len(refs),
                   n_pos=int((cc >= pos_cc).sum()), best_cc=float(cc.max()),
                   nn_cc=float(cc[order[0]]),
                   best_rank=int(np.flatnonzero(order == best)[0]) + 1, auc=auc,
                   spearman=_spearman(pos_at, cc, q, spearman_bin, spearman_per_bin,
                                      spearman_seed))
        if k_pos_cc is not None:
            # per-query k: as many nearest references as there are highly similar ones
            kp = int((cc >= k_pos_cc).sum())
            row["k_pos"] = kp
            row["recall@k_pos"] = float((cc[order[:kp]] >= k_pos_cc).sum()) / kp if kp else np.nan
        for k in ks:
            row[f"ndcg@{k}"] = _ndcg(gains[order], gains, k)
            if k_pos_cc is not None:
                continue
            if recall == "top_cc":
                # share of the k highest-cc references that are among the k nearest
                kk = min(k, len(cc))
                kth = np.partition(cc, len(cc) - kk)[len(cc) - kk]   # k-th highest cc
                row[f"recall@{k}"] = min(kk, int((cc[order[:kk]] >= kth).sum())) / kk
            else:
                # share of the highly correlated references that are among the k nearest
                row[f"recall@{k}"] = float(np.isin(np.flatnonzero(cc >= pos_cc), order[:k]).mean())
        rows.append(row)
    return rows


def subsample_by_cc(data: StationData, bin_width: float = 0.05, per_bin: int = 50,
                    pool: str = "train", seed: int = 0, verbose: bool = True,
                    min_pos_cc: float = None, min_k: int = None,
                    noise_cc: float = None, keep_cc: float = None) -> StationData:
    """The same data with each query's references cut down to at most ``per_bin`` per cc bin.

    For every held-out query, its references at its own station (training windows only for
    ``pool="train"``, any split for ``"all"``) are grouped into cc bins of width ``bin_width``
    ([0, 0.05), [0.05, 0.1), ...; negative cc too) and up to ``per_bin`` of each bin are kept,
    chosen at random (``seed``). Ranking a few hundred stratified references per query instead
    of the whole catalogue makes query_table / random_baseline / station_breakdown /
    plot_distance_vs_cc fast, while keeping every part of the cc range, above all the rare
    high-cc partners, represented.

    When a query has fewer than ``per_bin`` references in a bin, all of them are kept, and one
    warning lists, per bin, how many queries were short and how many pairs they had.

    The scores are then relative to this sample, not the full catalogue: low-cc references are
    under-sampled, so e.g. ``best_rank`` is a rank among ~``per_bin`` x (number of bins)
    references. Compare methods only on the same subsample (same arguments).

    ``min_pos_cc`` (optional) first drops every query whose best partner in the pool has
    cc < ``min_pos_cc``. Datasets built with different ``pos_cc`` pick their queries with
    different thresholds; with the same ``min_pos_cc`` (at least the largest ``pos_cc`` of the
    datasets compared) they are scored on queries chosen by the same rule. Below the dataset's
    own ``pos_cc`` it has no effect: the dataset holds no queries without a partner at
    ``pos_cc``, and query_table skips queries without one in the pool.

    ``min_k`` / ``noise_cc`` (optional, together) then also drop every query with fewer than
    ``min_k`` references in the pool at cc >= ``noise_cc``: queries with too few pairings above
    the noise level have few references whose cc says anything, so their ndcg / recall@k mostly
    score noise. Both filters count the full pool, before the subsampling (the same counts as
    ``assess-validation --k``).

    ``keep_cc`` (optional) keeps every reference with cc >= ``keep_cc``, however crowded its bin,
    so a per-query k counted on the subsample (query_table with ``k_pos_cc``) equals the count in
    the full pool.
    """
    import warnings

    pairs, cc = data.query_pairs, data.query_cc
    if pool == "train":
        m = data.split[pairs[:, 1]] == "train"
        pairs, cc = pairs[m], cc[m]
    elif pool != "all":
        raise ValueError("pool must be 'train' or 'all'")
    if min_pos_cc is not None and len(cc):
        pos_cc = data.attrs.get("pos_cc")
        if pos_cc is not None and min_pos_cc < pos_cc:
            warnings.warn(f"min_pos_cc {min_pos_cc:g} is below this dataset's pos_cc {pos_cc:g}, "
                          f"so queries are still only those with a partner at cc >= {pos_cc:g}",
                          stacklevel=2)
        uq, inv = np.unique(pairs[:, 0], return_inverse=True)
        best = np.full(len(uq), -np.inf, np.float32)
        np.maximum.at(best, inv, cc)
        m = best[inv] >= min_pos_cc
        if verbose:
            print(f"{data.eval_split} pool={pool}: {int((best >= min_pos_cc).sum())} of {len(uq)} "
                  f"queries have a partner with cc >= min_pos_cc {min_pos_cc:g}")
        pairs, cc = pairs[m], cc[m]
    if min_k:
        if noise_cc is None:
            raise ValueError("min_k needs noise_cc (the cc a reference must reach to count)")
        if len(cc):
            uq, inv = np.unique(pairs[:, 0], return_inverse=True)
            n_above = np.bincount(inv[cc >= noise_cc], minlength=len(uq))
            m = n_above[inv] >= min_k
            if verbose:
                print(f"{data.eval_split} pool={pool}: {int((n_above >= min_k).sum())} of {len(uq)} "
                      f"queries have >= {min_k} references with cc >= {noise_cc:g}")
            pairs, cc = pairs[m], cc[m]
    if per_bin is None or not len(cc):
        return replace(data, query_pairs=pairs, query_cc=cc)

    b = np.floor(cc / bin_width).astype(np.int64)
    # sort by (query, bin) with a random number in the low 32 bits: within each (query, bin)
    # group the order is random, so its first per_bin pairs are a random sample of it
    b0, nb = b.min(), b.max() - b.min() + 1
    key = (pairs[:, 0].astype(np.int64) * nb + (b - b0)) << 32
    key |= np.random.default_rng(seed).integers(0, 2 ** 32, len(cc), dtype=np.int64)
    order = np.argsort(key)
    del key
    q_s, b_s = pairs[order, 0], b[order]
    first = np.r_[True, (q_s[1:] != q_s[:-1]) | (b_s[1:] != b_s[:-1])]
    starts = np.flatnonzero(first)
    sizes = np.diff(np.r_[starts, len(order)])
    pos = np.arange(len(order)) - np.repeat(starts, sizes)
    keep = order[pos < per_bin]   # still sorted by query
    # always keep each query's highest-cc reference, so a query that passed min_pos_cc still
    # has its partner above it (a crowded bin's random sample could otherwise drop it)
    by_cc = np.lexsort((cc, pairs[:, 0]))                    # by query, then cc ascending
    last = np.r_[pairs[by_cc[1:], 0] != pairs[by_cc[:-1], 0], True]
    keep = np.union1d(keep, by_cc[last])                     # + each query's highest-cc pair
    if keep_cc is not None:
        keep = np.union1d(keep, np.flatnonzero(cc >= keep_cc))   # + every pair at/above keep_cc

    # shortfall per bin, counting queries with no pair in a bin as having 0
    g_q, g_b = q_s[starts], b_s[starts]
    uq, qi = np.unique(g_q, return_inverse=True)
    bins = np.arange(g_b.min(), g_b.max() + 1)
    avail = np.zeros((len(uq), len(bins)), np.int64)
    avail[qi, g_b - bins[0]] = sizes
    short = []
    for j, bj in enumerate(bins):
        a = avail[:, j]
        n_short = int((a < per_bin).sum())
        if n_short:
            s = a[a < per_bin]
            short.append(f"  cc [{bj * bin_width:+.2f}, {(bj + 1) * bin_width:+.2f}): "
                         f"{n_short} of {len(uq)} queries have fewer than {per_bin} pairs "
                         f"(available: min {s.min()}, median {np.median(s):g}, max {s.max()})")
    if short:
        warnings.warn(f"subsample_by_cc ({data.eval_split}, pool={pool}): not enough pairs in "
                      f"some cc bins; using every available pair there:\n" + "\n".join(short),
                      stacklevel=2)
    if verbose:
        print(f"{data.eval_split} pool={pool}: kept {len(keep):,} of {len(cc):,} query-reference "
              f"pairs ({len(uq)} queries, up to {per_bin} per {bin_width:g}-wide cc bin)")
    return replace(data, query_pairs=pairs[keep], query_cc=cc[keep])


def plot_k_pos(rows, k_pos_cc, title=""):
    """Histogram of the per-query k (references with cc >= ``k_pos_cc``) over query_table rows
    computed with ``k_pos_cc`` set, in widening bins (0, 1, 2, 3-4, 5-9, 10-19, ...)."""
    import matplotlib.pyplot as plt
    from .validation import bin_label, k_bins

    kp = np.array([r["k_pos"] for r in rows if "k_pos" in r], dtype=int)
    if not len(kp):
        print("no per-query k: score with k_pos_cc set")
        return
    edges = k_bins(int(kp.max()))
    counts = np.bincount(np.searchsorted(edges, kp, side="right") - 1, minlength=len(edges) - 1)
    x = np.arange(len(edges) - 1)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(x) + 2), 3.6), constrained_layout=True)
    ax.bar(x, counts, width=0.8, color="#257de0")
    for xi, c in zip(x, counts):
        if c:
            ax.text(xi, c, f"{c:,}", ha="center", va="bottom", fontsize=7, color="#59636e")
    ax.set_xticks(x, [bin_label(a, b) for a, b in zip(edges[:-1], edges[1:])], rotation=45,
                  ha="right", fontsize=8)
    ax.set_xlabel(f"k = references with cc >= {k_pos_cc:g} (recall uses the k nearest)")
    ax.set_ylabel("queries")
    ax.set_title(f"{title}{len(kp):,} queries, median k {np.median(kp):g}", fontsize=10)
    ax.grid(axis="y", color="#d0d7de", lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    plt.show()


def summarize(rows, ks=(1, 5, 10)) -> dict:
    """Mean of each score over the queries where it is defined, and under "n <score>" the
    number of those queries (AUC, for one, needs a reference below neg_cc as well). Rows scored
    with k_pos_cc give recall@k_pos (and its pooled version) instead of recall@k."""
    if not rows:
        return {}
    ks = tuple(k for k in ks if k != "k_pos")
    per_query_k = "k_pos" in rows[0]
    out = {"queries": len(rows)}
    n = {}

    def mean(key):
        v = np.array([r[key] for r in rows], dtype=float)
        n[key] = int(np.isfinite(v).sum())
        out[key] = float(np.nanmean(v)) if n[key] else np.nan

    for k in ks:
        mean(f"ndcg@{k}")
    if per_query_k:
        mean("recall@k_pos")
        kp = np.array([r["k_pos"] for r in rows])
        ok = kp > 0
        # pooled recall: hits over all queries / sum of their k, so a query with k near-repeats
        # weighs k times as much as one with a single near-repeat (the mean weighs them equally)
        hits = np.array([r["recall@k_pos"] for r in rows], dtype=float)[ok] * kp[ok]
        out["pooled recall@k_pos"] = float(hits.sum() / kp[ok].sum()) if ok.any() else np.nan
        n["pooled recall@k_pos"] = int(ok.sum())
    else:
        for k in ks:
            mean(f"recall@{k}")
    mean("spearman")
    mean("auc")
    out["median best_rank"] = float(np.median([r["best_rank"] for r in rows]))
    n["median best_rank"] = len(rows)
    if per_query_k:
        out["median k_pos"] = float(np.median(kp[ok])) if ok.any() else np.nan
        n["median k_pos"] = int(ok.sum())
    out.update({f"n {key}": c for key, c in n.items()})
    return out


def random_baseline(data, pool="train", ks=(1, 5, 10), n_draws=None, seed=0,
                    station=None, target=10_000, recall="pos_cc", k_pos_cc=None,
                    gain_floor=0.0, spearman_bin=None, spearman_per_bin=None) -> dict:
    """Average scores of a random ranking (what an encoder that learned nothing would get).

    ``n_draws`` random rankings of every query; None picks enough draws for about ``target``
    query rankings in all (5 to 200 draws), since the average is over queries and draws alike:
    a few draws suffice with thousands of queries, a single station's few dozen need more."""
    rng = np.random.default_rng(seed)
    rand = lambda q, r: rng.permutation(r)
    first = summarize(query_table(None, data, pool, ks, rank=rand, station=station, recall=recall,
                                  k_pos_cc=k_pos_cc, gain_floor=gain_floor,
                                  spearman_bin=spearman_bin, spearman_per_bin=spearman_per_bin), ks)
    if not first:
        return {}
    if n_draws is None:
        n_draws = int(np.clip(np.ceil(target / first["queries"]), 5, 200))
    draws = [first] + [summarize(query_table(None, data, pool, ks, rank=rand, station=station, recall=recall,
                                             k_pos_cc=k_pos_cc, gain_floor=gain_floor,
                                  spearman_bin=spearman_bin, spearman_per_bin=spearman_per_bin), ks) for _ in range(n_draws - 1)]
    # query counts are the same in every draw (they depend on the cc values, not the ranking)
    return {k: first[k] if k == "queries" or k.startswith("n ") else
            float(np.mean([d[k] for d in draws])) for k in draws[0]}


def station_breakdown(embeddings: dict, data: StationData, pool="train", ks=(1, 5, 10),
                      metric=None, seed=0, n_draws=None, recall="pos_cc", k_pos_cc=None,
                      gain_floor=0.0, spearman_bin=None, spearman_per_bin=None) -> dict:
    """Print one row per station: its scored queries and ``metric`` (default ndcg@max(ks)) for
    each encoding in ``embeddings`` ({name: emb}) and for a random ranking.

    Every query is ranked only against its own station's windows, so each row is that
    station's retrieval quality. Returns {station: {method: summary}}.
    """
    metric = metric or f"ndcg@{ks[-1]}"
    rows = {name: query_table(e, data, pool, ks, recall=recall, k_pos_cc=k_pos_cc,
                              gain_floor=gain_floor, spearman_bin=spearman_bin,
                              spearman_per_bin=spearman_per_bin)
            for name, e in embeddings.items()}
    names = list(embeddings) + ["random"]
    width = max([len(s) for s in data.stations] + [7]) + 2
    cols = [max(9, len(n) + 2) for n in names]
    print(f"{metric} per station (pool = {pool}, {data.eval_split} queries)")
    print(f"{'station':<{width}}{'queries':>8}" + "".join(f"{n:>{c}}" for n, c in zip(names, cols)))
    out = {}
    for sta in data.stations:
        res = {name: summarize([r for r in rr if r["station"] == sta], ks)
               for name, rr in rows.items()}
        first = next(iter(res.values()), {}) if res else {}
        n_q = first.get(f"n {metric}", first.get("queries", 0))   # queries behind ``metric``
        # fewer random rankings per station than overall: ~3000 per station is enough there
        res["random"] = (random_baseline(data, pool, ks, n_draws, seed, station=sta, target=3000,
                                         recall=recall, k_pos_cc=k_pos_cc,
                                         gain_floor=gain_floor, spearman_bin=spearman_bin,
                                         spearman_per_bin=spearman_per_bin)
                         if n_q else {})
        out[sta] = res
        print(f"{sta:<{width}}{n_q:>8}" + "".join(f"{res[n].get(metric, np.nan):>{c}.3f}"
                                                   for n, c in zip(names, cols)))
    return out


def compare_table(results: dict):
    """Print {method: summarize(...)} side by side, then the number of queries behind each
    score: one "queries used" row when every method used the same ones, else one per method."""
    first = next(iter(results.values()))
    keys = [k for k in first if k != "queries" and not k.startswith("n ")]
    width = max([len(m) for m in results] + [len("queries used")]) + 2
    cols = [max(9, len(k) + 2) for k in keys]
    print(f"{'':<{width}}" + "".join(f"{k:>{c}}" for k, c in zip(keys, cols)))
    for m, s in results.items():
        fmt = lambda k, c: (f"{s.get(k, np.nan):>{c}.1f}" if k.startswith("median")
                            else f"{s.get(k, np.nan):>{c}.3f}")
        print(f"{m:<{width}}" + "".join(fmt(k, c) for k, c in zip(keys, cols)))
    counts = {m: tuple(s.get(f"n {k}", s.get("queries")) for k in keys) for m, s in results.items()}
    cnt = lambda v, c: f"{'-' if v is None else v:>{c}}"
    if len(set(counts.values())) == 1:
        print(f"{'queries used':<{width}}" + "".join(cnt(v, c) for v, c in
                                                     zip(next(iter(counts.values())), cols)))
    else:
        for m, vals in counts.items():
            print(f"{'n ' + m:<{width}}" + "".join(cnt(v, c) for v, c in zip(vals, cols)))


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


def all_station_pairs(data: StationData, cc_values=None, station=None):
    """(i, j, cc) for every pair of windows at the same loaded station in calculate-cc's
    cc_matrix.h5 (calculate-cc only correlates within a station).

    ``cc_values`` defaults to cc/cc_matrix.h5 next to the dataset or one folder up.
    ``station`` limits the pairs to one station (all loaded stations by default). Pairs whose
    windows overlap in time are left out, as in create-dataset.
    """
    from .cc import iter_cc

    path = _cc_file(data, cc_values)
    index = {(st, e): k for k, (st, e) in enumerate(zip(data.window_station, data.event_id))}
    wanted = set(data.stations) if station is None else {station}
    span = data.attrs.get("pre_pick", 0.0) + data.attrs.get("post_pick", 0.0)
    ii, jj, cc = [], [], []
    for s in iter_cc(path, stations=wanted):
        idx = np.array([index.get((s.station, e), -1) for e in s.events], dtype=np.int64)
        ok = np.nonzero(idx >= 0)[0]
        C = s.cc[np.ix_(ok, ok)]
        w = idx[ok]
        for a in range(len(ok) - 1):
            row = C[a, a + 1:]
            keep = np.isfinite(row)
            b = np.nonzero(keep)[0] + a + 1
            keep_b = np.abs(data.p_time[w[b]] - data.p_time[w[a]]) >= span
            b = b[keep_b]
            ii.append(np.full(b.size, w[a], np.int64))
            jj.append(w[b])
            cc.append(C[a, b])
        del s, C
    if not ii:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    return (np.concatenate(ii), np.concatenate(jj),
            np.concatenate(cc).astype(np.float32))


def _pair_distances(emb, i, j, max_gram=20_000, chunk=1_000_000):
    """Squared distances for index pairs: via the Gram matrix of the windows involved when
    there are at most ``max_gram`` of them (cheap for wide raw vectors), else in chunks."""
    e = np.asarray(emb, dtype=np.float32)
    u, inv = np.unique(np.concatenate([i, j]), return_inverse=True)
    if len(u) <= max_gram:
        eu = e[u]
        sq = np.einsum("ij,ij->i", eu, eu)
        gram = eu @ eu.T
        a, b = inv[:len(i)], inv[len(i):]
        return np.maximum(sq[a] + sq[b] - 2 * gram[a, b], 0.0)
    out = np.empty(len(i), np.float32)
    for k in range(0, len(i), chunk):
        diff = e[i[k:k + chunk]] - e[j[k:k + chunk]]
        out[k:k + chunk] = np.einsum("ij,ij->i", diff, diff)
    return out


# Palette (dataviz reference instance): one-hue blue ramp for density, categorical slots 2-3
# for the high-cc marks drawn over it, neutral ink for the trend.
_DENSITY_RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
_HELD_OUT = "#eb6834"   # orange
_TRAINING = "#1baf7a"   # aqua
_INK = "#52514e"


def _cc_distance_trend(cc, d, width=0.05, min_count=20):
    """Bin centres, median and 10th/90th percentile of d per cc bin (bins with >= min_count)."""
    edges = np.arange(np.floor(cc.min() / width) * width, 1 + width, width)
    idx = np.digitize(cc, edges) - 1
    out = []
    for k in range(len(edges) - 1):
        dk = d[idx == k]
        if len(dk) >= min_count:
            out.append((edges[k] + width / 2, *np.percentile(dk, [50, 10, 90])))
    return np.array(out).reshape(-1, 4)


def plot_distance_vs_cc(results: dict, data: StationData, pool="train", style="density",
                        points="queries", cc_values=None, bins=(100, 80), max_points=50_000,
                        seed=0, station=None, per_station=True):
    """Squared distance vs. cc, one panel per method.

    ``points="queries"`` (default): every query-reference pair of ``data``'s held-out split
    (references limited by ``pool``). ``points="all"``: every pair of windows at the station
    with a cc in calculate-cc's cc_matrix.h5 (see ``all_station_pairs``), training pairs
    included.

    ``style="density"`` (default) draws every pair: a 2-D histogram with log-scaled counts, so
    a bin holding a single pair is still visible (sparse mid-cc pairs are not hidden by the
    dense low-cc cloud), the median distance per 0.05-cc bin with its 10-90% band, and each
    high-cc pair (cc >= pos_cc) as a marker: orange if it involves a held-out window, aqua if
    both windows were in training (the model was fit on those). ``style="scatter"`` draws
    points instead, thinning the low-cc ones at random to ``max_points`` (``None`` = all);
    random thinning under-represents sparse regions.

    By default comparisons are per station: one figure per loaded station (``station=None``),
    or only the figure of ``station``. The cc-distance trend and the AUC then never mix
    stations, since distances at one station need not be on the same scale as at another even
    with a shared encoder. ``per_station=False`` (with ``station=None``) instead draws one
    figure with the pairs of every loaded station together, as a single overview; each pair is
    still two windows of one station, but the trend and AUC are computed over all of them.
    Returns {station: {method: AUC}}, with the key "all" for the combined figure.

    The AUC in each title uses every pair in that figure."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    if station is None and per_station and len(data.stations) > 1:
        return {sta: plot_distance_vs_cc(results, data, pool, style, points, cc_values, bins,
                                         max_points, seed, station=sta).get(sta, {})
                for sta in data.stations}
    if station is not None and station not in data.stations:
        raise ValueError(f"{station} is not loaded (have: {', '.join(data.stations)})")

    if points == "all":
        q, r, cc = all_station_pairs(data, cc_values, station)
        seen = (data.split[q] == "train") & (data.split[r] == "train")
        xlabel = "cross-correlation"
    elif points == "queries":
        sel = np.ones(len(data.query_pairs), bool)
        if pool == "train":
            sel = data.split[data.query_pairs[:, 1]] == "train"
        q, r = data.query_pairs[sel, 0], data.query_pairs[sel, 1]
        cc = data.query_cc[sel]
        seen = data.split[q] == "train"  # always False: queries are held-out windows
        xlabel = "cross-correlation with the query"
    else:
        raise ValueError("points must be 'queries' or 'all'")
    if station is not None:
        m = data.window_station[q] == station
        q, r, cc, seen = q[m], r[m], cc[m], seen[m]
    key = station if station is not None else (data.stations[0] if len(data.stations) == 1
                                               else "all")
    where = key if key != "all" else f"{len(data.stations)} stations (all pairs)"
    if not len(cc):
        print(f"{where}: no pairs to plot")
        return {}
    if style not in ("density", "scatter"):
        raise ValueError("style must be 'density' or 'scatter'")
    pos = data.attrs.get("pos_cc", 0.8)
    hi = cc >= pos
    lo = cc < data.attrs.get("neg_cc", 0.5)
    cmap = LinearSegmentedColormap.from_list("density", _DENSITY_RAMP)

    fig, axes = plt.subplots(1, len(results), figsize=(5.8 * len(results), 4.4), squeeze=False)
    aucs = {}
    for ax, (name, emb) in zip(axes[0], results.items()):
        if points == "all":
            d = _pair_distances(emb, q, r)
        else:
            diff = emb[r] - emb[q]
            d = np.einsum("ij,ij->i", diff, diff)

        if style == "density":
            cc_edges = np.linspace(min(0.0, float(cc.min())), 1.0, bins[0] + 1)
            d_edges = np.linspace(0.0, float(d.max()) * 1.02 or 1.0, bins[1] + 1)
            *_, im = ax.hist2d(cc, d, bins=[cc_edges, d_edges], cmap=cmap, cmin=1,
                               norm=LogNorm(vmin=1), rasterized=True)
            fig.colorbar(im, ax=ax, label="pairs per bin", pad=0.02)
            trend = _cc_distance_trend(cc, d)
            if len(trend):
                ax.fill_between(trend[:, 0], trend[:, 2], trend[:, 3], color=_INK, alpha=0.15,
                                linewidth=0, label="10-90% of pairs")
                ax.plot(trend[:, 0], trend[:, 1], color=_INK, lw=2, label="median distance")
        else:
            bg = np.flatnonzero(~hi)
            if max_points is not None and len(bg) > max_points:
                bg = np.random.default_rng(seed).choice(bg, max_points, replace=False)
            n_bg = int((~hi).sum())
            ax.scatter(cc[bg], d[bg], s=4, alpha=0.3, color="0.5", edgecolors="none",
                       rasterized=True, label=f"cc < {pos:g}" + (
                           f" ({len(bg):,} of {n_bg:,} shown)" if len(bg) < n_bg else ""))

        for m, color, label in ((hi & seen, _TRAINING, f"cc >= {pos:g}, both training"),
                                (hi & ~seen, _HELD_OUT, f"cc >= {pos:g}" + (
                                    ", held-out window" if points == "all" else ""))):
            if m.any():
                ax.scatter(cc[m], d[m], s=40, color=color, edgecolors="white", linewidths=1.0,
                           zorder=3, label=f"{label} ({int(m.sum()):,})")
        auc = aucs[name] = _pooled_auc(d[hi], d[lo])
        ax.set(xlabel=xlabel, ylabel="squared distance",
               title=f"{where} {name}: {len(cc):,} pairs, AUC {auc:.2f}")
        ax.grid(True, linestyle=":", linewidth=0.5, color="0.8")
        ax.set_axisbelow(True)
    # One legend for all panels, below them, so it never covers data.
    handles, labels = {}, []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in handles:
                handles[lab] = h
                labels.append(lab)
    fig.legend([handles[lab] for lab in labels], labels, loc="lower center",
               ncol=len(labels), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()
    return {key: aucs}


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
    fig.suptitle(f"{data.window_station[query]}: held-out event {data.event_id[query]} (black, "
                 f"M{data.magnitude[query]:.2f}) vs. nearest references (red); "
                 f"#distance rank, squared distance, cc, cc rank", fontsize=10)
    fig.tight_layout()
    plt.show()


def show_query(emb, data: StationData, query: int, n=5, pool="train", label=""):
    """Print a query's nearest references with their actual cc rank, then plot them."""
    table = neighbour_table(emb, data, query, n, pool)
    refs = _ranked_refs(emb, data, query, pool)[0]
    print(f"{label}{data.window_station[query]}: held-out event {data.event_id[query]} "
          f"(M{data.magnitude[query]:.2f}), ranked against {len(refs)} references at that "
          f"station (pool = {pool})")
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


def recall_example(emb, data: StationData, query: int, k: int = 10, pool="train",
                   pos_cc=None) -> dict:
    """Show what recall@k measures for one query: its ``k`` nearest references (by squared
    distance) with their cc, next to its ``k`` highest-cc references with their distance.

    ``*`` marks a reference that is in both lists. Then both recall@k versions of query_table:
    "top_cc" (share of the k highest-cc references among the k nearest; references tied with
    the k-th highest cc count as top-k) and "pos_cc" (share of the partners with
    cc >= pos_cc among the k nearest). Pass the same ``data`` as to query_table (e.g. the
    subsampled dev set) to get the same numbers as its table. Returns both recalls.
    """
    refs, cc, d, dist_rank, cc_rank = _ranked_refs(emb, data, query, pool)
    if len(refs) < 2:
        raise ValueError(f"query {query} has fewer than 2 references in pool {pool!r}")
    pos_cc = data.attrs.get("pos_cc", 0.8) if pos_cc is None else pos_cc
    kk = min(k, len(refs))
    near = np.argsort(d, kind="stable")[:kk]
    top = np.argsort(-cc, kind="stable")[:kk]
    kth = cc[top[-1]]                       # k-th highest cc: anything at or above it is top-k
    in_top = cc >= kth
    hits_top = min(kk, int(in_top[near].sum()))
    n_pos = int((cc >= pos_cc).sum())
    hits_pos = int((cc[near] >= pos_cc).sum())

    print(f"{data.window_station[query]}: {data.eval_split} event {data.event_id[query]} "
          f"(M{data.magnitude[query]:.2f}), {len(refs)} references at that station "
          f"(pool = {pool})")
    head = f"{'dist rank':>9} {'sq dist':>8} {'cc':>6} {'cc rank':>8}"
    print(f"  {'the ' + str(kk) + ' nearest':<34}  |  {'the ' + str(kk) + ' highest cc':<34}")
    print(f"  {head}  |  {'cc rank':>8} {'cc':>6} {'sq dist':>8} {'dist rank':>9}")
    for a, b in zip(near, top):
        ma = "*" if in_top[a] else " "
        mb = "*" if dist_rank[b] <= kk else " "
        print(f"{ma} {dist_rank[a]:>9} {d[a]:>8.3f} {cc[a]:>6.2f} {cc_rank[a]:>8}  |"
              f"{mb} {cc_rank[b]:>8} {cc[b]:>6.2f} {d[b]:>8.3f} {dist_rank[b]:>9}")
    print(f"* = in both lists (left: cc >= {kth:.2f}, the cc at rank {kk}; right: among the "
          f"{kk} nearest)")
    r_top = hits_top / kk
    r_pos = hits_pos / n_pos if n_pos else np.nan
    print(f"recall@{k} top_cc = {hits_top}/{kk} = {r_top:.2f} | recall@{k} pos_cc = "
          f"{hits_pos}/{n_pos} partners with cc >= {pos_cc:g} = {r_pos:.2f}")
    return {"top_cc": r_top, "pos_cc": r_pos}


# ---------------------------------------------------------------------------
# Saving and loading the encoder
# ---------------------------------------------------------------------------
def _meta_path(path):
    from pathlib import Path

    p = Path(path)
    return p.with_name(p.name + ".json")


def save_encoder(encoder, path, data: StationData, settings: dict = None, history=None) -> None:
    """Save the encoder (.keras) plus <path>.json: stations, dataset, input shape, settings, the
    per-epoch training history (for load_history / plot_history) and the events it was trained
    on (used by load_encoder to detect dev/test leakage)."""
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    encoder.save(path)
    write_encoder_meta(path, data, encoder.input_shape[1:], encoder.output_shape[-1],
                       settings, history)


def write_encoder_meta(path, data: StationData, input_shape, emb_dim, settings: dict = None,
                       history=None) -> None:
    """Write <path>.json next to a saved encoder (any framework): see save_encoder."""
    import json

    from obspy import UTCDateTime

    train_events = sorted(set(data.event_id[np.unique(data.triplets)]))
    meta = dict(station=data.station, stations=list(data.stations), dataset=str(data.path),
                created=str(UTCDateTime()),
                input_shape=list(input_shape), emb_dim=int(emb_dim),
                settings=settings or {},
                split={k: data.attrs.get(k) for k in ("seed", "pos_cc", "neg_cc", "val_fraction",
                                                      "test_fraction", "test_after")},
                history={k: [float(v) for v in vals] for k, vals in (history or {}).items()},
                train_events=train_events)
    _meta_path(path).write_text(json.dumps(meta, indent=1, default=str))


def load_history(path):
    """The training history saved with an encoder by save_encoder, or None if it has none
    (encoders saved before histories were recorded)."""
    import json

    mp = _meta_path(path)
    if not mp.is_file():
        return None
    return json.loads(mp.read_text()).get("history") or None


def load_encoder(path, data: StationData, input_shape):
    """Load a saved encoder and check it against these stations and dataset.

    Raises if its input shape differs from ``input_shape`` (window length or MAX_SHIFT_S
    changed). Warns if some loaded stations were not in its training data, or if it was trained
    on events that are dev/test events here: its scores on those events would then be inflated.
    """
    import tensorflow as tf

    encoder = tf.keras.models.load_model(path, compile=False)
    have = tuple(encoder.input_shape[1:])
    if have != tuple(input_shape):
        raise ValueError(f"{path} takes input {have} but this dataset/notebook needs "
                         f"{tuple(input_shape)} (window length or MAX_SHIFT_S differ)")
    check_encoder_meta(path, data)
    return encoder


def check_encoder_meta(path, data: StationData) -> None:
    """Print a saved encoder's <path>.json summary and warn about station or dev/test leakage
    (any framework): see load_encoder."""
    import json
    import warnings

    meta = {}
    mp = _meta_path(path)
    if mp.is_file():
        meta = json.loads(mp.read_text())
        trained_sta = meta.get("stations") or [meta.get("station")]
        print(f"loaded {path}: trained {meta.get('created', '?')} on "
              f"{', '.join(map(str, trained_sta))} from "
              f"{meta.get('dataset')} ({len(meta.get('train_events', []))} training events)")
        if meta.get("settings"):
            print("  settings:", ", ".join(f"{k}={v}" for k, v in meta["settings"].items()))
        unseen = [s for s in data.stations if s not in trained_sta]
        if unseen:
            warnings.warn(f"encoder was not trained on {', '.join(unseen)} (trained on "
                          f"{', '.join(map(str, trained_sta))})")
        trained = set(meta.get("train_events", []))
        for name in ("dev", "test"):
            held = set(data.event_id[data.split == name])
            leak = trained & held
            if leak:
                warnings.warn(f"{len(leak)} of this dataset's {len(held)} {name} events were in "
                              f"the encoder's training data; its {name} scores will be inflated "
                              f"(it was trained on a different split)")
        if not any(trained & set(data.event_id[data.split == s]) for s in ("dev", "test")):
            print("  no dev/test event of this dataset was in its training data")
    else:
        warnings.warn(f"{mp} not found: cannot check which events this encoder was trained on")
        print(f"loaded {path}")
