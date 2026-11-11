"""create-dataset: HDF5 triplet dataset for a siamese network, from the calculate-cc correlations.

Every event-station window is stored once in ``X``; triplets and validation pairs are
integer indices into it.
"""

import csv
import json
import logging
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read

from .cc import cc_dir, read_index
from .config import ConfigError
from .preprocess import read_settings

log = logging.getLogger(__name__)

COMPONENT_RANK = {"Z": 0, "N": 1, "1": 1, "E": 2, "2": 2}


def dataset_path(cfg) -> Path:
    return Path(cfg.dataset) if cfg.dataset else Path(cfg.outdir) / "dataset.h5"


def _load_pairs(cfg):
    path = cc_dir(cfg) / "cc_values.csv"
    if not path.is_file():
        raise ConfigError(f"{path} not found (run calculate-cc first)")
    by_station = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            by_station.setdefault(r["station"], []).append((r["event_1"], r["event_2"],
                                                            float(r["cc"])))
    if not by_station:
        raise ConfigError(f"{path} has no pairs")
    return by_station


def _matrix(pairs):
    """(events, C) with C[i, j] = cc of the pair (NaN where not computed, 1 on the diagonal)."""
    events = sorted({e for p in pairs for e in p[:2]})
    pos = {e: i for i, e in enumerate(events)}
    C = np.full((len(events), len(events)), np.nan, dtype=np.float32)
    np.fill_diagonal(C, 1.0)
    for e1, e2, c in pairs:
        C[pos[e1], pos[e2]] = C[pos[e2], pos[e1]] = c
    return events, C


def _mask_overlaps(mats, rows, span):
    """Blank out (NaN) pairs whose windows overlap in time; return the overlap graph.

    Two windows at a station whose P times are less than ``span`` (the window length) apart
    share samples: typically one earthquake listed twice in the catalog (cc ~ 1), or an event
    in the coda of another. Such pairs are not independent recordings, so they are never
    positives, negatives or ranking references, and their events stay on one side of the split.
    """
    graph, n = {}, 0
    for sta, (events, C) in mats.items():
        p = np.array([UTCDateTime(rows[(sta, e)]["p_time"]).timestamp for e in events])
        order = np.argsort(p)
        for a in range(len(order)):
            for b in range(a + 1, len(order)):
                i, j = order[a], order[b]
                if p[j] - p[i] >= span:
                    break
                C[i, j] = C[j, i] = np.nan
                graph.setdefault(events[i], set()).add(events[j])
                graph.setdefault(events[j], set()).add(events[i])
                n += 1
    return graph, n


def _close_over(events, graph) -> set:
    """``events`` plus everything connected to them in ``graph``."""
    out, todo = set(events), list(events)
    while todo:
        for nb in graph.get(todo.pop(), ()):
            if nb not in out:
                out.add(nb)
                todo.append(nb)
    return out


def _split_events(mats, cfg, rng):
    """Hold out val_fraction of the events that have at least one positive pair anywhere."""
    with_pos = set()
    for events, C in mats.values():
        hi = np.triu(C >= cfg.pos_cc, k=1)
        for i, j in zip(*np.nonzero(hi)):
            with_pos.update((events[i], events[j]))
    candidates = sorted(with_pos)
    n_val = int(round(cfg.val_fraction * len(candidates)))
    if cfg.val_fraction > 0 and candidates and n_val == 0:
        n_val = 1
    val = set(rng.choice(candidates, size=n_val, replace=False)) if n_val else set()
    return val, len(candidates)


def _read_window(path, s):
    """[npts, 3] float32 (Z, N/1, E/2) from a processed snippet, or raise."""
    st = read(str(path))
    st.merge(method=1)
    if len(st) != 3 or any(np.ma.is_masked(tr.data) for tr in st):
        raise ValueError(f"{path}: expected 3 gap-free components, got {len(st)} traces")
    st.traces.sort(key=lambda tr: COMPONENT_RANK.get(tr.stats.channel[-1], 9))
    if any(tr.stats.npts != s["npts"] for tr in st):
        raise ValueError(f"{path}: expected {s['npts']} samples per component")
    return np.stack([tr.data.astype(np.float32) for tr in st], axis=1)


def create_dataset(cfg) -> int:
    import h5py

    proc = read_settings(Path(cfg.outdir) / "waveforms")
    params = json.loads((cc_dir(cfg) / "cc_params.json").read_text())
    rows = {(f"{r['network']}.{r['station']}", r["event_id"]): r for r in read_index(cfg)}
    seed = cfg.seed if cfg.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    rng = np.random.default_rng(seed)

    mats = {sta: _matrix(p) for sta, p in sorted(_load_pairs(cfg).items())}
    graph, n_overlap = _mask_overlaps(mats, rows, proc["pre_pick"] + proc["post_pick"])
    if n_overlap:
        log.info("%d pairs of windows overlap in time (duplicate catalog entries or events in "
                 "each other's coda); they are excluded from triplets and ranking", n_overlap)
    val_events, n_cand = _split_events(mats, cfg, rng)
    n_drawn = len(val_events)
    val_events = _close_over(val_events, graph)
    log.info("Split (seed %d): %d of %d events with a positive pair (cc >= %g) held out for "
             "validation%s", seed, n_drawn, n_cand, cfg.pos_cc,
             f", plus {len(val_events) - n_drawn} overlapping with them" if len(val_events) > n_drawn else "")

    windows = {}  # (station, event) -> window index

    def win(sta, ev):
        return windows.setdefault((sta, ev), len(windows))

    triplets, cc_ap, cc_an = [], [], []
    vpairs, vcc, vlabel, vref_val = [], [], [], []
    apairs, acc = [], []
    n_pos_pairs = n_short = 0
    for sta, (events, C) in mats.items():
        # Every window with correlations is stored, so the reference catalogue is complete.
        for e in events:
            win(sta, e)
        is_val = np.array([e in val_events for e in events])
        train = ~is_val
        with np.errstate(invalid="ignore"):
            low = C < cfg.neg_cc   # NaN (not computed) is neither low nor high
            high = C >= cfg.pos_cc

        # --- training triplets: train events only --------------------------------
        hi = np.triu(high, k=1) & train[:, None] & train[None, :]
        for i, j in zip(*np.nonzero(hi)):
            n_pos_pairs += 1
            for a, p in ((i, j), (j, i)):  # both orderings of the positive pair
                cand = np.nonzero(low[a] & low[p] & train)[0]
                if cand.size == 0:
                    n_short += 1
                    continue
                negs = rng.choice(cand, size=min(cfg.neg_per_pos, cand.size), replace=False)
                if negs.size < cfg.neg_per_pos:
                    n_short += 1
                for k in negs:
                    triplets.append((win(sta, events[a]), win(sta, events[p]),
                                     win(sta, events[k])))
                    cc_ap.append(C[a, p])
                    cc_an.append(C[a, k])

        # --- validation: each held-out window vs. its high- and low-cc partners --
        for q in np.nonzero(is_val)[0]:
            refs_hi = np.nonzero(high[q])[0]
            refs_hi = refs_hi[refs_hi != q]
            if refs_hi.size == 0:
                continue
            refs_lo = np.nonzero(low[q])[0]
            if refs_lo.size > cfg.neg_per_pos:
                refs_lo = rng.choice(refs_lo, size=cfg.neg_per_pos, replace=False)
            for r, label in [(r, 1) for r in refs_hi] + [(r, 0) for r in refs_lo]:
                vpairs.append((win(sta, events[q]), win(sta, events[r])))
                vcc.append(C[q, r])
                vlabel.append(label)
                vref_val.append(bool(is_val[r]))
            # The query's cc with every other window at the station, for ranking metrics.
            for r in np.nonzero(np.isfinite(C[q]))[0]:
                if r != q:
                    apairs.append((win(sta, events[q]), win(sta, events[r])))
                    acc.append(C[q, r])

    if not triplets:
        raise RuntimeError(f"no training triplets: no train event pair has cc >= pos_cc "
                           f"({cfg.pos_cc:g}) with a negative (cc < {cfg.neg_cc:g}); lower pos_cc "
                           f"or add events")
    order = rng.permutation(len(triplets))
    triplets = np.asarray(triplets, dtype=np.int32)[order]
    cc_ap = np.asarray(cc_ap, dtype=np.float32)[order]
    cc_an = np.asarray(cc_an, dtype=np.float32)[order]

    keys = sorted(windows, key=windows.get)
    split = ["val" if ev in val_events else "train" for _, ev in keys]
    out = dataset_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    str_dt = h5py.string_dtype()
    with h5py.File(tmp, "w") as f:
        X = f.create_dataset("X", shape=(len(keys), proc["npts"], 3), dtype="float32",
                             chunks=(1, proc["npts"], 3))
        scale = np.empty(len(keys), dtype=np.float32)
        for n, key in enumerate(keys):
            data = _read_window(rows[key]["file"], proc)
            peak = float(np.abs(data).max()) or 1.0
            X[n] = data / peak
            scale[n] = peak
            if (n + 1) % 2000 == 0:
                log.info("%d/%d windows written", n + 1, len(keys))

        g = f.create_group("windows")
        meta = [rows[k] for k in keys]
        g["station"] = np.array([k[0] for k in keys], dtype=object).astype(str_dt)
        g["event_id"] = np.array([k[1] for k in keys], dtype=object).astype(str_dt)
        g["split"] = np.array(split, dtype=object).astype(str_dt)
        g["p_time"] = np.array([UTCDateTime(m["p_time"]).timestamp for m in meta])
        g["scale"] = scale
        for name, col in (("magnitude", "magnitude"), ("ev_latitude", "ev_latitude"),
                          ("ev_longitude", "ev_longitude"), ("ev_depth_km", "ev_depth_km"),
                          ("dist_km", "dist_km")):
            g[name] = np.array([float(m[col]) if m[col] not in ("", None) else np.nan
                                for m in meta], dtype=np.float32)

        t = f.create_group("train")
        t["triplets"] = triplets
        t["cc_ap"] = cc_ap
        t["cc_an"] = cc_an

        v = f.create_group("val")
        v["pairs"] = np.asarray(vpairs, dtype=np.int32).reshape(-1, 2)
        v["cc"] = np.asarray(vcc, dtype=np.float32)
        v["label"] = np.asarray(vlabel, dtype=np.int8)
        v["ref_is_val"] = np.asarray(vref_val, dtype=bool)
        v["all_pairs"] = np.asarray(apairs, dtype=np.int32).reshape(-1, 2)
        v["all_cc"] = np.asarray(acc, dtype=np.float32)

        f.attrs["layout"] = ("X[i] = window i, (time, channel Z N/1 E/2), divided by its peak "
                             "|amplitude| (windows/scale). train/triplets rows = (anchor, "
                             "positive, negative) window indices. val/pairs rows = (query, "
                             "reference) with query a held-out window; label 1 = cc >= pos_cc, "
                             "0 = cc < neg_cc. val/all_pairs + val/all_cc: each query's cc with "
                             "every other window at its station.")
        f.attrs["sr"] = proc["sr"]
        f.attrs["pre_pick"] = proc["pre_pick"]
        f.attrs["post_pick"] = proc["post_pick"]
        f.attrs["pos_cc"] = cfg.pos_cc
        f.attrs["neg_cc"] = cfg.neg_cc
        f.attrs["neg_per_pos"] = cfg.neg_per_pos
        f.attrs["val_fraction"] = cfg.val_fraction
        f.attrs["seed"] = seed
        f.attrs["val_events"] = json.dumps(sorted(val_events))
        f.attrs["processing"] = json.dumps(proc)
        f.attrs["cc_params"] = json.dumps(params)
    tmp.replace(out)

    n_val_win = sum(s == "val" for s in split)
    vlabel = np.asarray(vlabel)
    log.info("Training: %d positive pairs -> %d triplets (both orderings, up to %d negatives "
             "each; %d orderings had fewer negatives available)", n_pos_pairs, len(triplets),
             cfg.neg_per_pos, n_short)
    log.info("Validation: %d query windows from %d events; %d high-cc pairs (%d with a training "
             "window) and %d low-cc pairs", len({p[0] for p in vpairs}), len(val_events),
             int((vlabel == 1).sum()), int(((vlabel == 1) & ~np.asarray(vref_val, bool)).sum())
             if vpairs else 0, int((vlabel == 0).sum()))
    log.info("Wrote %s: %d unique windows (%d train, %d val; %d in triplets) of %d samples x 3; "
             "%d query-reference cc values for ranking", out, len(keys), len(keys) - n_val_win,
             n_val_win, len(set(triplets.ravel())), proc["npts"], len(acc))
    return 0
