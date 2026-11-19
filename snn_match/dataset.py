"""create-dataset: HDF5 triplet dataset for a siamese network, from the calculate-cc correlations.

Every event-station window is stored once in ``X``; triplets and validation pairs are
integer indices into it.
"""

import csv
from collections import Counter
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


def _split_events(mats, cfg, rng, graph, ev_time):
    """{event: "train" | "dev" | "test"} and the number of events with a positive pair.

    Test: every event at or after ``test_after`` if it is set, else ``test_fraction`` of the
    events that have a positive pair (cc >= pos_cc) anywhere, drawn at random. Dev:
    ``val_fraction`` of the events with a positive pair, drawn from those not in test. Events
    whose windows overlap (``graph``) always end up on the same side.

    The split is per event, not per event-station window: an earthquake recorded at several
    stations is in the same group at all of them, so a model trained on several stations never
    sees a dev/test earthquake through another station's recording.
    """
    all_events = {e for events, _ in mats.values() for e in events}
    with_pos = set()
    for events, C in mats.values():
        with np.errstate(invalid="ignore"):
            hi = np.triu(C >= cfg.pos_cc, k=1)
        for i, j in zip(*np.nonzero(hi)):
            with_pos.update((events[i], events[j]))
    cands = sorted(with_pos)

    def draw(pool, fraction, of):
        n = int(round(fraction * of))
        if fraction > 0 and pool and n == 0:
            n = 1
        n = min(n, len(pool))
        return set(rng.choice(sorted(pool), size=n, replace=False)) if n else set()

    if cfg.test_after is not None:
        test = {e for e in all_events if ev_time[e] >= cfg.test_after}
    else:
        test = draw(cands, cfg.test_fraction, len(cands))
    test = _close_over(test, graph)
    dev = _close_over(draw(set(cands) - test, cfg.val_fraction, len(cands)), graph) - test
    split = {e: "test" if e in test else "dev" if e in dev else "train" for e in all_events}
    return split, len(cands)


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


def _check_single_station(win_sta, triplets, held) -> None:
    """Every triplet and every dev/test pair must use windows of one station only."""
    if len(triplets):
        t = win_sta[triplets]
        bad = int(np.sum((t[:, 0] != t[:, 1]) | (t[:, 0] != t[:, 2])))
        if bad:
            raise RuntimeError(f"{bad} triplets mix stations")
    for name, h in held.items():
        for key in ("pairs", "all_pairs"):
            pr = np.asarray(h[key], dtype=np.int64).reshape(-1, 2)
            if len(pr) and (win_sta[pr[:, 0]] != win_sta[pr[:, 1]]).any():
                raise RuntimeError(f"{name}/{key} pairs a query with another station's window")


def _log_per_station(win_sta, split, triplets, held) -> None:
    """One log line per station: windows by split, triplets, dev and test queries."""
    tri_sta = Counter(win_sta[triplets[:, 0]]) if len(triplets) else Counter()
    queries = {name: Counter(win_sta[np.unique(np.asarray(h["pairs"], dtype=np.int64)
                                               .reshape(-1, 2)[:, 0])])
               for name, h in held.items()}
    stations = sorted(set(win_sta))
    log.info("Per station (triplets and dev/test queries never mix stations):")
    for sta in stations:
        m = win_sta == sta
        n = Counter(split[m])
        log.info("  %-12s %5d windows (%d train, %d dev, %d test), %6d triplets, %d dev / %d "
                 "test queries", sta, int(m.sum()), n["train"], n["dev"], n["test"],
                 tri_sta[sta], queries["dev"][sta], queries["test"][sta])
    no_tri = [s for s in stations if not tri_sta[s]]
    if no_tri:
        log.warning("%d station(s) have no training triplets (no train pair with cc >= pos_cc "
                    "and a negative): %s", len(no_tri), ", ".join(no_tri))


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
    ev_time = {ev: UTCDateTime(r["origin_time"]) for (_, ev), r in rows.items()}
    ev_split, n_cand = _split_events(mats, cfg, rng, graph, ev_time)
    n_ev = Counter(ev_split.values())
    how = (f"test = events from {cfg.test_after}" if cfg.test_after is not None
           else f"test = {cfg.test_fraction:g} of them at random")
    log.info("Split (seed %d; %d events with a positive pair cc >= %g; dev = %g of them, %s): "
             "%d train, %d dev, %d test events", seed, n_cand, cfg.pos_cc, cfg.val_fraction, how,
             n_ev["train"], n_ev["dev"], n_ev["test"])

    windows = {}  # (station, event) -> window index

    def win(sta, ev):
        return windows.setdefault((sta, ev), len(windows))

    triplets, cc_ap, cc_an = [], [], []
    held = {s: dict(pairs=[], cc=[], label=[], ref_split=[], all_pairs=[], all_cc=[])
            for s in ("dev", "test")}
    n_pos_pairs = n_short = 0
    for sta, (events, C) in mats.items():
        # Every window with correlations is stored, so the reference catalogue is complete.
        for e in events:
            win(sta, e)
        ev_sp = np.array([ev_split[e] for e in events])
        train = ev_sp == "train"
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

        # --- dev / test: each held-out window vs. its high- and low-cc partners -------
        for q in np.nonzero(ev_sp != "train")[0]:
            h = held[ev_sp[q]]
            refs_hi = np.nonzero(high[q])[0]
            refs_hi = refs_hi[refs_hi != q]
            if refs_hi.size == 0:
                continue
            refs_lo = np.nonzero(low[q])[0]
            if refs_lo.size > cfg.neg_per_pos:
                refs_lo = rng.choice(refs_lo, size=cfg.neg_per_pos, replace=False)
            for r, label in [(r, 1) for r in refs_hi] + [(r, 0) for r in refs_lo]:
                h["pairs"].append((win(sta, events[q]), win(sta, events[r])))
                h["cc"].append(C[q, r])
                h["label"].append(label)
                h["ref_split"].append(ev_sp[r])
            # The query's cc with every other window at the station, for ranking metrics.
            for r in np.nonzero(np.isfinite(C[q]))[0]:
                if r != q:
                    h["all_pairs"].append((win(sta, events[q]), win(sta, events[r])))
                    h["all_cc"].append(C[q, r])

    if not triplets:
        raise RuntimeError(f"no training triplets: no train event pair has cc >= pos_cc "
                           f"({cfg.pos_cc:g}) with a negative (cc < {cfg.neg_cc:g}); lower pos_cc "
                           f"or add events")
    order = rng.permutation(len(triplets))
    triplets = np.asarray(triplets, dtype=np.int32)[order]
    cc_ap = np.asarray(cc_ap, dtype=np.float32)[order]
    cc_an = np.asarray(cc_an, dtype=np.float32)[order]

    keys = sorted(windows, key=windows.get)
    split = [ev_split[ev] for _, ev in keys]
    win_sta = np.array([k[0] for k in keys], dtype=object)
    _check_single_station(win_sta, triplets, held)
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

        for name, h in held.items():
            v = f.create_group(name)
            v["pairs"] = np.asarray(h["pairs"], dtype=np.int32).reshape(-1, 2)
            v["cc"] = np.asarray(h["cc"], dtype=np.float32)
            v["label"] = np.asarray(h["label"], dtype=np.int8)
            v["ref_split"] = np.array(h["ref_split"], dtype=object).astype(str_dt)
            v["all_pairs"] = np.asarray(h["all_pairs"], dtype=np.int32).reshape(-1, 2)
            v["all_cc"] = np.asarray(h["all_cc"], dtype=np.float32)

        f.attrs["layout"] = ("X[i] = window i, (time, channel Z N/1 E/2), divided by its peak "
                             "|amplitude| (windows/scale); windows/station gives its NET.STA. "
                             "train/triplets rows = (anchor, positive, negative) window indices "
                             "(train events only, all three at one station). dev/ and "
                             "test/ (held-out events; tune on dev, report test once): pairs rows "
                             "= (query, reference); label 1 = cc >= pos_cc, 0 = cc < neg_cc; "
                             "all_pairs + all_cc: each query's cc with every other window at its "
                             "station.")
        f.attrs["sr"] = proc["sr"]
        f.attrs["pre_pick"] = proc["pre_pick"]
        f.attrs["post_pick"] = proc["post_pick"]
        f.attrs["pos_cc"] = cfg.pos_cc
        f.attrs["neg_cc"] = cfg.neg_cc
        f.attrs["neg_per_pos"] = cfg.neg_per_pos
        f.attrs["val_fraction"] = cfg.val_fraction
        f.attrs["test_fraction"] = cfg.test_fraction
        f.attrs["test_after"] = str(cfg.test_after) if cfg.test_after is not None else ""
        f.attrs["seed"] = seed
        f.attrs["stations"] = json.dumps(sorted(mats))
        for name in ("dev", "test"):
            f.attrs[f"{name}_events"] = json.dumps(sorted(e for e, s in ev_split.items()
                                                          if s == name))
        f.attrs["processing"] = json.dumps(proc)
        f.attrs["cc_params"] = json.dumps(params)
    tmp.replace(out)

    n_win = Counter(split)
    _log_per_station(win_sta, np.asarray(split), triplets, held)
    log.info("Training: %d positive pairs -> %d triplets (both orderings, up to %d negatives "
             "each; %d orderings had fewer negatives available)", n_pos_pairs, len(triplets),
             cfg.neg_per_pos, n_short)
    for name, h in held.items():
        lab, ref = np.asarray(h["label"]), np.asarray(h["ref_split"])
        log.info("%s: %d query windows; %d high-cc pairs (%d with a training window) and %d "
                 "low-cc pairs", name.capitalize(), len({p[0] for p in h["pairs"]}),
                 int((lab == 1).sum()), int(((lab == 1) & (ref == "train")).sum()),
                 int((lab == 0).sum()))
        if not h["pairs"]:
            log.warning("No %s query has a cc >= pos_cc partner; %s scores will be empty",
                        name, name)
    log.info("Wrote %s: %d unique windows (%d train, %d dev, %d test; %d in triplets) of %d "
             "samples x 3", out, len(keys), n_win["train"], n_win["dev"], n_win["test"],
             len(set(triplets.ravel())), proc["npts"])
    return 0
