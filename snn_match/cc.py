"""calculate-cc: cross-correlation of the fetch-wf-events snippets between events at each station."""

import csv
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read

from .config import ConfigError
from .preprocess import read_settings

log = logging.getLogger(__name__)

CC_COLUMNS = ["station", "event_1", "event_2", "cc", "shift_s", "shifts_s"]


# ---------------------------------------------------------------------------
# Paths and inputs
# ---------------------------------------------------------------------------
def index_path(cfg) -> Path:
    return Path(cfg.outdir) / "event_waveforms.csv"


def cc_dir(cfg) -> Path:
    return Path(cfg.outdir) / "cc"


def read_index(cfg) -> list:
    path = index_path(cfg)
    if not path.is_file():
        raise ConfigError(f"snippet index not found: {path} (run fetch-wf-events first)")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ConfigError(f"{path} lists no snippets")
    return rows


def cc_params(cfg) -> dict:
    """Settings that define the correlation, with defaults filled in.

    The snippets' own processing (band, rate, window) comes from waveforms/processing.json.
    """
    proc = read_settings(Path(cfg.outdir) / "waveforms")
    pre_pick, post_pick = proc["pre_pick"], proc["post_pick"]
    shift = cfg.cc_max_shift
    pre = cfg.cc_pre if cfg.cc_pre is not None else pre_pick - shift
    post = cfg.cc_post if cfg.cc_post is not None else post_pick - shift
    if pre < 0 or post <= 0 or pre + post <= 0:
        raise ConfigError("the correlation window is empty: need cc_pre >= 0 and cc_post > 0 "
                          "(defaults pre_pick - cc_max_shift, post_pick - cc_max_shift)")
    if pre + shift > pre_pick + 1e-9 or post + shift > post_pick + 1e-9:
        raise ConfigError(f"cc_pre + cc_max_shift ({pre + shift:g} s) must not exceed the "
                          f"snippets' pre_pick ({pre_pick:g} s), nor cc_post + cc_max_shift "
                          f"({post + shift:g} s) their post_pick ({post_pick:g} s)")
    return dict(freqmin=proc["freqmin"], freqmax=proc["freqmax"], sr=proc["sr"], cc_pre=pre,
                cc_post=post, max_shift=shift, individual_shifts=cfg.cc_individual_shifts)


# ---------------------------------------------------------------------------
# Reading snippets (shared with report-cc and create-dataset)
# ---------------------------------------------------------------------------
def read_snippet(row, params):
    """Read one processed snippet and cut [P - cc_pre - max_shift, P + cc_post + max_shift].

    The snippets were demeaned, detrended, tapered (outside the window), bandpassed and
    resampled by fetch-wf-events, so nothing else is done here. Returns None if unusable.
    """
    try:
        st = read(row["file"])
    except Exception as exc:
        log.warning("%s: unreadable (%s); skipped", row["file"], exc)
        return None
    sr = params["sr"]
    if any(abs(tr.stats.sampling_rate - sr) > 1e-6 for tr in st):
        log.warning("%s: not sampled at %g Hz; skipped", row["file"], sr)
        return None
    p = UTCDateTime(row["p_time"])
    t0 = p - params["cc_pre"] - params["max_shift"]
    npts = int(round((params["cc_pre"] + params["cc_post"] + 2 * params["max_shift"]) * sr)) + 1
    for tr in st:
        i0 = int(round((t0 - tr.stats.starttime) * sr))
        if i0 < 0 or i0 + npts > tr.stats.npts:
            log.debug("%s: %s does not cover the correlation window; skipped", row["file"], tr.id)
            return None
        tr.stats.starttime += i0 / sr
        tr.data = np.ascontiguousarray(tr.data[i0:i0 + npts], dtype=np.float32)
    return st


def correlation_traces(st, params):
    """The template part of a prepared stream: the cc window without the shift margin."""
    m = int(round(params["max_shift"] * st[0].stats.sampling_rate))
    out = st.copy()
    if m:
        for tr in out:
            tr.data = tr.data[m:-m]
            tr.stats.starttime += m / tr.stats.sampling_rate
    return out


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------
def _station_pairs(streams, events, params, cores):
    """Yield (event_1, event_2, cc, shift, shifts) for every pair of prepared streams."""
    from eqcorrscan.utils.clustering import cross_chan_correlation

    shift_len = 2 * params["max_shift"]  # eqcorrscan trims shift_len/2 off each template end
    individual = params["individual_shifts"]
    for i in range(len(streams) - 1):
        others = streams[i + 1:]
        coh, pos = cross_chan_correlation(
            streams[i], others, shift_len=shift_len,
            allow_individual_trace_shifts=individual, xcorr_func="fftw",
            concurrency="concurrent", cores=cores)
        for j, (c, shifts) in enumerate(zip(coh, pos)):
            if not np.isfinite(c):
                continue
            shifts = np.atleast_1d(shifts)
            shifts = shifts[np.isfinite(shifts)]
            yield (events[i], events[i + 1 + j], float(c),
                   float(np.median(shifts)) if shifts.size else float("nan"),
                   ";".join(f"{s:.4f}" for s in shifts) if individual else "")


def calculate_cc(cfg) -> int:
    params = cc_params(cfg)
    rows = read_index(cfg)
    cores = cfg.jobs or min(4, os.cpu_count() or 1)

    by_station = {}
    for r in rows:
        by_station.setdefault(f"{r['network']}.{r['station']}", []).append(r)

    out = cc_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    values = out / "cc_values.csv"
    tmp = values.with_suffix(".csv.part")
    n_pairs = n_skipped = 0
    t_start = time.monotonic()
    with open(tmp, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CC_COLUMNS)
        for k, (code, srows) in enumerate(sorted(by_station.items()), 1):
            srows.sort(key=lambda r: r["origin_time"])
            streams, events = [], []
            for r in srows:
                st = read_snippet(r, params)
                if st is None:
                    n_skipped += 1
                    continue
                streams.append(st)
                events.append(r["event_id"])
            if len(streams) < 2:
                log.info("[%d/%d] %s: %d usable snippet(s); no pairs", k, len(by_station), code,
                         len(streams))
                continue
            n = 0
            for ev1, ev2, c, shift, shifts in _station_pairs(streams, events, params, cores):
                writer.writerow([code, ev1, ev2, f"{c:.5f}", f"{shift:.4f}", shifts])
                n += 1
            n_pairs += n
            log.info("[%d/%d] %s: %d snippets, %d pairs (%.0f s)", k, len(by_station), code,
                     len(streams), n, time.monotonic() - t_start)
    tmp.replace(values)

    meta = dict(params, index=str(index_path(cfg)),
                created=str(UTCDateTime()))
    (out / "cc_params.json").write_text(json.dumps(meta, indent=2))
    log.info("Wrote %s (%d pairs at %d stations; %d snippets unusable) and cc_params.json", values, n_pairs, len(by_station), n_skipped)
    return 0
