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
    want = (row["network"], row["station"])
    other = sorted({f"{tr.stats.network}.{tr.stats.station}" for tr in st
                    if (tr.stats.network, tr.stats.station) != want})
    if other:
        # Pairs are only ever formed within one station; a file holding another station's
        # traces would silently correlate two stations, so it is refused.
        log.warning("%s: listed as %s.%s but holds traces of %s; skipped", row["file"], *want,
                    ", ".join(other))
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
def _fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


class _Progress:
    """Logs pairs done / total, rate and estimated time left, at most every ``every`` s.

    The total is the number of event pairs implied by the snippet index; it is lowered as
    unusable snippets are found, so the estimate tightens as the run goes on.
    """

    def __init__(self, total: int, every: float = 30.0):
        self.total = total
        self.done = 0
        self.every = every
        self.t0 = self.t_last = time.monotonic()

    def reduce_total(self, n: int) -> None:
        self.total = max(self.done, self.total - n)

    def add(self, n: int, station: str = "") -> None:
        self.done += n
        now = time.monotonic()
        if now - self.t_last >= self.every:
            self.log(station)
            self.t_last = now

    def log(self, station: str = "") -> None:
        elapsed = time.monotonic() - self.t0
        rate = self.done / elapsed if elapsed > 0 else 0.0
        left = (self.total - self.done) / rate if rate > 0 else float("nan")
        pct = 100.0 * self.done / self.total if self.total else 100.0
        log.info("%s%d/%d pairs (%.1f%%), %.0f pairs/s, elapsed %s, about %s left",
                 f"{station}: " if station else "", self.done, self.total, pct, rate,
                 _fmt_time(elapsed), _fmt_time(left) if left == left else "?")


def _station_pairs(streams, events, params, cores, progress=None, station="", n_nan=None):
    """Yield (event_1, event_2, cc, shift, shifts) for every pair of prepared streams.

    All streams must come from one station (``station``, NET.STA): correlations are never
    computed between stations. ``n_nan`` (a one-element list) counts pairs eqcorrscan could
    not correlate because no channel codes match (e.g. the location code or band changed).
    """
    from eqcorrscan.utils.clustering import cross_chan_correlation

    codes = {f"{tr.stats.network}.{tr.stats.station}" for st in streams for tr in st}
    if station and codes != {station}:
        raise RuntimeError(f"streams for {station} include other stations: {sorted(codes)}")
    shift_len = 2 * params["max_shift"]  # eqcorrscan trims shift_len/2 off each template end
    individual = params["individual_shifts"]
    for i in range(len(streams) - 1):
        others = streams[i + 1:]
        coh, pos = cross_chan_correlation(
            streams[i], others, shift_len=shift_len,
            allow_individual_trace_shifts=individual, xcorr_func="fftw",
            concurrency="concurrent", cores=cores)
        if progress is not None:
            progress.add(len(others), station)
        for j, (c, shifts) in enumerate(zip(coh, pos)):
            if not np.isfinite(c):
                if n_nan is not None:
                    n_nan[0] += 1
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
    n_nan = [0]
    t_start = time.monotonic()
    total = sum(len(r) * (len(r) - 1) // 2 for r in by_station.values())
    progress = _Progress(total)
    log.info("%d snippets at %d stations: %d event pairs to correlate (window P-%g s to P+%g s, "
             "lag +-%g s, %d threads); progress every 30 s", len(rows), len(by_station), total,
             params["cc_pre"], params["cc_post"], params["max_shift"], cores)
    with open(tmp, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CC_COLUMNS)
        for k, (code, srows) in enumerate(sorted(by_station.items()), 1):
            srows.sort(key=lambda r: r["origin_time"])
            t_read = time.monotonic()
            streams, events = [], []
            for r in srows:
                st = read_snippet(r, params)
                if st is None:
                    n_skipped += 1
                    continue
                streams.append(st)
                events.append(r["event_id"])
            n_all, n_ok = len(srows), len(streams)
            progress.reduce_total(n_all * (n_all - 1) // 2 - n_ok * (n_ok - 1) // 2)
            if len(streams) < 2:
                log.info("[%d/%d] %s: %d usable snippet(s); no pairs", k, len(by_station), code,
                         len(streams))
                continue
            log.info("[%d/%d] %s: read %d snippets (%.0f s); correlating %d pairs", k,
                     len(by_station), code, n_ok, time.monotonic() - t_read,
                     n_ok * (n_ok - 1) // 2)
            n = 0
            for ev1, ev2, c, shift, shifts in _station_pairs(streams, events, params, cores,
                                                             progress, code, n_nan):
                writer.writerow([code, ev1, ev2, f"{c:.5f}", f"{shift:.4f}", shifts])
                n += 1
            n_pairs += n
            log.info("[%d/%d] %s: done, %d pairs (%s since start)", k, len(by_station), code,
                     n, _fmt_time(time.monotonic() - t_start))
            progress.log()
    tmp.replace(values)

    meta = dict(params, index=str(index_path(cfg)),
                created=str(UTCDateTime()))
    (out / "cc_params.json").write_text(json.dumps(meta, indent=2))
    log.info("Wrote %s (%d pairs at %d stations, each pair within one station; %d snippets "
             "unusable) and cc_params.json", values, n_pairs, len(by_station), n_skipped)
    if n_nan[0]:
        log.warning("%d pairs had no matching channel codes (location code or band changed at "
                    "the station) and were left out", n_nan[0])
    return 0
