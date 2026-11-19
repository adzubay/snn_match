"""calculate-cc: cross-correlation of the fetch-wf-events snippets between events at each station."""

import csv
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from obspy import UTCDateTime, read

from .config import ConfigError
from .preprocess import read_settings

log = logging.getLogger(__name__)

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
# Output file and loading (shared with report-cc, create-dataset and training)
# ---------------------------------------------------------------------------
CC_FILE = "cc_matrix.h5"
CC_LAYOUT = (
    "One group per station (NET.STA); pairs are only ever formed within a station. "
    "event_id[N]: the station's usable snippets in origin-time order. cc[N, N] float16: "
    "cc[i, j] for i < j (upper triangle) is the correlation of events i and j, NaN if they "
    "share no channel; the diagonal and lower triangle are 0 (the matrix is symmetric, "
    "use load_cc / iter_cc to get it filled in). shift[N, N] (one lag for all channels) or "
    "shifts[N, N, C] (cc_individual_shifts; attrs channels give the order): lag in samples "
    "for i < j, the integer type's minimum where undefined. Moving event j's trace by "
    "shift / sr seconds lines it up with event i's.")


def cc_path(cfg) -> Path:
    return cc_dir(cfg) / CC_FILE


@dataclass
class StationCC:
    """The correlations of one station, as returned by ``iter_cc`` / ``load_cc``."""
    station: str
    events: list               # event ids, origin-time order; row/column order of ``cc``
    cc: np.ndarray             # [N, N] symmetric, 1 on the diagonal, NaN = no shared channel
    sr: float
    channels: list
    shift: Optional[np.ndarray] = None    # [N, N] lag (samples), stored triangle i < j
    shifts: Optional[np.ndarray] = None   # [N, N, C] per-channel lags, triangle i < j

    def pair_shift(self, i: int, j: int):
        """(shift_s, per-channel shifts in s or None) that move event j onto event i."""
        sign, (a, b) = (1, (i, j)) if i < j else (-1, (j, i))
        if self.shifts is not None:
            raw = self.shifts[a, b].astype(float)
            raw[self.shifts[a, b] == np.iinfo(self.shifts.dtype).min] = np.nan
            per = sign * raw / self.sr
            ok = per[np.isfinite(per)]
            return (float(np.median(ok)) if ok.size else float("nan")), list(per)
        if self.shift is None:
            raise ValueError("loaded without shifts (pass shifts=True)")
        s = self.shift[a, b]
        if s == np.iinfo(self.shift.dtype).min:
            return float("nan"), None
        return sign * float(s) / self.sr, None


def upper_values(C: np.ndarray) -> np.ndarray:
    """The upper-triangle values C[i, j], i < j, as a flat array (without index arrays)."""
    n = len(C)
    if n < 2:
        return np.empty(0, C.dtype)
    return np.concatenate([C[i, i + 1:] for i in range(n - 1)])


def iter_cc(path, stations=None, shifts: bool = False, dtype=np.float32):
    """Yield StationCC for each station in a calculate-cc file (one station in memory at a time).

    ``stations`` limits the stations read; ``shifts`` also loads the lag matrices.
    """
    import h5py

    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path} not found (run calculate-cc first)")
    with h5py.File(path, "r") as f:
        sr = float(json.loads(f.attrs["params"])["sr"])
        for sta in sorted(f):
            if stations is not None and sta not in stations:
                continue
            g = f[sta]
            C = g["cc"][()].astype(dtype)
            C = C + C.T  # lower triangle and diagonal are stored as 0
            np.fill_diagonal(C, 1.0)
            out = StationCC(sta, [e.decode() if isinstance(e, bytes) else str(e)
                                  for e in g["event_id"][()]], C, sr,
                            json.loads(g.attrs["channels"]))
            if shifts:
                if "shifts" in g:
                    out.shifts = g["shifts"][()]
                else:
                    out.shift = g["shift"][()]
            yield out


def load_cc(path, stations=None, shifts: bool = False, dtype=np.float32) -> dict:
    """{station: StationCC} for every (or the given) station of a calculate-cc file."""
    return {s.station: s for s in iter_cc(path, stations, shifts, dtype)}


def read_cc_params(path) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        return json.loads(f.attrs["params"])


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


def _stack(streams):
    """(data [N, C, npts] float32, present [N, C] bool, channel names) for one station.

    Channels are matched by location + channel code, as eqcorrscan matches them; a pair
    that shares no channel gets NaN.
    """
    ids = sorted({(tr.stats.location, tr.stats.channel) for st in streams for tr in st})
    col = {c: k for k, c in enumerate(ids)}
    data = np.zeros((len(streams), len(ids), streams[0][0].stats.npts), np.float32)
    present = np.zeros((len(streams), len(ids)), bool)
    for n, st in enumerate(streams):
        for tr in st:
            k = col[(tr.stats.location, tr.stats.channel)]
            if not present[n, k]:  # a repeated channel: the first trace is used
                data[n, k] = tr.data
                present[n, k] = True
    return data, present, [f"{loc}.{cha}" if loc else cha for loc, cha in ids]


def _inv_norms(x, L, present):
    """1 / ||w - mean(w)|| for every length-L window w of x [N, C, npts] -> [N, C, npts-L+1].

    0 for flat windows (zero variance relative to the trace) and absent channels, so that
    they contribute a correlation of 0, as in eqcorrscan's normxcorr.
    """
    x = x.astype(np.float64)
    x -= x.mean(axis=-1, keepdims=True)
    zero = np.zeros(x.shape[:-1] + (1,))
    s1 = np.concatenate([zero, np.cumsum(x, axis=-1)], axis=-1)
    s2 = np.concatenate([zero, np.cumsum(x * x, axis=-1)], axis=-1)
    w1 = s1[..., L:] - s1[..., :-L]
    var = s2[..., L:] - s2[..., :-L] - w1 * w1 / L
    floor = 1e-10 * s2[..., -1:] * L / x.shape[-1]  # relative to the trace's mean power
    ok = (var > floor) & present[..., None]
    out = np.zeros(var.shape, np.float32)
    out[ok] = 1.0 / np.sqrt(var[ok])
    return out


def correlate_station(data, present, max_lag, individual=False, block=1024, progress=None,
                      station=""):
    """Normalised cross-correlation of every pair of events at one station.

    ``data`` [N, C, L + 2*max_lag]: each event's channels, cut to the correlation window plus
    ``max_lag`` samples either side. For i < j, event j's window (the middle L samples) is
    slid across event i's +-max_lag samples; at each lag the per-channel normalised
    correlations are summed over the shared channels, and the best lag's sum divided by the
    number of shared channels (``individual``: each channel takes its own best lag before
    summing). This is eqcorrscan's cross_chan_correlation (event i as the stream, event j as
    the template), computed as one matrix product per lag and block of events.

    Returns (cc [N, N] float16, upper triangle i < j, NaN where no channel is shared; lag:
    [N, N] or, with ``individual``, [N, N, C] integer samples, the type's minimum where
    undefined). The diagonal and lower triangle are 0.
    """
    N, C, npts = data.shape
    m = max_lag
    L = npts - 2 * m
    n_lag = 2 * m + 1
    lag_t = np.int8 if m <= 127 else np.int16
    bad = np.iinfo(lag_t).min

    tmpl = data[:, :, m:m + L].astype(np.float64)
    tmpl -= tmpl.mean(axis=-1, keepdims=True)
    nrm = np.sqrt((tmpl * tmpl).sum(axis=-1, keepdims=True))
    power = (data.astype(np.float64) ** 2).mean(axis=-1, keepdims=True) * L
    ok = (nrm ** 2 > 1e-10 * power) & present[..., None]
    tmpl = np.where(ok, tmpl / np.where(ok, nrm, 1.0), 0.0).astype(np.float32)
    inv = _inv_norms(data, L, present)
    pres = present.astype(np.float32)

    cc = np.zeros((N, N), np.float16)
    lag = np.zeros((N, N, C) if individual else (N, N), lag_t)
    if individual:
        tmpl_c = [np.ascontiguousarray(tmpl[:, c, :]) for c in range(C)]
    else:
        tmpl_all = tmpl.reshape(N, C * L)

    for b0 in range(0, N - 1, block):
        b1 = min(b0 + block, N)
        B, J = b1 - b0, N - b0          # images i in [b0, b1), templates j in [b0, N)
        n_ch = pres[b0:] @ pres[b0:b1].T             # [J, B] shared channels
        shape = (C, J, B) if individual else (J, B)
        best = np.full(shape, -np.inf, np.float32)
        arg = np.zeros(shape, lag_t)
        mask = np.empty(shape, bool)
        for k in range(n_lag):
            win = data[b0:b1, :, k:k + L] * inv[b0:b1, :, k, None]   # [B, C, L]
            if individual:
                for c in range(C):
                    G = tmpl_c[c][b0:] @ win[:, c, :].T
                    np.greater(G, best[c], out=mask[c])
                    np.copyto(best[c], G, where=mask[c])
                    np.copyto(arg[c], lag_t(k), where=mask[c])
            else:
                G = tmpl_all[b0:] @ win.reshape(B, C * L).T
                np.greater(G, best, out=mask)
                np.copyto(best, G, where=mask)
                np.copyto(arg, lag_t(k), where=mask)
        none = n_ch == 0
        with np.errstate(invalid="ignore", divide="ignore"):
            val = (best.sum(axis=0) if individual else best) / n_ch
        val[none] = np.nan
        arg -= lag_t(m)
        if individual:
            shared = pres[b0:, :].T[:, :, None] * pres[b0:b1, :].T[:, None, :]  # [C, J, B]
            arg[shared == 0] = bad
            arg = np.moveaxis(arg, 0, -1)                                 # [J, B, C]
        else:
            arg[none] = bad
        # keep j > i only: in (i, j) layout that is the strict upper triangle of the block
        keep = np.triu(np.ones((B, J), bool), k=1)
        cc[b0:b1, b0:] = np.where(keep, val.T, 0).astype(np.float16)
        if individual:
            lag[b0:b1, b0:] = np.where(keep[..., None], arg.transpose(1, 0, 2), 0)
        else:
            lag[b0:b1, b0:] = np.where(keep, arg.T, 0)
        if progress is not None:
            progress.add(int(keep.sum()), station)
    return cc, lag


def calculate_cc(cfg) -> int:
    import h5py

    params = cc_params(cfg)
    rows = read_index(cfg)

    by_station = {}
    for r in rows:
        by_station.setdefault(f"{r['network']}.{r['station']}", []).append(r)

    out = cc_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    path = cc_path(cfg)
    tmp = path.with_suffix(".h5.part")
    max_lag = int(2 * params["max_shift"] * params["sr"] / 2)  # as eqcorrscan's end_trim
    n_pairs = n_skipped = n_nan = 0
    t_start = time.monotonic()
    total = sum(len(r) * (len(r) - 1) // 2 for r in by_station.values())
    progress = _Progress(total)
    log.info("%d snippets at %d stations: %d event pairs to correlate (window P-%g s to P+%g s, "
             "lag +-%g s); progress every 30 s", len(rows), len(by_station), total,
             params["cc_pre"], params["cc_post"], params["max_shift"])
    meta = dict(params, index=str(index_path(cfg)), created=str(UTCDateTime()))
    with h5py.File(tmp, "w") as f:
        f.attrs["params"] = json.dumps(meta)
        f.attrs["layout"] = CC_LAYOUT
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
            if n_ok < 2:
                log.info("[%d/%d] %s: %d usable snippet(s); no pairs", k, len(by_station), code,
                         n_ok)
                continue
            codes = {f"{tr.stats.network}.{tr.stats.station}" for st in streams for tr in st}
            if codes != {code}:
                raise RuntimeError(f"streams for {code} include other stations: {sorted(codes)}")
            data, present, channels = _stack(streams)
            del streams
            log.info("[%d/%d] %s: read %d snippets (%.0f s, channels %s); correlating %d pairs",
                     k, len(by_station), code, n_ok, time.monotonic() - t_read,
                     ",".join(channels), n_ok * (n_ok - 1) // 2)
            cc, lag = correlate_station(data, present, max_lag, params["individual_shifts"],
                                        progress=progress, station=code)
            del data
            nan = int(np.isnan(cc).sum())
            n = n_ok * (n_ok - 1) // 2 - nan
            g = f.create_group(code)
            g["event_id"] = np.array(events, dtype=object).astype(h5py.string_dtype())
            chunk = (min(n_ok, 512), min(n_ok, 512))
            g.create_dataset("cc", data=cc, chunks=chunk, compression="lzf")
            g.create_dataset("shifts" if lag.ndim == 3 else "shift", data=lag,
                             chunks=chunk + lag.shape[2:], compression="lzf")
            g.attrs["channels"] = json.dumps(channels)
            g.attrs["pairs"] = n
            g.attrs["no_shared_channel"] = nan
            n_pairs += n
            n_nan += nan
            log.info("[%d/%d] %s: done, %d pairs (%s since start)", k, len(by_station), code,
                     n, _fmt_time(time.monotonic() - t_start))
            progress.log()
    tmp.replace(path)

    (out / "cc_params.json").write_text(json.dumps(meta, indent=2))
    log.info("Wrote %s (%.2f GB; %d pairs at %d stations, each pair within one station; %d "
             "snippets unusable) and cc_params.json", path, path.stat().st_size / 1e9, n_pairs,
             len(by_station), n_skipped)
    if n_nan:
        log.warning("%d pairs share no channel code (location code or band changed at the "
                    "station); their cc is NaN", n_nan)
    return 0
