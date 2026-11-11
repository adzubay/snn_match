"""In-memory preprocessing of event snippets (used by fetch-wf-events) and its settings record."""

import json
import logging
from pathlib import Path

import numpy as np

from .config import ConfigError

log = logging.getLogger(__name__)

CORNERS = 4  # zero-phase Butterworth bandpass poles


def edge_pad(cfg) -> float:
    """Seconds requested beyond each end of the window: `edge_pad`, else 3/freqmin (>= 2 s)."""
    return cfg.edge_pad if cfg.edge_pad is not None else max(2.0, 3.0 / cfg.freqmin)


def settings(cfg) -> dict:
    """What defines a processed snippet; stored in <waveforms>/processing.json."""
    cfg.require("freqmin", "freqmax", "pre_pick", "post_pick")
    if cfg.freqmax >= cfg.sr / 2:
        raise ConfigError(f"freqmax ({cfg.freqmax:g} Hz) must be below the Nyquist frequency of "
                          f"sr ({cfg.sr / 2:g} Hz)")
    return dict(freqmin=cfg.freqmin, freqmax=cfg.freqmax, corners=CORNERS, zerophase=True,
                sr=cfg.sr, pre_pick=cfg.pre_pick, post_pick=cfg.post_pick,
                edge_pad=edge_pad(cfg), npts=n_samples(cfg.pre_pick, cfg.post_pick, cfg.sr),
                steps="demean, linear detrend, Hann taper over edge_pad, bandpass, resample "
                      "to sr if needed, cut to [P - pre_pick, P + post_pick]")


def n_samples(pre: float, post: float, sr: float) -> int:
    return int(round((pre + post) * sr)) + 1


def check_settings(wfdir: Path, current: dict) -> None:
    """Refuse to add snippets to a directory processed differently (or holding raw snippets)."""
    path = wfdir / "processing.json"
    if path.is_file():
        old = json.loads(path.read_text())
        diff = sorted(k for k in current if k != "steps" and old.get(k) != current[k])
        if diff:
            raise ConfigError(
                f"{wfdir} holds snippets processed with other settings ("
                + ", ".join(f"{k}: {old.get(k)} -> {current[k]}" for k in diff)
                + "); use another outdir or delete it")
    elif wfdir.is_dir() and any(wfdir.glob("*_*.*")):
        raise ConfigError(f"{wfdir} holds snippets without processing.json (raw, from an older "
                          f"version); use another outdir or delete them")


def write_settings(wfdir: Path, current: dict) -> None:
    wfdir.mkdir(parents=True, exist_ok=True)
    (wfdir / "processing.json").write_text(json.dumps(current, indent=2))


def read_settings(wfdir: Path) -> dict:
    path = wfdir / "processing.json"
    if not path.is_file():
        raise ConfigError(f"{path} not found; re-run fetch-wf-events to make processed snippets")
    return json.loads(path.read_text())


def process_snippet(st, p_time, chans, s: dict, expected_sr=None):
    """Process a padded 3-component stream in place; return (stream, None) or (None, reason).

    ``chans`` are the requested channel codes (Z, N/1, E/2). The stream must cover
    [P - pre_pick - edge_pad, P + post_pick + edge_pad] without gaps.
    """
    st.merge(method=1)
    if any(np.ma.is_masked(tr.data) for tr in st):
        return None, "gap"
    if sorted(tr.stats.channel for tr in st) != sorted(chans):
        return None, "missing component"
    rates = {tr.stats.sampling_rate for tr in st}
    if len(rates) != 1:
        return None, f"components have different sample rates {sorted(rates)}"
    native = rates.pop()
    if expected_sr and abs(native - expected_sr) > 1e-3:
        log.warning("%s: data sampled at %g Hz but the StationXML says %g Hz; using the data's "
                    "rate", st[0].id, native, expected_sr)
    if s["freqmax"] >= native / 2:
        return None, f"native Nyquist ({native / 2:g} Hz) not above freqmax"

    t0 = p_time - s["pre_pick"]
    t1 = p_time + s["post_pick"]
    for tr in st:
        if tr.stats.starttime > t0 - s["edge_pad"] / 2 or tr.stats.endtime < t1 + s["edge_pad"] / 2:
            return None, "data do not cover the window plus padding"
        tr.data = tr.data.astype(np.float64)
    st.detrend("demean")
    st.detrend("linear")
    # The taper lies inside the padding only, so it never reaches the window itself.
    for tr in st:
        pad = min(t0 - tr.stats.starttime, tr.stats.endtime - t1)
        tr.taper(max_percentage=None, max_length=pad, type="hann")
    st.filter("bandpass", freqmin=s["freqmin"], freqmax=s["freqmax"], corners=s["corners"],
              zerophase=s["zerophase"])
    if abs(native - s["sr"]) > 1e-6:
        st.resample(s["sr"])  # the bandpass (freqmax < sr/2) already removed aliasing energy

    npts = s["npts"]
    for tr in st:
        i0 = int(round((t0 - tr.stats.starttime) * s["sr"]))
        if i0 < 0 or i0 + npts > tr.stats.npts:
            return None, "data do not cover the window"
        tr.stats.starttime += i0 / s["sr"]
        tr.data = np.ascontiguousarray(tr.data[i0:i0 + npts], dtype=np.float32)
    return st, None
