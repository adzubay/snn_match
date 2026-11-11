"""report-cc: distribution of the calculate-cc correlations and example waveform pairs.

All outputs go to ``<outdir>/reports/``.
"""

import csv
import json
import logging
import math
import sys
from pathlib import Path

import matplotlib

# The commands only write files; inside Jupyter keep the notebook's backend.
if "IPython" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .cc import cc_dir, correlation_traces, read_index, read_snippet  # noqa: E402
from .config import ConfigError  # noqa: E402

log = logging.getLogger(__name__)

N_EXAMPLES = 4  # pairs shown per example figure


def _reports_dir(cfg) -> Path:
    path = Path(cfg.outdir) / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_cc(cfg):
    d = cc_dir(cfg)
    values, params = d / "cc_values.csv", d / "cc_params.json"
    if not values.is_file() or not params.is_file():
        raise ConfigError(f"no correlations in {d} (run calculate-cc first)")
    with open(values, newline="") as fh:
        pairs = list(csv.DictReader(fh))
    if not pairs:
        raise ConfigError(f"{values} has no pairs")
    for p in pairs:
        p["cc"] = float(p["cc"])
        p["shift_s"] = float(p["shift_s"])
    return pairs, json.loads(params.read_text())


def _separation_km(a, b) -> float:
    """Straight-line distance between two hypocentres (km)."""
    from obspy.geodetics import gps2dist_azimuth

    horiz = gps2dist_azimuth(float(a["ev_latitude"]), float(a["ev_longitude"]),
                             float(b["ev_latitude"]), float(b["ev_longitude"]))[0] / 1000.0
    return math.hypot(horiz, float(a["ev_depth_km"]) - float(b["ev_depth_km"]))


def _plot_distribution(pairs, events, png):
    cc = np.array([p["cc"] for p in pairs])
    by_sta = {}
    for p in pairs:
        by_sta.setdefault(p["station"], []).append(p["cc"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    ax.hist(cc, bins=np.linspace(min(0.0, cc.min()), 1, 51), color="#3b6ea8")
    for q, ls in ((50, "-"), (90, "--"), (99, ":")):
        v = np.percentile(cc, q)
        ax.axvline(v, color="k", ls=ls, lw=1, label=f"{q}th pct: {v:.2f}")
    ax.set(xlabel="cross-correlation", ylabel="event pairs",
           title=f"All stations ({len(cc)} pairs)")
    ax.legend(fontsize=8)

    ax = axes[1]
    stations = sorted(by_sta, key=lambda s: np.median(by_sta[s]))
    ax.boxplot([by_sta[s] for s in stations], vert=False, showfliers=False)
    ax.set_yticks(range(1, len(stations) + 1),
                  [f"{s} ({len(by_sta[s])})" for s in stations], fontsize=7)
    ax.set(xlabel="cross-correlation", title="Per station (pairs)")

    ax = axes[2]
    sep = [_separation_km(events[p["event_1"]], events[p["event_2"]]) for p in pairs]
    ax.scatter(sep, cc, s=4, alpha=0.4, color="#3b6ea8", edgecolors="none")
    ax.set(xlabel="inter-event distance (km)", ylabel="cross-correlation",
           title="Correlation vs. hypocentre separation")
    ax.set_xscale("symlog", linthresh=1)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def _plot_examples(chosen, rows, events, params, title, png):
    """One column per pair, one row per component; event 2 shifted onto event 1."""
    ncol = len(chosen)
    fig, axes = plt.subplots(3, ncol, figsize=(4.2 * ncol, 6.5), squeeze=False, sharex=True)
    for col, p in enumerate(chosen):
        r1 = rows[(p["station"], p["event_1"])]
        r2 = rows[(p["station"], p["event_2"])]
        sr = params["sr"]
        st1, st2 = read_snippet(r1, params), read_snippet(r2, params)
        if st1 is None or st2 is None:
            continue
        st1, st2 = correlation_traces(st1, params), correlation_traces(st2, params)
        shifts = [float(s) for s in p["shifts_s"].split(";")] if p["shifts_s"] else None
        st1.sort(keys=["channel"])  # E/N/Z or 1/2/Z -> show Z first
        rank = {"Z": 0, "N": 1, "1": 1, "E": 2, "2": 2}
        order = sorted(range(len(st1)), key=lambda i: rank.get(st1[i].stats.channel[-1], 3))
        for row_i, i in enumerate(order[:3]):
            ax = axes[row_i, col]
            tr1 = st1[i]
            tr2 = st2.select(channel=tr1.stats.channel)
            t = np.arange(tr1.stats.npts) / sr - params["cc_pre"]
            ax.plot(t, tr1.data / (np.abs(tr1.data).max() or 1), color="k", lw=0.7,
                    label=p["event_1"])
            if tr2:
                if shifts and i < len(shifts):
                    shift = shifts[i]
                else:
                    shift = p["shift_s"]
                # cross_chan_correlation: event 2's window matches event 1 `shift` s later.
                ax.plot(t + shift, tr2[0].data / (np.abs(tr2[0].data).max() or 1),
                        color="#d1495b", lw=0.7, alpha=0.85, label=p["event_2"])
            ax.axvline(0, color="0.6", lw=0.6, ls="--")
            ax.set_yticks([])
            ax.text(0.01, 0.95, tr1.stats.channel, transform=ax.transAxes, va="top", fontsize=8)
            if row_i == 0:
                e1, e2 = events[p["event_1"]], events[p["event_2"]]
                ax.set_title(f"{p['station']}  cc = {p['cc']:.3f}  shift {p['shift_s']:+.2f} s\n"
                             f"M{e1['magnitude']} vs M{e2['magnitude']}, "
                             f"{_separation_km(e1, e2):.1f} km apart", fontsize=8)
                ax.legend(fontsize=7, loc="lower right")
        axes[-1, col].set_xlabel("time from P pick (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def _distinct(ranked, n):
    """The first ``n`` pairs with an event pair not already chosen (at another station)."""
    out, seen = [], set()
    for p in ranked:
        key = (p["event_1"], p["event_2"])
        if key not in seen:
            seen.add(key)
            out.append(p)
        if len(out) == n:
            break
    return out


def report_cc(cfg) -> int:
    pairs, params = _load_cc(cfg)
    index = read_index(cfg)
    rows = {(f"{r['network']}.{r['station']}", r["event_id"]): r for r in index}
    events = {r["event_id"]: r for r in index}
    missing = [p for p in pairs if (p["station"], p["event_1"]) not in rows
               or (p["station"], p["event_2"]) not in rows]
    if missing:
        log.warning("%d pairs refer to snippets no longer in the index; they are left out",
                    len(missing))
        pairs = [p for p in pairs if p not in missing]

    out = _reports_dir(cfg)
    png = out / "cc_distribution.png"
    _plot_distribution(pairs, events, png)
    log.info("Wrote %s", png)

    ranked = sorted(pairs, key=lambda p: p["cc"])
    n = min(N_EXAMPLES, len(ranked) // 2 or 1)
    window = (f"{params['freqmin']:g}-{params['freqmax']:g} Hz, window P-{params['cc_pre']:g} s "
              f"to P+{params['cc_post']:g} s, shift up to ±{params['max_shift']:g} s")
    for name, chosen, label in (("high", _distinct(ranked[::-1], n), "Highest"),
                                ("low", _distinct(ranked, n), "Lowest")):
        png = out / f"cc_examples_{name}.png"
        _plot_examples(chosen, rows, events, params, f"{label} cross-correlation ({window})", png)
        log.info("Wrote %s", png)

    cc = np.array([p["cc"] for p in pairs])
    log.info("cc over %d pairs: median %.3f, 90th pct %.3f, max %.3f; %d pairs >= 0.8, "
             "%d >= 0.9", len(cc), np.median(cc), np.percentile(cc, 90), cc.max(),
             int((cc >= 0.8).sum()), int((cc >= 0.9).sum()))
    return 0
