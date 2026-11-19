"""report-sta, report-cat and report-cc. All outputs go to ``<outdir>/reports/``."""

import csv
import json
import logging
import math
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
from obspy import read_events, read_inventory

from . import plotting
from .catalog import _read_catalog_csv, catalog_path, catalog_rows
from .cc import cc_dir, correlation_traces, read_index, read_snippet
from .config import ConfigError
from .plotting import plt
from .stations import channel_codes, station_positions, staxml_path

log = logging.getLogger(__name__)

def _format_dates(ax) -> None:
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


# ---------------------------------------------------------------------------
# report-sta
# ---------------------------------------------------------------------------
def report_stations(cfg) -> int:
    path = staxml_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"StationXML not found: {path} (run fetch-sta first)")
    inv = read_inventory(str(path))
    stations = station_positions(inv)
    if not stations:
        raise ValueError(f"no stations in {path} (was it downloaded with level: network?)")

    out = _reports_dir(cfg)
    codes = channel_codes(inv)
    codes_path = out / "station_codes.txt"
    codes_path.write_text("\n".join(codes) + "\n")

    lats = [lat for lat, _ in stations.values()]
    lons = [lon for _, lon in stations.values()]
    fig, ax = plt.subplots(figsize=(9, 8))
    plotting.style_map_axes(ax, plotting.compute_extent(cfg, lons, lats, use_cfg=False))
    plotting.plot_stations(ax, stations, labels=True, by_network=True)
    ax.set_title(f"{len(stations)} stations, {len(codes)} codes ({path.name})")

    png = out / "stations_map.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s and %s (%d codes)", png, codes_path, len(codes))
    return 0


# ---------------------------------------------------------------------------
# report-cat
# ---------------------------------------------------------------------------
def _arr(rows, key):
    return np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)


def _num(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _report_rows(path: Path):
    """(catalog_rows()-style dicts, Catalog or None) from a QuakeML file or a catalog CSV."""
    if path.suffix.lower() != ".csv":
        cat = read_events(str(path))
        return catalog_rows(cat), cat
    parsed = _read_catalog_csv(path)
    if parsed is None:
        raise ValueError(f"{path} is not a catalog CSV (needs time, latitude, longitude, "
                         "magnitude columns)")
    return [{
        "event_id": r.get("event_id", ""),
        "time": r["_t"],
        "latitude": _num(r.get("latitude")),
        "longitude": _num(r.get("longitude")),
        "depth_km": _num(r.get("depth_km")),
        "magnitude": _num(r.get("magnitude")),
    } for r in parsed[0]], None


# ---------------------------------------------------------------------------
# report-cat: S-P times
# ---------------------------------------------------------------------------
P_HINTS = {"P", "PG", "PN", "PB"}
S_HINTS = {"S", "SG", "SN", "SB"}
VP, VS = 6.0, 6.0 / 1.73  # km/s, for the reference line: d = (S-P) * VP * VS / (VP - VS)
MAX_SP_STATIONS = 80      # stations shown in the per-station panel (most pairs first)


def sp_times(cat, stations: dict) -> tuple:
    """([row per event-station with both a P and an S pick], n non-positive).

    Uses the earliest P (P, Pg, Pn, Pb) and earliest S (S, Sg, Sn, Sb) pick of each event at
    each NET.STA. Hypocentral distance is added where the station is in ``stations``.
    """
    from obspy.geodetics import gps2dist_azimuth

    from .events import _event_ids

    out, bad = [], 0
    for evid, ev in zip(_event_ids(cat), cat):
        first = {}
        for pk in ev.picks:
            hint = (pk.phase_hint or "").upper()
            phase = "P" if hint in P_HINTS else "S" if hint in S_HINTS else None
            wid = pk.waveform_id
            if phase is None or wid is None or not wid.station_code or pk.time is None:
                continue
            key = (wid.network_code, wid.station_code, phase)
            if key not in first or pk.time < first[key]:
                first[key] = pk.time
        org = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        for (net, sta, phase), tp in first.items():
            if phase != "P" or (net, sta, "S") not in first:
                continue
            sp = first[(net, sta, "S")] - tp
            if sp <= 0:
                bad += 1
                continue
            dist = np.nan
            if org is not None and org.latitude is not None and (net, sta) in stations:
                lat, lon = stations[(net, sta)]
                horiz = gps2dist_azimuth(org.latitude, org.longitude, lat, lon)[0] / 1000.0
                dist = float(np.hypot(horiz, (org.depth or 0.0) / 1000.0))
            out.append(dict(event_id=evid, station=f"{net}.{sta}", p_time=str(tp),
                            s_time=str(first[(net, sta, "S")]), sp_s=round(float(sp), 3),
                            hypo_dist_km=round(dist, 3) if np.isfinite(dist) else ""))
    return out, bad


def _plot_sp(sp_rows, png) -> None:
    by_sta = {}
    for r in sp_rows:
        by_sta.setdefault(r["station"], []).append(r["sp_s"])
    stations = sorted(by_sta, key=lambda s: len(by_sta[s]), reverse=True)[:MAX_SP_STATIONS]
    stations.sort(key=lambda s: np.median(by_sta[s]))
    have_dist = any(r["hypo_dist_km"] != "" for r in sp_rows)

    height = max(4.5, 0.22 * len(stations) + 1.5)
    fig, axes = plt.subplots(1, 2 if have_dist else 1, figsize=(15 if have_dist else 8, height),
                             squeeze=False)
    ax = axes[0, 0]
    data = [by_sta[s] for s in stations]
    ax.boxplot(data, vert=False, showfliers=False, widths=0.6, zorder=1)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data, 1):
        ax.scatter(vals, i + rng.uniform(-0.2, 0.2, len(vals)), s=5, alpha=0.5,
                   color="#3b6ea8", edgecolors="none", zorder=2)
    ax.set_yticks(range(1, len(stations) + 1),
                  [f"{s} ({len(by_sta[s])})" for s in stations], fontsize=7)
    ax.set_xlabel("S - P time (s)")
    shown = "" if len(stations) == len(by_sta) else f", {len(stations)} of {len(by_sta)} shown"
    ax.set_title(f"S-P per station (event pairs{shown})")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.5)

    if have_dist:
        ax = axes[0, 1]
        d = np.array([r["hypo_dist_km"] for r in sp_rows if r["hypo_dist_km"] != ""], float)
        t = np.array([r["sp_s"] for r in sp_rows if r["hypo_dist_km"] != ""], float)
        ax.scatter(d, t, s=5, alpha=0.4, color="#3b6ea8", edgecolors="none")
        k = VP * VS / (VP - VS)
        xs = np.array([0, d.max() * 1.05])
        ax.plot(xs, xs / k, color="#d1495b", lw=1,
                label=f"reference: Vp {VP:g} km/s, Vp/Vs 1.73 ({k:.1f} km per s of S-P)")
        if t.size >= 3:
            # Least-squares fit d = k_fit * (S-P) through the origin: the data's own scale.
            k_fit = float(np.sum(d * t) / np.sum(t * t))
            ax.plot(xs, xs / k_fit, color="k", lw=1, ls="--",
                    label=f"fit through origin: {k_fit:.1f} km per s of S-P")
        ax.set(xlabel="hypocentral distance (km)", ylabel="S - P time (s)",
               title=f"S-P vs. distance ({len(d)} event-station pairs)")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, linestyle=":", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def _report_sp(cfg, cat, stations) -> None:
    out = _reports_dir(cfg)
    if cat is None:
        log.info("S-P plot skipped: needs a QuakeML catalog with picks (catalog is a CSV)")
        return
    rows, bad = sp_times(cat, stations)
    if bad:
        log.warning("%d event-station pairs with S picked at or before P left out", bad)
    if not rows:
        log.info("S-P plot skipped: no event has both a P and an S pick at a station")
        return
    path = out / "sp_times.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    png = out / "sp_times.png"
    _plot_sp(rows, png)
    log.info("Wrote %s and %s (%d event-station S-P times at %d stations)", png, path,
             len(rows), len({r["station"] for r in rows}))


# Above this many events report-cat switches to small markers on the map and a
# density plot for magnitude vs. time.
DENSE_EVENTS = 2000
# Up to this many events, magnitude vs. time also gets stem lines.
STEM_EVENTS = 200
N_LARGEST = 10


def _mag_time_density(fig, ax, tnum, tmag) -> None:
    """2-D histogram of events per (time, 0.1-magnitude) bin, largest events marked."""
    from matplotlib.colors import LogNorm

    lo, hi = np.floor(tmag.min() * 10) / 10, np.ceil(tmag.max() * 10) / 10
    # Bins centred on x.x0, so magnitudes rounded to 0.1 don't alias between bins.
    mag_edges = np.arange(lo - 0.05, hi + 0.1, 0.1)
    t_edges = np.linspace(tnum.min(), max(tnum.max(), tnum.min() + 1), 301)
    counts, _, _, im = ax.hist2d(tnum, tmag, bins=[t_edges, mag_edges], norm=LogNorm(),
                                 cmap="magma_r", rasterized=True)
    fig.colorbar(im, ax=ax, label="Events per bin", pad=0.12, shrink=0.8)
    top = np.argsort(tmag)[-N_LARGEST:]
    ax.scatter(tnum[top], tmag[top], marker="*", s=90, color="tab:red", edgecolor="k",
               linewidth=0.5, zorder=3, label=f"{len(top)} largest")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    ax.set_ylim(mag_edges[0], mag_edges[-1] + 0.2)
    days = (t_edges[1] - t_edges[0])
    ax.set_title(f"Magnitude vs. time ({len(tmag)} events; bins {days:.3g} d x 0.1 M)")


def report_catalog(cfg) -> int:
    cat_path = catalog_path(cfg)
    if not cat_path.is_file():
        raise FileNotFoundError(f"catalog not found: {cat_path} (run fetch-cat or set 'catalog')")
    log.info("Reading catalog %s", cat_path)
    rows, cat = _report_rows(cat_path)
    if not rows:
        raise ValueError(f"{cat_path} contains no events")

    located = [r for r in rows if r["latitude"] is not None and r["longitude"] is not None]
    valid = [r for r in located if -90 <= r["latitude"] <= 90 and -180 <= r["longitude"] <= 180]
    if len(valid) < len(located):
        log.warning("%d event(s) with latitude outside +-90 or longitude outside +-180 left "
                    "off the map (columns swapped?)", len(located) - len(valid))
    located = valid
    lat, lon = _arr(located, "latitude"), _arr(located, "longitude")
    mag, depth = _arr(located, "magnitude"), _arr(located, "depth_km")

    stations = {}
    sx = staxml_path(cfg)
    if sx.is_file():
        try:
            stations = station_positions(read_inventory(str(sx)))
        except Exception as exc:
            log.warning("Could not read stations from %s: %s", sx, exc)

    n_ev = len(located)
    dense = n_ev > DENSE_EVENTS
    mid = STEM_EVENTS < n_ev <= DENSE_EVENTS
    finite_mag = mag[np.isfinite(mag)]
    mag_base = float(finite_mag.min()) if finite_mag.size else 0.0

    def size(m):
        """Marker area by magnitude; much smaller when there are many events."""
        rel = np.nan_to_num(m, nan=mag_base) - mag_base + 0.5
        if dense:
            return 0.3 + 0.6 * rel ** 2
        return 3 + 5 * rel ** 2 if mid else 8 + 14 * rel ** 2

    # Depth colours use the 1st-99th percentiles so a few bad depths don't wash them out.
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("0.6")
    finite_depth = depth[np.isfinite(depth)]
    norm = None
    if finite_depth.size:
        d_lo, d_hi = np.percentile(finite_depth, [1, 99])
        norm = plt.Normalize(d_lo, d_hi if d_hi > d_lo else d_lo + 1)

    def color(d):
        return dict(c=d, cmap=cmap, norm=norm) if norm else dict(c="tab:red")

    fig = plt.figure(figsize=(16, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])

    # --- map: extent fitted to the events -------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    extent = plotting.compute_extent(cfg, lon, lat, use_cfg=False)
    plotting.style_map_axes(ax, extent)
    plotting.add_scale_bar(ax, extent)
    west, east, south, north = extent
    shown = {k: v for k, v in stations.items()
             if west <= v[1] <= east and south <= v[0] <= north}
    plotting.plot_stations(ax, shown, labels=len(shown) <= 40, by_network=False)
    if located:
        order = np.argsort(np.nan_to_num(mag, nan=-np.inf))  # largest events on top
        style = (dict(alpha=0.6, linewidth=0, rasterized=True) if dense
                 else dict(alpha=0.8, edgecolor="k", linewidth=0.2 if mid else 0.4))
        sc = ax.scatter(lon[order], lat[order], s=size(mag[order]),
                        **color(depth[order]), zorder=2, **style)
        if norm:
            fig.colorbar(sc, ax=ax, label="Depth (km)", shrink=0.8, extend="both")
    if finite_mag.size:
        for m in np.unique(np.round(np.linspace(finite_mag.min(), finite_mag.max(), 3), 1)):
            ax.scatter([], [], s=size(np.array([m]))[0], color="0.75",
                       edgecolor="k", linewidth=0.4, label=f"M {m:g}")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="lower left", fontsize=7, framealpha=0.9,
                  labelspacing=1.1)
    title = f"{len(rows)} events" + (f" ({n_ev} with a valid location)" if n_ev < len(rows) else "")
    ax.set_title(title + (f", {len(shown)} stations" if shown else ""))

    # --- magnitude vs. time -------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    timed = [r for r in rows if r["time"] is not None and r["magnitude"] is not None]
    if timed:
        timed.sort(key=lambda r: r["time"])
        tnum = mdates.date2num([r["time"].datetime for r in timed])
        tmag, tdepth = _arr(timed, "magnitude"), _arr(timed, "depth_km")
        if len(timed) > DENSE_EVENTS:
            _mag_time_density(fig, ax2, tnum, tmag)
        else:
            base = float(np.floor(tmag.min()))
            if len(timed) <= STEM_EVENTS:
                ax2.vlines(tnum, base, tmag, color="0.65", linewidth=0.6, zorder=1)
            ax2.scatter(tnum, tmag, s=size(tmag), **color(tdepth), edgecolor="k",
                        linewidth=0.2 if mid else 0.4, alpha=0.8 if mid else 1, zorder=2)
            ax2.set_ylim(base, float(tmag.max()) + 0.3)
            ax2.set_title("Magnitude vs. time")
        ax2.xaxis_date()
        _format_dates(ax2)
        # Cumulative count shows changes in the event rate at a glance.
        ax3 = ax2.twinx()
        ax3.plot(tnum, np.arange(1, len(tnum) + 1), color="tab:blue", linewidth=1.2)
        ax3.set_ylabel("Cumulative events", color="tab:blue")
        ax3.tick_params(axis="y", colors="tab:blue")
        ax3.set_ylim(0, len(tnum) * 1.02)
    else:
        ax2.text(0.5, 0.5, "No events with time and magnitude", ha="center",
                 va="center", transform=ax2.transAxes)
        ax2.set_title("Magnitude vs. time")
    ax2.set_xlabel("Time (UTC)")
    ax2.set_ylabel("Magnitude")
    ax2.grid(True, linestyle=":", linewidth=0.5)

    png = _reports_dir(cfg) / "catalog_report.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    log.info("Wrote %s (%d events, %d stations)", png, len(rows), len(stations))
    _report_sp(cfg, cat, stations)
    return 0


# ---------------------------------------------------------------------------
# report-cc
# ---------------------------------------------------------------------------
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


def _plot_distribution(pairs, events, png, title):
    """Histogram, per-station box plots (when there are several stations) and cc vs. separation."""
    cc = np.array([p["cc"] for p in pairs])
    by_sta = {}
    for p in pairs:
        by_sta.setdefault(p["station"], []).append(p["cc"])
    multi = len(by_sta) > 1

    fig, axes = plt.subplots(1, 3 if multi else 2, figsize=(16 if multi else 11, 4.5))
    ax = axes[0]
    ax.hist(cc, bins=np.linspace(min(0.0, cc.min()), 1, 51), color="#3b6ea8")
    for q, ls in ((50, "-"), (90, "--"), (99, ":")):
        v = np.percentile(cc, q)
        ax.axvline(v, color="k", ls=ls, lw=1, label=f"{q}th pct: {v:.2f}")
    ax.set(xlabel="cross-correlation", ylabel="event pairs", title=f"{title} ({len(cc)} pairs)")
    ax.legend(fontsize=8)

    if multi:
        ax = axes[1]
        stations = sorted(by_sta, key=lambda s: np.median(by_sta[s]))
        ax.boxplot([by_sta[s] for s in stations], vert=False, showfliers=False)
        ax.set_yticks(range(1, len(stations) + 1),
                      [f"{s} ({len(by_sta[s])})" for s in stations], fontsize=7)
        ax.set(xlabel="cross-correlation", title="Per station (pairs within the station)")

    ax = axes[-1]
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
    """The first ``n`` pairs with an event pair not already chosen."""
    out, seen = [], set()
    for p in ranked:
        key = (p["event_1"], p["event_2"])
        if key not in seen:
            seen.add(key)
            out.append(p)
        if len(out) == n:
            break
    return out


def _station_report(sta, pairs, rows, events, params, out, window):
    """reports/cc/<NET.STA>/: distribution and highest/lowest example pairs of one station."""
    d = out / "cc" / sta
    d.mkdir(parents=True, exist_ok=True)
    _plot_distribution(pairs, events, d / "cc_distribution.png", sta)
    ranked = sorted(pairs, key=lambda p: p["cc"])
    n = min(N_EXAMPLES, len(ranked) // 2 or 1)
    for name, chosen, label in (("high", _distinct(ranked[::-1], n), "Highest"),
                                ("low", _distinct(ranked, n), "Lowest")):
        _plot_examples(chosen, rows, events, params,
                       f"{sta}: {label.lower()} cross-correlation ({window})",
                       d / f"cc_examples_{name}.png")
    return d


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
        drop = {id(p) for p in missing}
        pairs = [p for p in pairs if id(p) not in drop]
    if not pairs:
        raise ConfigError("no correlation pairs match the snippet index")

    by_sta = {}
    for p in pairs:
        by_sta.setdefault(p["station"], []).append(p)

    out = _reports_dir(cfg)
    png = out / "cc_distribution.png"
    _plot_distribution(pairs, events, png, "All stations")
    log.info("Wrote %s (overview of %d stations)", png, len(by_sta))

    window = (f"{params['freqmin']:g}-{params['freqmax']:g} Hz, window P-{params['cc_pre']:g} s "
              f"to P+{params['cc_post']:g} s, shift up to ±{params['max_shift']:g} s")
    summary = out / "cc_stations.csv"
    with open(summary, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["station", "pairs", "events", "median_cc", "p90_cc", "max_cc",
                    "pairs_ge_0.8", "pairs_ge_0.9"])
        for k, (sta, sp) in enumerate(sorted(by_sta.items()), 1):
            d = _station_report(sta, sp, rows, events, params, out, window)
            cc = np.array([p["cc"] for p in sp])
            n_ev = len({e for p in sp for e in (p["event_1"], p["event_2"])})
            w.writerow([sta, len(cc), n_ev, f"{np.median(cc):.4f}",
                        f"{np.percentile(cc, 90):.4f}", f"{cc.max():.4f}",
                        int((cc >= 0.8).sum()), int((cc >= 0.9).sum())])
            log.info("[%d/%d] %s: %d pairs of %d events, median cc %.3f, %d >= 0.8 -> %s/", k,
                     len(by_sta), sta, len(cc), n_ev, np.median(cc), int((cc >= 0.8).sum()), d)
    log.info("Wrote %s (one row per station)", summary)

    cc = np.array([p["cc"] for p in pairs])
    log.info("cc over %d pairs at %d stations: median %.3f, 90th pct %.3f, max %.3f; %d pairs "
             ">= 0.8, %d >= 0.9", len(cc), len(by_sta), np.median(cc), np.percentile(cc, 90),
             cc.max(), int((cc >= 0.8).sum()), int((cc >= 0.9).sum()))
    return 0
