"""Matplotlib helpers shared by the report commands."""

import sys

import matplotlib

# The commands only write files, so use the non-interactive Agg backend. Inside a
# Jupyter/IPython session keep the notebook's backend so inline figures still work.
if "IPython" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

__all__ = ["plt", "compute_extent", "style_map_axes", "plot_stations", "add_scale_bar"]


def _pad(lo: float, hi: float, min_span: float = 0.5):
    span = max(hi - lo, min_span)
    mid = (lo + hi) / 2.0
    half = span * 0.58  # ~16% total padding
    return mid - half, mid + half


def compute_extent(cfg, lons, lats, use_cfg: bool = True):
    """Return (west, east, south, north) covering the data.

    With ``use_cfg`` any minlon/maxlon/minlat/maxlat set in the config
    override the data-derived bounds.
    """
    lons, lats = list(lons), list(lats)
    if lons and lats:
        west, east = _pad(min(lons), max(lons))
        south, north = _pad(min(lats), max(lats))
    else:
        west, east, south, north = -180.0, 180.0, -90.0, 90.0

    if use_cfg:
        w = cfg.minlon if cfg.minlon is not None else west
        e = cfg.maxlon if cfg.maxlon is not None else east
        s = cfg.minlat if cfg.minlat is not None else south
        n = cfg.maxlat if cfg.maxlat is not None else north
        if w < e and s < n:  # ignore overrides that would invert the axes
            west, east, south, north = w, e, s, n

    return max(west, -180.0), min(east, 180.0), max(south, -90.0), min(north, 90.0)


def style_map_axes(ax, extent) -> None:
    """Plain lat/lon axes with a latitude-corrected aspect ratio."""
    west, east, south, north = extent
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    mid_cos = float(np.clip(np.cos(np.radians((south + north) / 2.0)), 0.1, 1.0))
    ax.set_aspect(1.0 / mid_cos, adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")


def plot_stations(ax, stations: dict, labels: bool = True, by_network: bool = True,
                  size: float = 45) -> None:
    """Draw stations ({(net, sta): (lat, lon)}) as triangles, optionally labelled."""
    if not stations:
        return
    if by_network:
        nets = sorted({net for net, _ in stations})
        cmap = plt.get_cmap("tab10")
        for i, net in enumerate(nets):
            pts = [(lon, lat) for (n, _), (lat, lon) in stations.items() if n == net]
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, marker="^", s=size, color=cmap(i % 10),
                       edgecolor="k", linewidth=0.6, label=net, zorder=3)
        if len(nets) > 1:
            ax.legend(title="Network", fontsize=7, title_fontsize=8, loc="best")
    else:
        xs = [lon for lat, lon in stations.values()]
        ys = [lat for lat, lon in stations.values()]
        ax.scatter(xs, ys, marker="^", s=size, color="tab:blue", edgecolor="k",
                   linewidth=0.6, label="Stations", zorder=3)

    if labels:
        for (net, sta), (lat, lon) in stations.items():
            ax.annotate(f"{net}.{sta}", (lon, lat), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, zorder=4,
                        clip_on=True)


def _nice_length(target: float) -> float:
    """Largest 1, 2 or 5 x 10^k not above ``target``."""
    if target <= 0:
        return 1.0
    exp = 10.0 ** np.floor(np.log10(target))
    return max(m * exp for m in (1, 2, 5) if m * exp <= target)


def add_scale_bar(ax, extent, fraction: float = 0.2) -> None:
    """Draw a km scale bar in the lower right of a lat/lon map, about ``fraction`` of
    its width long. Lengths are east-west at the map's middle latitude."""
    import matplotlib.patheffects as pe

    west, east, south, north = extent
    km_per_deg = 111.32 * float(np.cos(np.radians((south + north) / 2.0)))
    if km_per_deg <= 0:
        return
    length_km = _nice_length((east - west) * km_per_deg * fraction)
    length_deg = length_km / km_per_deg
    x1 = east - 0.05 * (east - west)
    x0 = x1 - length_deg
    y = south + 0.05 * (north - south)
    halo = [pe.withStroke(linewidth=5, foreground="white")]
    ax.plot([x0, x1], [y, y], color="k", linewidth=3, solid_capstyle="butt",
            path_effects=halo, zorder=5)
    for x in (x0, x1):
        ax.plot([x, x], [y - 0.008 * (north - south), y + 0.008 * (north - south)],
                color="k", linewidth=1.5, zorder=5)
    label = f"{length_km:g} km"
    ax.annotate(label, ((x0 + x1) / 2, y), xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, zorder=5,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])
