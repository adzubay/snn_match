"""fetch-sta / fetch-sta-rand: download station metadata (StationXML)."""

import logging
import re
from pathlib import Path

from .utils import get_client

log = logging.getLogger(__name__)


def staxml_path(cfg) -> Path:
    """Where StationXML is written/read: ``staxml``, else <outdir>/stations.xml."""
    return Path(cfg.staxml) if cfg.staxml else Path(cfg.outdir) / "stations.xml"


def station_positions(inv) -> dict:
    """{(net, sta): (lat, lon)} for every station in an inventory."""
    out = {}
    for net in inv:
        for sta in net:
            if sta.latitude is not None and sta.longitude is not None:
                out.setdefault((net.code, sta.code), (sta.latitude, sta.longitude))
    return out


def channel_codes(inv) -> list:
    """Sorted unique NET.STA.LOC.CHA codes (NET.STA if the inventory has no channels)."""
    codes = set()
    for net in inv:
        for sta in net:
            if not sta.channels:
                codes.add(f"{net.code}.{sta.code}")
            for cha in sta:
                codes.add(f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}")
    return sorted(codes)


def _query(client, cfg, **overrides):
    """get_stations() with the config's selectors, box and times; None if nothing matched."""
    from obspy.clients.fdsn.header import FDSNNoDataException

    kwargs = dict(level=cfg.level, **cfg.selectors(), **cfg.box(), **cfg.time_kwargs())
    kwargs.update(overrides)
    log.info("Requesting stations: %s", kwargs)
    try:
        return client.get_stations(**kwargs)
    except FDSNNoDataException:
        return None


def _write_inventory(inv, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.write(str(out), format="STATIONXML")
    contents = inv.get_contents()
    log.info(
        "Wrote %s (%d networks, %d stations, %d channels)",
        out,
        len(contents["networks"]),
        len(contents["stations"]),
        len(contents["channels"]),
    )


def _keep_stations(inv, keep) -> None:
    """Drop, in place, every station whose (net, sta) is not in ``keep``, then empty networks."""
    for net in inv:
        net.stations = [s for s in net.stations if (net.code, s.code) in keep]
    inv.networks = [net for net in inv if net.stations]


def fetch_stations(cfg) -> int:
    inv = _query(get_client(cfg), cfg)
    if inv is None:
        log.warning("No stations matched the request; nothing written.")
        return 0
    _write_inventory(inv, staxml_path(cfg))
    return 0


def fetch_random_stations(cfg) -> int:
    """fetch-sta-rand: like fetch-sta, but keep only N randomly chosen stations."""
    import random

    try:
        reply = input("Number of stations to pick at random: ").strip()
    except EOFError:
        reply = ""
    try:
        n = int(reply)
    except ValueError:
        log.error("Expected a whole number, got %r", reply)
        return 2
    if n <= 0:
        log.error("The number of stations must be positive, got %d", n)
        return 2

    level = cfg.level
    if level == "network":
        log.warning("level 'network' has no stations; writing at level 'station' instead.")
        level = "station"

    # Cheap station-level query to find the candidates, then fetch only the chosen ones.
    client = get_client(cfg)
    candidates = _query(client, cfg, level="station")
    if candidates is None:
        log.warning("No stations matched the request; nothing written.")
        return 0
    pairs = sorted({(net.code, sta.code) for net in candidates for sta in net})

    if n > len(pairs):
        print(f"Requested {n} stations but only {len(pairs)} match the config; "
              f"taking all {len(pairs)}.")
        chosen = set(pairs)
    else:
        chosen = set(random.sample(pairs, n))
    log.info("Chosen stations: %s", ", ".join(f"{a}.{b}" for a, b in sorted(chosen)))

    if level == "station":
        inv = candidates
    else:
        # Taking everything: repeat the config's own request rather than listing every code.
        narrow = {} if len(chosen) == len(pairs) else dict(
            network=",".join(sorted({a for a, _ in chosen})),
            station=",".join(sorted({b for _, b in chosen})),
        )
        inv = _query(client, cfg, level=level, **narrow)
        if inv is None:
            log.warning("The %s-level request for the chosen stations returned nothing; "
                        "nothing written.", level)
            return 0
    # The net x sta request above can return extra combinations; keep only those chosen.
    _keep_stations(inv, chosen)
    _write_inventory(inv, staxml_path(cfg))
    return 0
