"""fetch-sta / fetch-sta-rand / remove-sta: download and edit station metadata (StationXML)."""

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


def _split_code(pattern: str):
    """NET.STA.LOC.CHA pattern -> (net, sta, loc, cha); a LOC of "--" means the empty code."""
    net, sta, loc, cha = pattern.split(".")
    return net, sta, "" if loc == "--" else loc, cha


def _channel_matches(net, sta, cha, patterns) -> bool:
    from fnmatch import fnmatchcase

    codes = (net.code, sta.code, cha.location_code, cha.code)
    return any(all(fnmatchcase(c.upper(), p) for c, p in zip(codes, pat)) for pat in patterns)


def _station_only_matches(net, sta, patterns) -> bool:
    """A channel-less station (level: station) matches NET.STA.*.* patterns on NET.STA alone."""
    from fnmatch import fnmatchcase

    return any(fnmatchcase(net.code.upper(), n) and fnmatchcase(sta.code.upper(), s)
               and l == "*" and c == "*" for n, s, l, c in patterns)


def _match_channels(inv, patterns) -> list:
    """Unique NET.STA.LOC.CHA codes in ``inv`` matching any of ``patterns`` (fnmatch).

    Channel-less stations are listed as NET.STA (see ``_station_only_matches``).
    """
    out = []
    for net in inv:
        for sta in net:
            if not sta.channels:
                if _station_only_matches(net, sta, patterns):
                    out.append(f"{net.code}.{sta.code}")
                continue
            out += [f"{net.code}.{sta.code}.{cha.location_code or '--'}.{cha.code}"
                    for cha in sta if _channel_matches(net, sta, cha, patterns)]
    return list(dict.fromkeys(out))


def _drop_channels(inv, patterns) -> None:
    """Remove, in place, matching channels, then stations left without channels, then empty
    networks."""
    for net in inv:
        kept = []
        for sta in net.stations:
            if not sta.channels:
                if not _station_only_matches(net, sta, patterns):
                    kept.append(sta)
                continue
            sta.channels = [c for c in sta.channels
                            if not _channel_matches(net, sta, c, patterns)]
            if sta.selected_number_of_channels is not None:
                sta.selected_number_of_channels = len(sta.channels)
            if sta.channels:
                kept.append(sta)
        net.stations = kept
        if net.selected_number_of_stations is not None:
            net.selected_number_of_stations = len(net.stations)
    inv.networks = [net for net in inv if net.stations]


def remove_stations(cfg) -> int:
    """remove-sta: interactively drop channels from the StationXML, keeping a _prev.xml copy."""
    import shutil

    from obspy import read_inventory

    path = staxml_path(cfg)
    if not path.is_file():
        log.error("StationXML not found: %s (run fetch-sta first)", path)
        return 1
    inv = read_inventory(str(path), format="STATIONXML")

    try:
        reply = input("Channel(s) to remove as NET.STA.LOC.CHA (wildcards * ? [] allowed, "
                      "-- for an empty location, comma-separated): ")
    except EOFError:
        reply = ""
    raw = [p.strip().upper() for p in reply.split(",") if p.strip()]
    if not raw:
        print("Nothing entered; no changes made.")
        return 0
    bad = [p for p in raw if p.count(".") != 3]
    if bad:
        log.error("Codes must look like NET.STA.LOC.CHA (e.g. CI.PAS.--.HHZ, CI.PAS.*.HH?, "
                  "CI.PAS.*.*): %s", ", ".join(bad))
        return 2
    patterns = [_split_code(p) for p in raw]

    matches = _match_channels(inv, patterns)
    if not matches:
        print(f"No channels in {path} match {', '.join(raw)}; no changes made.")
        return 0

    print(f"{len(matches)} channel(s) match:")
    for code in matches:
        print(f"  {code}")
    try:
        confirm = input(f"Remove them from {path}? [y/N] ").strip().lower()
    except EOFError:
        confirm = ""
    if confirm not in ("y", "yes"):
        print("Aborted; no changes made.")
        return 0

    stations_before = {(n.code, s.code) for n in inv for s in n}
    nets_before = {net.code for net in inv}
    _drop_channels(inv, patterns)
    stations_after = {(n.code, s.code) for n in inv for s in n}
    emptied_sta = sorted(f"{a}.{b}" for a, b in stations_before - stations_after)
    emptied_net = sorted(nets_before - {net.code for net in inv})

    prev = path.with_name(f"{path.stem}_prev.xml")
    shutil.copy2(path, prev)
    inv.write(str(path), format="STATIONXML")

    log.info("Removed %d channel code(s) from %s; previous version saved to %s",
             len(matches), path, prev)
    if emptied_sta:
        log.info("Dropped now-empty station(s): %s", ", ".join(emptied_sta))
    if emptied_net:
        log.info("Dropped now-empty network(s): %s", ", ".join(emptied_net))
    return 0
