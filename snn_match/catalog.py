"""fetch-cat: download an event catalog (QuakeML + CSV summary), optionally with picks."""

import csv
import logging
from pathlib import Path

from .config import ConfigError
from .utils import get_client

log = logging.getLogger(__name__)

CSV_FIELDS = ["event_id", "time", "latitude", "longitude", "depth_km",
              "magnitude", "magnitude_type", "description"]


def _event_id(event) -> str:
    rid = str(event.resource_id.id)
    if "eventid=" in rid:
        return rid.split("eventid=")[1].split("&")[0]
    return rid.replace("=", "/").rstrip("/").split("/")[-1]


def catalog_rows(cat) -> list:
    """Flatten a Catalog into dicts (missing values are None, time is UTCDateTime)."""
    rows = []
    for ev in cat:
        org = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        rows.append({
            "event_id": _event_id(ev),
            "time": org.time if org and org.time else None,
            "latitude": org.latitude if org else None,
            "longitude": org.longitude if org else None,
            "depth_km": org.depth / 1000.0 if org and org.depth is not None else None,
            "magnitude": mag.mag if mag else None,
            "magnitude_type": mag.magnitude_type if mag else None,
            "description": ev.event_descriptions[0].text if ev.event_descriptions else "",
        })
    return rows


def _format_row(row: dict) -> dict:
    """A catalog_rows() dict as CSV strings (ISO time, depth to 1 m, blanks for missing)."""
    row = dict(row)
    row["time"] = row["time"].isoformat() if row["time"] else ""
    row["depth_km"] = round(row["depth_km"], 3) if row["depth_km"] is not None else ""
    for key in ("latitude", "longitude", "magnitude", "magnitude_type"):
        if row[key] is None:
            row[key] = ""
    return row


def _write_csv(cat, path: Path) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in catalog_rows(cat):
            writer.writerow(_format_row(row))


MIN_SPAN = 3600.0  # s; a window that still times out at this length is an error


def _request(client, kwargs, retries: int = 4):
    """get_events() with retries for transient server errors; timeouts are re-raised."""
    import time

    from obspy.clients.fdsn.header import (FDSNBadRequestException, FDSNNoDataException,
                                           FDSNTimeoutException, FDSNUnauthorizedException)

    for attempt in range(1, retries + 1):
        try:
            return client.get_events(orderby="time-asc", **kwargs)
        except FDSNNoDataException:
            return None
        except (FDSNTimeoutException, FDSNBadRequestException, FDSNUnauthorizedException):
            raise
        except Exception as exc:
            if "timed out" in str(exc).lower():
                raise FDSNTimeoutException(str(exc)) from exc
            if attempt == retries:
                raise
            wait = 10 * attempt
            log.warning("Event request failed (%s); retrying in %ds",
                        str(exc).strip().splitlines()[0], wait)
            time.sleep(wait)


def _fetch_window(client, kwargs, t0, t1, cat, seen):
    """Add the events in [t0, t1] to ``cat``; halve the window whenever the server times out."""
    from obspy.clients.fdsn.header import FDSNTimeoutException

    try:
        part = _request(client, dict(kwargs, starttime=t0, endtime=t1))
    except FDSNTimeoutException:
        if t1 - t0 <= MIN_SPAN:
            raise RuntimeError(f"event request for {t0} - {t1} timed out even at "
                               f"{MIN_SPAN / 3600:g} h; narrow the region or raise minmag")
        mid = t0 + (t1 - t0) / 2
        log.warning("Timed out on %s - %s; splitting into two halves", t0, t1)
        _fetch_window(client, kwargs, t0, mid, cat, seen)
        _fetch_window(client, kwargs, mid, t1, cat, seen)
        return
    added = 0
    for ev in part or []:
        rid = str(ev.resource_id)
        if rid not in seen:  # an event exactly on a window boundary comes back twice
            seen.add(rid)
            cat.append(ev)
            added += 1
    log.info("%s - %s: %d events (%d total)", t0, t1, added, len(cat))


def fetch_catalog(cfg) -> int:
    from obspy import Catalog

    client = get_client(cfg)
    kwargs = dict(cfg.box())
    if cfg.minmag is not None:
        kwargs["minmagnitude"] = cfg.minmag
    if cfg.maxmag is not None:
        kwargs["maxmagnitude"] = cfg.maxmag
    if cfg.include_picks:
        kwargs["includearrivals"] = True
    log.info("Requesting events: %s", dict(kwargs, **cfg.time_kwargs()))

    cat, seen = Catalog(), set()
    if cfg.starttime is not None and cfg.endtime is not None:
        # Request in chunks of cat_chunk days so no single reply is too large to finish in
        # time; chunks that still time out are split further.
        step = cfg.cat_chunk * 86400.0
        t = cfg.starttime
        while t < cfg.endtime:
            t_next = min(t + step, cfg.endtime)
            _fetch_window(client, kwargs, t, t_next, cat, seen)
            t = t_next
        cat.events.sort(key=lambda ev: (ev.preferred_origin() or ev.origins[0]).time
                        if (ev.preferred_origin() or ev.origins) else 0)
    else:
        log.info("starttime/endtime not both set: one request (cannot be split if it times out)")
        cat = _request(client, dict(kwargs, **cfg.time_kwargs())) or Catalog()
    if not len(cat):
        log.warning("No events matched the request; nothing written.")
        return 0

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    xml_path = outdir / "catalog.xml"
    csv_path = outdir / "catalog.csv"
    cat.write(str(xml_path), format="QUAKEML")
    _write_csv(cat, csv_path)
    n_picks = sum(len(ev.picks) for ev in cat)
    log.info("Wrote %d events (%d picks) to %s and %s", len(cat), n_picks, xml_path, csv_path)
    if cfg.include_picks and not n_picks:
        log.warning("include_picks is true but the data centre returned no picks")
    return 0


def catalog_path(cfg) -> Path:
    """``catalog`` if set, else <outdir>/catalog.csv, else <outdir>/catalog.xml."""
    if cfg.catalog:
        return Path(cfg.catalog)
    csv_path = Path(cfg.outdir) / "catalog.csv"
    return csv_path if csv_path.is_file() else Path(cfg.outdir) / "catalog.xml"


# ---------------------------------------------------------------------------
# filter-cat: keep only picks from stations in the StationXML
# ---------------------------------------------------------------------------
def filtered_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_filt{path.suffix or '.xml'}")


def _strip_event(ev, keep) -> tuple:
    """Remove, in place, picks and pick/station-linked records of stations not in ``keep``.

    Returns (picks kept, picks removed).
    """
    def ok(wid):
        return wid is not None and (wid.network_code, wid.station_code) in keep

    n0 = len(ev.picks)
    ev.picks = [p for p in ev.picks if ok(p.waveform_id)]
    pick_ids = {str(p.resource_id) for p in ev.picks}
    for org in ev.origins:
        org.arrivals = [a for a in org.arrivals if str(a.pick_id) in pick_ids]
    ev.amplitudes = [a for a in ev.amplitudes
                     if ok(a.waveform_id) and (a.pick_id is None or str(a.pick_id) in pick_ids)]
    amp_ids = {str(a.resource_id) for a in ev.amplitudes}
    ev.station_magnitudes = [
        s for s in ev.station_magnitudes
        if ok(s.waveform_id) and (s.amplitude_id is None or str(s.amplitude_id) in amp_ids)]
    sm_ids = {str(s.resource_id) for s in ev.station_magnitudes}
    for mag in ev.magnitudes:
        mag.station_magnitude_contributions = [
            c for c in mag.station_magnitude_contributions
            if str(c.station_magnitude_id) in sm_ids]
    return len(ev.picks), n0 - len(ev.picks)


def filter_catalog(cfg) -> int:
    import time

    from obspy import read_inventory

    from .events import load_quakeml
    from .stations import staxml_path

    cfg.require("catalog")
    src = Path(cfg.catalog)
    sx = staxml_path(cfg)
    if not sx.is_file():
        raise ConfigError(f"StationXML not found: {sx} (run fetch-sta first)")
    keep = {(net.code, sta.code) for net in read_inventory(str(sx)) for sta in net}
    log.info("Keeping picks from the %d stations in %s", len(keep), sx)

    t0 = time.monotonic()
    cat = load_quakeml(src)
    log.info("Read %d events from %s (%.0f s)", len(cat), src, time.monotonic() - t0)
    kept = removed = no_picks = 0
    for ev in cat:
        k, r = _strip_event(ev, keep)
        kept += k
        removed += r
        no_picks += k == 0

    out = filtered_path(src)
    if out.resolve() == src.resolve():
        raise ConfigError(f"refusing to overwrite the input catalog {src}")
    cat.write(str(out), format="QUAKEML")
    log.info("Wrote %s: %d events, %d picks kept, %d removed (%d events have no picks left at "
             "these stations); %.1f MB -> %.1f MB", out, len(cat), kept, removed, no_picks,
             src.stat().st_size / 1e6, out.stat().st_size / 1e6)
    log.info("Set `catalog: %s` to use it", out)
    return 0


# ---------------------------------------------------------------------------
# Reading catalog CSVs (report-cat)
# ---------------------------------------------------------------------------
# Accepted CSV header spellings (case-insensitive) for the fetch-cat columns.
# A bare "depth" column is deliberately NOT mapped to depth_km: its units vary
# between catalogs (m or km), so it is kept as its own column instead.
_CSV_ALIASES = {
    "event_id": ("event_id", "evid", "eventid", "id"),
    "time": ("time", "origin_time", "datetime"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng"),
    "depth_km": ("depth_km",),
    "magnitude": ("magnitude", "mag"),
    "magnitude_type": ("magnitude_type", "magtype", "mag_type"),
    "description": ("description",),
}
_REQUIRED = ("time", "latitude", "longitude", "magnitude")


def _parse_time(text: str):
    """UTCDateTime from ISO-like text, including offsets such as ``+00:00``."""
    from datetime import datetime, timezone

    from obspy import UTCDateTime

    try:
        return UTCDateTime(text)
    except Exception:
        dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return UTCDateTime(dt)


def _read_catalog_csv(path: Path):
    """Rows of a catalog CSV with standard column names; None if it is not a catalog.

    Returns (rows, extra_columns). Each row keeps its original strings, plus
    ``_t`` (UTCDateTime) for sorting and de-duplication.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        lower = {h.strip().lower(): h for h in header}
        mapping = {}
        for std, names in _CSV_ALIASES.items():
            src = next((lower[n] for n in names if n in lower), None)
            if src is not None:
                mapping[src] = std
        if not all(std in mapping.values() for std in _REQUIRED):
            return None
        extras = [h for h in header if h not in mapping]
        rows, bad = [], 0
        for raw in reader:
            row = {std: (raw.get(src) or "").strip() for src, std in mapping.items()}
            row.update({h: raw.get(h, "") for h in extras})
            try:
                row["_t"] = _parse_time(row["time"])
            except Exception:
                bad += 1
                continue
            row["time"] = row["_t"].isoformat()
            rows.append(row)
    if bad:
        log.warning("%s: dropped %d row(s) with an unreadable time", path.name, bad)
    return rows, extras

