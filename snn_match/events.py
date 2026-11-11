"""fetch-wf-events: waveform snippets around the P arrival of every catalog event at every station."""

import csv
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from obspy import read_events
from obspy.geodetics import gps2dist_azimuth

from .config import ConfigError
from .preprocess import check_settings, process_snippet, settings, write_settings
from .utils import base_url, get_client, is_earthscope
from .waveforms import _match, _write_trace, file_ext, load_inventory

log = logging.getLogger(__name__)

# EarthScope usage guidelines: at most 5 concurrent connections and ~10 connections per second
# (ds.iris.edu/ds/nodes/dmc/services/usage). Exceeding them gets connections reset.
EARTHSCOPE_MAX_JOBS = 5
MIN_REQUEST_INTERVAL = 0.15  # s between request starts across all threads (< 7 per second)
STATIONS_PER_REQUEST = 50    # stations (x 3 channels) per bulk request
P_PHASES = ("P", "PG", "PN", "PB", "P*")  # catalog phase hints accepted as the first P


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
def load_quakeml(path):
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"catalog not found: {path}")
    try:
        return read_events(str(path), format="QUAKEML")
    except Exception as exc:
        raise ConfigError(f"catalog must be a QuakeML file; could not read {path} as QuakeML "
                          f"({exc})") from None


def _event_ids(cat) -> list:
    """A short, filename-safe and unique id per event, from its resource id."""
    ids, seen = [], {}
    for i, ev in enumerate(cat):
        rid = str(ev.resource_id) if ev.resource_id else ""
        m = re.search(r"eventid=([^&]+)", rid)
        raw = m.group(1) if m else rid.rstrip("/").rsplit("/", 1)[-1]
        evid = re.sub(r"[^A-Za-z0-9.-]+", "-", raw).strip("-") or f"event{i:06d}"
        n = seen.get(evid, 0)
        seen[evid] = n + 1
        ids.append(evid if n == 0 else f"{evid}-{n + 1}")
    return ids


def _catalog_p_picks(ev) -> dict:
    """{(net, sta): earliest P pick time} from the event's picks."""
    out = {}
    for pick in ev.picks:
        hint = (pick.phase_hint or "").upper()
        wid = pick.waveform_id
        if hint not in P_PHASES or wid is None or not wid.network_code or not wid.station_code:
            continue
        key = (wid.network_code, wid.station_code)
        if key not in out or pick.time < out[key]:
            out[key] = pick.time
    return out


# ---------------------------------------------------------------------------
# Stations and channels
# ---------------------------------------------------------------------------
def _three_components(sta, t, cfg):
    """(loc, [Z, N/1, E/2 codes], sample rate) of the best 3-component set active at ``t``.

    Channels must match the config's loc/chan patterns. Sets are grouped by location code
    and the first two channel letters (band + instrument, e.g. 00.HH); the highest
    sample rate wins. Returns None if no complete set exists.
    """
    groups = {}
    for cha in sta:
        if not (_match(cha.location_code, cfg.loc) and _match(cha.code, cfg.chan)):
            continue
        if (cha.start_date and cha.start_date > t) or (cha.end_date and cha.end_date < t):
            continue
        g = groups.setdefault((cha.location_code, cha.code[:2]), {"rate": 0.0, "comp": {}})
        g["comp"][cha.code[2:]] = cha.code
        g["rate"] = max(g["rate"], cha.sample_rate or 0.0)
    best = None
    for (loc, _), g in groups.items():
        comp = g["comp"]
        for horiz in (("N", "E"), ("1", "2")):
            if "Z" in comp and all(h in comp for h in horiz):
                chans = [comp["Z"], comp[horiz[0]], comp[horiz[1]]]
                if best is None or g["rate"] > best[2]:
                    best = (loc, chans, g["rate"])
                break
    return best


def _stations(inv, cfg) -> list:
    """[(net, sta_obj)] matching net/sta and the lat/lon box, each NET.STA once (all epochs kept)."""
    from .waveforms import _in_box

    merged = {}
    for net in inv:
        if not _match(net.code, cfg.net):
            continue
        for sta in net:
            if not _match(sta.code, cfg.sta) or not _in_box(sta.latitude, sta.longitude, cfg):
                continue
            merged.setdefault((net.code, sta.code), []).append(sta)
    return sorted(merged.items())


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
class _RateLimiter:
    """Spaces request starts at least ``interval`` s apart across all threads."""

    def __init__(self, interval: float):
        self._interval = interval
        self._lock = threading.Lock()
        self._next = 0.0
        self._pause_until = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next, self._pause_until)
            self._next = start + self._interval
        if start > now:
            time.sleep(start - now)

    def pause(self, seconds: float):
        """Hold back every thread (e.g. after HTTP 429)."""
        with self._lock:
            self._pause_until = max(self._pause_until, time.monotonic() + seconds)


# Server replies that mean "busy, come back later" rather than a bad request: all threads
# back off together. SCEDC answers 500 "STP clients exceeded" when its connection pool,
# shared by all users, is full.
BUSY_MESSAGES = ("stp clients exceeded", "too many requests", "service unavailable")
SCEDC_MAX_JOBS = 2


def _is_busy(exc) -> bool:
    text = str(exc).lower()
    return any(m in text for m in BUSY_MESSAGES)


def _bulk(client, bulk, limiter, retries: int = 6):
    from obspy.clients.fdsn.header import (FDSNBadRequestException, FDSNNoDataException,
                                           FDSNTooManyRequestsException,
                                           FDSNUnauthorizedException)

    for attempt in range(1, retries + 1):
        limiter.wait()
        try:
            return client.get_waveforms_bulk(bulk)
        except FDSNNoDataException:
            return None
        except FDSNBadRequestException:
            raise
        except FDSNUnauthorizedException as exc:
            raise RuntimeError("the data centre rejected the EarthScope token (401); run "
                               "`es login` again, or set earthscope_auth: false") from exc
        except Exception as exc:
            if attempt == retries:
                raise
            if isinstance(exc, FDSNTooManyRequestsException) or _is_busy(exc):
                wait = min(30 * attempt, 120)
                reason = str(exc).strip().splitlines()[0][:80] if str(exc).strip() else "429"
                log.warning("Data centre busy (%s); all threads pausing %ds (attempt %d/%d)",
                            reason, wait, attempt, retries)
                limiter.pause(wait)
                continue
            wait = 5 * attempt
            log.warning("Request failed (%s); retrying in %ds", exc, wait)
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def _plan(cfg, cat, inv, pad):
    """One task per (event, station with a P pick): request lines, output path and index row."""
    stations = _stations(inv, cfg)
    wfdir = Path(cfg.outdir) / "waveforms"
    ext = file_ext(cfg.format)
    tasks = []
    counts = dict(no_origin=0, out_of_time=0, no_picks=0, too_far=0, no_channels=0, no_p=0)
    for evid, ev in zip(_event_ids(cat), cat):
        origin = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        if origin is None or origin.time is None or origin.latitude is None:
            counts["no_origin"] += 1
            continue
        if ((cfg.starttime and origin.time < cfg.starttime)
                or (cfg.endtime and origin.time > cfg.endtime)):
            counts["out_of_time"] += 1
            continue
        mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        depth_km = max((origin.depth or 0.0) / 1000.0, 0.0)
        picks = _catalog_p_picks(ev)
        if not picks:
            counts["no_picks"] += 1
            continue

        for (net, sta_code), epochs in stations:
            if (net, sta_code) not in picks:
                counts["no_p"] += 1
                continue
            sta = next((s for s in epochs
                        if (not s.start_date or s.start_date <= origin.time)
                        and (not s.end_date or s.end_date >= origin.time)), None)
            if sta is None or sta.latitude is None:
                continue
            dist_m, _, _ = gps2dist_azimuth(origin.latitude, origin.longitude,
                                            sta.latitude, sta.longitude)
            dist_km = dist_m / 1000.0
            if cfg.dist_cut is not None and dist_km > cfg.dist_cut:
                counts["too_far"] += 1
                continue

            p_time = picks[(net, sta_code)]

            comps = _three_components(sta, p_time, cfg)
            if comps is None:
                counts["no_channels"] += 1
                continue
            loc, chans, rate = comps
            t1, t2 = p_time - cfg.pre_pick, p_time + cfg.post_pick
            path = wfdir / f"{evid}_{net}.{sta_code}.{ext}"
            tasks.append(dict(
                evid=evid, net=net, sta=sta_code, path=path, p_time=p_time, chans=chans,
                native_sr=rate,
                bulk=[(net, sta_code, loc or "--", c, t1 - pad, t2 + pad) for c in chans],
                row=dict(event_id=evid, origin_time=str(origin.time),
                         ev_latitude=origin.latitude, ev_longitude=origin.longitude,
                         ev_depth_km=round(depth_km, 3),
                         magnitude=mag.mag if mag else "",
                         magnitude_type=(mag.magnitude_type or "") if mag else "",
                         network=net, station=sta_code, location=loc, channels=",".join(chans),
                         sampling_rate=cfg.sr, native_sr=rate, st_latitude=sta.latitude,
                         st_longitude=sta.longitude, dist_km=round(dist_km, 3),
                         p_time=str(p_time),
                         starttime=str(t1), endtime=str(t2), file=str(path)),
            ))
    return tasks, counts, len(stations)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _batches(tasks):
    """Group tasks by event, STATIONS_PER_REQUEST at a time (windows of one event are close)."""
    by_event = {}
    for t in tasks:
        by_event.setdefault(t["evid"], []).append(t)
    for group in by_event.values():
        for i in range(0, len(group), STATIONS_PER_REQUEST):
            yield group[i:i + STATIONS_PER_REQUEST]


def _jobs(cfg) -> int:
    jobs = cfg.jobs or 4
    url = base_url(cfg.client)
    if is_earthscope(url) and jobs > EARTHSCOPE_MAX_JOBS:
        log.warning("jobs %d exceeds EarthScope's limit of %d concurrent connections; using %d",
                    jobs, EARTHSCOPE_MAX_JOBS, EARTHSCOPE_MAX_JOBS)
        jobs = EARTHSCOPE_MAX_JOBS
    if "scedc" in url.lower() and jobs > SCEDC_MAX_JOBS:
        log.info("SCEDC: using %d parallel requests (its connection pool is shared by all users)",
                 SCEDC_MAX_JOBS)
        jobs = SCEDC_MAX_JOBS
    return jobs


def setup_snippets(cfg, get_inventory):
    """Shared by fetch-wf-events and cut-wf: settings check, catalog, plan.

    Returns (proc, wfdir, tasks, todo, present); ``get_inventory()`` supplies the stations.
    """
    cfg.require("catalog", "pre_pick", "post_pick", "freqmin", "freqmax")
    proc = settings(cfg)
    wfdir = Path(cfg.outdir) / "waveforms"
    check_settings(wfdir, proc)
    cat = load_quakeml(cfg.catalog)
    log.info("Read %d events from %s", len(cat), cfg.catalog)

    inv = get_inventory()
    tasks, counts, n_sta = _plan(cfg, cat, inv, proc["edge_pad"])
    log.info("%d event-station snippets planned (%d stations); skipped: %d events without an "
             "origin, %d outside starttime/endtime, %d events without P picks, %d pairs without "
             "a P pick, %d pairs beyond dist_cut, %d without a 3-component channel set",
             len(tasks), n_sta, counts["no_origin"], counts["out_of_time"], counts["no_picks"],
             counts["no_p"], counts["too_far"], counts["no_channels"])
    if not tasks and counts["no_picks"] == len(cat) - counts["no_origin"] - counts["out_of_time"]:
        log.warning("No event in the catalog has P picks; a QuakeML catalog with picks "
                    "(e.g. from the network's event service with arrivals) is needed.")

    todo = [t for t in tasks if not t["path"].exists()]
    present = len(tasks) - len(todo)
    if todo:
        write_settings(wfdir, proc)
    log.info("Processing: demean, detrend, taper over %.1f s padding, %g-%g Hz bandpass, %g Hz, "
             "window P-%g s to P+%g s (%d samples)", proc["edge_pad"], proc["freqmin"],
             proc["freqmax"], proc["sr"], proc["pre_pick"], proc["post_pick"], proc["npts"])
    return proc, wfdir, tasks, todo, present


def write_index(cfg, tasks) -> None:
    """<outdir>/event_waveforms.csv listing every planned snippet that exists on disk."""
    index = Path(cfg.outdir) / "event_waveforms.csv"
    rows = [t["row"] for t in tasks if t["path"].exists()]
    if rows:
        with open(index, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        log.info("Wrote %s (%d snippets)", index, len(rows))


def fetch_event_waveforms(cfg) -> int:
    client = get_client(cfg)
    proc, wfdir, tasks, todo, present = setup_snippets(cfg, lambda: load_inventory(cfg, client))
    jobs = _jobs(cfg)
    limiter = _RateLimiter(MIN_REQUEST_INTERVAL)
    local = threading.local()

    def thread_client():
        # One client per thread (obspy clients are not guaranteed thread-safe);
        # the EarthScope token is shared.
        if not hasattr(local, "client"):
            local.client = get_client(cfg)
        return local.client

    def run(batch):
        res = dict(written=0, no_data=0, incomplete=0, rejected=0, failed=0, unwritable=0)
        bulk = [line for t in batch for line in t["bulk"]]
        try:
            st = _bulk(thread_client(), bulk, limiter)
        except Exception as exc:
            log.error("%s: request for %d stations failed: %s", batch[0]["evid"], len(batch), exc)
            res["failed"] += len(batch)
            return res
        for t in batch:
            sub = st.select(network=t["net"], station=t["sta"]) if st else []
            got = {tr.stats.channel for tr in sub}
            want = {line[3] for line in t["bulk"]}
            if not sub:
                res["no_data"] += 1
                continue
            if got != want:
                res["incomplete"] += 1
                log.debug("%s %s.%s: missing %s", t["evid"], t["net"], t["sta"],
                          ",".join(sorted(want - got)))
                continue
            processed, reason = process_snippet(sub.copy(), t["p_time"], t["chans"], proc,
                                                expected_sr=t["native_sr"])
            if processed is None:
                res["rejected"] += 1
                log.debug("%s %s.%s: not written (%s)", t["evid"], t["net"], t["sta"], reason)
            elif _write_trace(processed, t["path"], cfg.format):
                res["written"] += 1
            else:
                res["unwritable"] += 1
        return res

    batches = list(_batches(todo))
    log.info("Downloading %d snippets (%d already present) in %d bulk requests with %d "
             "parallel connections", len(todo), present, len(batches), jobs)
    totals = dict(written=0, no_data=0, incomplete=0, rejected=0, failed=0, unwritable=0)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run, b) for b in batches]
        for i, fut in enumerate(as_completed(futures), 1):
            for k, v in fut.result().items():
                totals[k] += v
            if i % 20 == 0 or i == len(futures):
                log.info("%d/%d requests done (%d snippets written, %.0f s)",
                         i, len(futures), totals["written"], time.monotonic() - t0)

    write_index(cfg, tasks)

    log.info("Done: %d written, %d already present, %d with no data, %d missing a component, "
             "%d rejected in processing (gaps, short data; -v for reasons), %d in failed "
             "requests, %d could not be written",
             totals["written"], present, totals["no_data"], totals["incomplete"],
             totals["rejected"], totals["failed"], totals["unwritable"])
    return 1 if totals["failed"] or totals["unwritable"] else 0
