"""fetch-wf: download waveform data."""

import logging
import time
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read_inventory

from .stations import staxml_path
from .utils import get_client

log = logging.getLogger(__name__)

_EXT = {"MSEED": "mseed"}


def file_ext(fmt: str) -> str:
    """File extension used for a waveform format."""
    return _EXT.get(fmt, fmt.lower())


# ---------------------------------------------------------------------------
# Channel selection
# ---------------------------------------------------------------------------
def _match(code: str, patterns) -> bool:
    code = code.upper() or "--"  # empty location code is written "--"
    return any(fnmatchcase(code, p.upper()) for p in patterns)


def _in_box(lat, lon, cfg) -> bool:
    if lat is None or lon is None:
        return True
    if cfg.minlat is not None and lat < cfg.minlat:
        return False
    if cfg.maxlat is not None and lat > cfg.maxlat:
        return False
    if cfg.minlon is not None and lon < cfg.minlon:
        return False
    if cfg.maxlon is not None and lon > cfg.maxlon:
        return False
    return True


def load_inventory(cfg, client):
    """Use the local StationXML if it exists, else ask the client."""
    path = staxml_path(cfg)
    if path.is_file():
        log.info("Reading stations from %s", path)
        return read_inventory(str(path))

    log.info("No local StationXML; querying the station service")
    kwargs = dict(level="channel", **cfg.selectors(), **cfg.box(), **cfg.time_kwargs())
    return client.get_stations(**kwargs)


def collect_channels(inv, cfg) -> dict:
    """Return {(net, sta): {(loc, cha): [start, end]}} filtered by the config.

    Channel epochs are clipped to [starttime, endtime]; multiple epochs of the
    same channel code are merged into a single window.
    """
    result: dict = {}
    for net in inv:
        if not _match(net.code, cfg.net):
            continue
        for sta in net:
            if not _match(sta.code, cfg.sta):
                continue
            if not _in_box(sta.latitude, sta.longitude, cfg):
                continue
            for cha in sta:
                if not (_match(cha.location_code, cfg.loc) and _match(cha.code, cfg.chan)):
                    continue
                t1 = max(cfg.starttime, cha.start_date) if cha.start_date else cfg.starttime
                t2 = min(cfg.endtime, cha.end_date) if cha.end_date else cfg.endtime
                if t1 >= t2:
                    continue
                window = result.setdefault((net.code, sta.code), {}).setdefault(
                    (cha.location_code, cha.code), [t1, t2]
                )
                window[0] = min(window[0], t1)
                window[1] = max(window[1], t2)
    return result


def time_chunks(t0, t1, step):
    cur = t0
    while cur < t1:
        nxt = min(cur + step, t1)
        yield cur, nxt
        cur = nxt


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _outfile(cfg, net, sta, loc, cha, c0, c1) -> Path:
    ext = file_ext(cfg.format)
    stamp = f"{c0.strftime('%Y%m%dT%H%M%S')}__{c1.strftime('%Y%m%dT%H%M%S')}"
    name = f"{net}.{sta}.{loc}.{cha}__{stamp}.{ext}"
    return Path(cfg.outdir) / "waveforms" / net / sta / name


def _get_waveforms(client, bulk, retries: int = 3):
    """Bulk request with retries. Returns None when the server has no data."""
    from obspy.clients.fdsn.header import (FDSNBadRequestException, FDSNNoDataException,
                                           FDSNUnauthorizedException)

    for attempt in range(1, retries + 1):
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
            wait = 5 * attempt
            log.warning("Request failed (%s); retrying in %ds", exc, wait)
            time.sleep(wait)


def _prepare(cfg):
    """(client, channels, inventory) for the config, or None if nothing matches."""
    from obspy.clients.fdsn.header import FDSNNoDataException

    cfg.require("starttime", "endtime")
    client = get_client(cfg)
    try:
        inv = load_inventory(cfg, client)
    except FDSNNoDataException:
        log.warning("No stations matched the request; nothing to download.")
        return None
    channels = collect_channels(inv, cfg)
    if not channels:
        log.warning("No channels matched the config; nothing to download.")
        return None
    n_chan = sum(len(v) for v in channels.values())
    log.info("Selected %d channels at %d stations", n_chan, len(channels))
    return client, channels, inv


def _write_trace(st, path: Path, fmt: str) -> bool:
    """Write ``st`` to ``path``; for miniSEED, retry uncompressed if compression fails.

    Steim-1/2 can only store sample-to-sample differences that fit in 32/30 bits, so
    glitchy data (spikes, garbage samples) can fail to re-encode. INT32 (or FLOAT64 for
    float data) has no such limit. Returns False, with no file left behind, if all fail.
    """
    try:
        st.write(str(path), format=fmt)
        return True
    except Exception as exc:
        path.unlink(missing_ok=True)
        if fmt != "MSEED":
            log.warning("%s: could not write (%s); skipped", path.name, exc)
            return False
        first = exc

    is_int = all(np.issubdtype(tr.data.dtype, np.integer) for tr in st)
    if is_int and any(np.abs(tr.data).max(initial=0) > np.iinfo(np.int32).max for tr in st):
        is_int = False
    encoding = "INT32" if is_int else "FLOAT64"
    out = st.copy()
    for tr in out:
        tr.data = tr.data.astype(np.int32 if is_int else np.float64)
        tr.stats.pop("mseed", None)  # drop the original encoding so ours is used
    try:
        out.write(str(path), format=fmt, encoding=encoding)
    except Exception as exc:
        path.unlink(missing_ok=True)
        log.warning("%s: could not write (%s; retry as %s also failed: %s); skipped",
                    path.name, first, encoding, exc)
        return False
    log.warning("%s: compressed encoding failed (%s); written uncompressed as %s instead",
                path.name, str(first).strip().splitlines()[0], encoding)
    return True


def _download(cfg, client, channels, windows) -> int:
    """Request (c0, c1) windows for every station and write one file per channel.

    ``windows`` is a list used for every station, or a function (net, sta) -> list.
    """
    written = skipped = no_data = failed = unwritable = 0
    for (net, sta), chans in sorted(channels.items()):
        for c0, c1 in (windows(net, sta) if callable(windows) else windows):
            bulk = []
            for (loc, cha), (e0, e1) in sorted(chans.items()):
                t1, t2 = max(c0, e0), min(c1, e1)
                if t1 >= t2:
                    continue
                if _outfile(cfg, net, sta, loc, cha, c0, c1).exists():
                    skipped += 1
                    continue
                bulk.append((net, sta, loc or "--", cha, t1, t2))
            if not bulk:
                continue

            log.info("%s.%s  %s -> %s  (%d channels)", net, sta, c0, c1, len(bulk))
            try:
                st = _get_waveforms(client, bulk)
            except Exception as exc:
                log.error("%s.%s %s: request failed: %s", net, sta, c0, exc)
                failed += 1
                continue
            if not st:
                log.info("%s.%s %s: no data", net, sta, c0)
                no_data += 1
                continue

            for trace_id in sorted({tr.id for tr in st}):
                n, s, l, c = trace_id.split(".")
                path = _outfile(cfg, n, s, l, c, c0, c1)
                path.parent.mkdir(parents=True, exist_ok=True)
                if _write_trace(st.select(id=trace_id), path, cfg.format):
                    written += 1
                else:
                    unwritable += 1

    log.info(
        "Done: %d files written, %d already present, %d requests with no data, %d failed, "
        "%d files could not be written",
        written, skipped, no_data, failed, unwritable,
    )
    return 1 if failed or unwritable else 0


def fetch_waveforms(cfg) -> int:
    prepared = _prepare(cfg)
    if prepared is None:
        return 0
    client, channels, _ = prepared
    windows = list(time_chunks(cfg.starttime, cfg.endtime, cfg.chunk))
    return _download(cfg, client, channels, windows)
