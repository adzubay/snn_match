"""cut-wf: like fetch-wf-events, but cuts the snippets from local continuous waveform files."""

import logging
import re
import time
from collections import OrderedDict
from pathlib import Path

from obspy import Stream, UTCDateTime, read, read_inventory

from .config import ConfigError
from .events import setup_snippets, write_index
from .preprocess import process_snippet
from .stations import staxml_path
from .waveforms import _write_trace

log = logging.getLogger(__name__)

# fetch-wf names: NET.STA.LOC.CHA__YYYYmmddTHHMMSS__YYYYmmddTHHMMSS.ext
_NAME = re.compile(r"^(?P<net>[^.]+)\.(?P<sta>[^.]+)\.(?P<loc>[^.]*)\.(?P<cha>[^._]+)"
                   r"__(?P<t0>\d{8}T\d{6})__(?P<t1>\d{8}T\d{6})\.")
CACHE_FILES = 24  # continuous files kept in memory (e.g. 8 days x 3 components)


def wf_root(cfg) -> Path:
    return Path(cfg.wfdir) if cfg.wfdir else Path(cfg.outdir) / "waveforms"


def index_files(root: Path) -> dict:
    """{(net, sta, loc, cha): [(start, end, path)]} for the continuous files under root/NET/STA/.

    Spans come from fetch-wf style names when possible, else from the file headers. Files
    directly in ``root`` (event snippets, processing.json) are ignored.
    """
    out, n_files, n_headers = {}, 0, 0
    for path in sorted(root.glob("*/*/*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        m = _NAME.match(path.name)
        if m:
            key = (m["net"], m["sta"], m["loc"], m["cha"])
            out.setdefault(key, []).append((UTCDateTime(m["t0"]), UTCDateTime(m["t1"]), path))
            n_files += 1
            continue
        try:
            st = read(str(path), headonly=True)
        except Exception:
            log.debug("%s: not a waveform file; ignored", path)
            continue
        n_files += 1
        n_headers += 1
        for tr in st:
            s = tr.stats
            out.setdefault((s.network, s.station, s.location, s.channel), []).append(
                (s.starttime, s.endtime, path))
    for spans in out.values():
        spans.sort(key=lambda x: x[0])
    log.info("Indexed %d continuous files (%d channels) under %s%s", n_files, len(out), root,
             f" ({n_headers} read from headers)" if n_headers else "")
    return out


class _FileCache:
    """Whole files read once and kept (least recently used dropped beyond ``size``)."""

    def __init__(self, size: int):
        self.size = size
        self._data = OrderedDict()
        self.reads = 0

    def get(self, path: Path) -> Stream:
        if path in self._data:
            self._data.move_to_end(path)
            return self._data[path]
        st = read(str(path))
        self.reads += 1
        self._data[path] = st
        if len(self._data) > self.size:
            self._data.popitem(last=False)
        return st


def _gather(files, cache, net, sta, loc, chans, t0, t1) -> Stream:
    """Traces of the requested channels overlapping [t0, t1], sliced to it (copies)."""
    out = Stream()
    for cha in chans:
        for f0, f1, path in files.get((net, sta, loc, cha), ()):
            if f1 < t0 or f0 > t1:
                continue
            for tr in cache.get(path).select(network=net, station=sta, location=loc,
                                             channel=cha):
                if tr.stats.endtime >= t0 and tr.stats.starttime <= t1:
                    out += tr.slice(t0, t1).copy()
    return out


def cut_event_waveforms(cfg) -> int:
    root = wf_root(cfg)
    if not root.is_dir():
        raise ConfigError(f"waveform directory not found: {root} (set `wfdir`)")
    sx = staxml_path(cfg)
    if not sx.is_file():
        raise ConfigError(f"StationXML not found: {sx} (cut-wf works offline; run fetch-sta "
                          f"first)")
    proc, wfdir, tasks, todo, present = setup_snippets(cfg, lambda: read_inventory(str(sx)))
    files = index_files(root)

    # Time order per station, so each continuous file is read once and reused while needed.
    todo.sort(key=lambda t: (t["net"], t["sta"], t["p_time"]))
    cache = _FileCache(CACHE_FILES)
    res = dict(written=0, no_data=0, incomplete=0, rejected=0, unwritable=0)
    t_start = time.monotonic()
    for i, t in enumerate(todo, 1):
        net, sta, loc_req, _, w0, w1 = t["bulk"][0]
        loc = "" if loc_req == "--" else loc_req
        st = _gather(files, cache, net, sta, loc, t["chans"], w0, w1)
        got = {tr.stats.channel for tr in st}
        if not st:
            res["no_data"] += 1
            log.debug("%s %s.%s: no local data for %s - %s", t["evid"], net, sta, w0, w1)
        elif got != set(t["chans"]):
            res["incomplete"] += 1
            log.debug("%s %s.%s: missing %s", t["evid"], net, sta,
                      ",".join(sorted(set(t["chans"]) - got)))
        else:
            processed, reason = process_snippet(st, t["p_time"], t["chans"], proc,
                                                expected_sr=t["native_sr"])
            if processed is None:
                res["rejected"] += 1
                log.debug("%s %s.%s: not written (%s)", t["evid"], net, sta, reason)
            elif _write_trace(processed, t["path"], cfg.format):
                res["written"] += 1
            else:
                res["unwritable"] += 1
        if i % 500 == 0 or i == len(todo):
            log.info("%d/%d snippets (%d written, %d files read, %.0f s)", i, len(todo),
                     res["written"], cache.reads, time.monotonic() - t_start)

    write_index(cfg, tasks)
    log.info("Done: %d written, %d already present, %d with no local data, %d missing a "
             "component, %d rejected in processing (gaps, window not covered; -v for reasons), "
             "%d could not be written", res["written"], present, res["no_data"],
             res["incomplete"], res["rejected"], res["unwritable"])
    if res["no_data"] and not res["written"] and not present:
        log.warning("No local data matched: check `wfdir` (%s/NET/STA/*), net/sta/chan/loc and "
                    "that the files cover the event times", root)
    return 1 if res["unwritable"] else 0
