"""YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import yaml
from obspy import UTCDateTime

LEVELS = ("network", "station", "channel", "response")


class ConfigError(ValueError):
    """Raised for a missing, malformed or inconsistent config file."""


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------
# Plain YAML 1.1 is hostile to SEED codes: the Norwegian network "NO" becomes
# False, a location code of 00 becomes the integer 0, and timestamps become
# datetime objects. We therefore drop the bool/int/float/timestamp implicit
# resolvers so every scalar stays a string, and convert explicitly below.
_DROP_TAGS = {
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
}


class _StringLoader(yaml.SafeLoader):
    pass


_StringLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in _DROP_TAGS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------
def _str(value, name: str) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        raise ConfigError(f"'{name}' must be a single value")
    value = str(value).strip()
    return value or None


def _float(value, name: str) -> Optional[float]:
    value = _str(value, name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        raise ConfigError(f"'{name}' must be a number, got {value!r}") from None


def _time(value, name: str) -> Optional[UTCDateTime]:
    value = _str(value, name)
    if value is None:
        return None
    try:
        return UTCDateTime(value)
    except Exception:
        raise ConfigError(f"'{name}' is not a valid time: {value!r}") from None


_BOOLISH = {"yes": "true", "on": "true", "1": "true", "no": "false", "off": "false", "0": "false"}


def _codes(value, name: str) -> List[str]:
    """Normalise a net/sta/chan/loc entry to a list of upper-case patterns.

    Accepts a string ("IU,II"), a list (["IU", "II"]) or nothing (-> "*").
    For ``loc``, an empty string means "empty location code" and becomes "--".
    """
    if value is None:
        return ["*"]
    items = value if isinstance(value, list) else str(value).split(",")
    out = []
    for item in items:
        item = "" if item is None else str(item).strip().upper()
        if item == "" and name == "loc":
            item = "--"
        if item:
            out.append(item)
    return out or ["*"]


# ---------------------------------------------------------------------------
# Config object
# ---------------------------------------------------------------------------
@dataclass
class Config:
    client: str = "IRIS"
    minlat: Optional[float] = None
    maxlat: Optional[float] = None
    minlon: Optional[float] = None
    maxlon: Optional[float] = None
    starttime: Optional[UTCDateTime] = None
    endtime: Optional[UTCDateTime] = None
    staxml: Optional[str] = None
    net: List[str] = field(default_factory=lambda: ["*"])
    sta: List[str] = field(default_factory=lambda: ["*"])
    chan: List[str] = field(default_factory=lambda: ["*"])
    loc: List[str] = field(default_factory=lambda: ["*"])
    level: str = "channel"
    minmag: Optional[float] = None
    maxmag: Optional[float] = None
    include_picks: bool = False       # fetch-cat: request picks/arrivals (includearrivals)
    cat_chunk: float = 30.0           # fetch-cat: days per event request (halved on timeout)
    outdir: str = "."
    format: str = "MSEED"
    wfdir: Optional[str] = None       # continuous waveforms read by cut-wf (default <outdir>/waveforms)
    chunk: int = 86400  # seconds per waveform request window
    earthscope_auth: str = "auto"  # send EarthScope bearer token: auto, true or false
    # --- fetch-wf-events ---------------------------------------------------
    catalog: Optional[str] = None     # QuakeML event catalog
    pre_pick: Optional[float] = None  # seconds of data before the P arrival
    post_pick: Optional[float] = None  # seconds of data after the P arrival
    dist_cut: Optional[float] = None  # max event-station distance (km); default no limit
    jobs: Optional[int] = None        # parallel requests / correlation threads (default 4)
    # --- calculate-cc / report-cc ------------------------------------------
    freqmin: Optional[float] = None   # fetch-wf-events bandpass corners (Hz)
    freqmax: Optional[float] = None
    sr: float = 100.0                 # fetch-wf-events output sample rate (Hz)
    edge_pad: Optional[float] = None  # s fetched beyond each window end for taper/filter (default 3/freqmin, >= 2)
    cc_pre: Optional[float] = None    # correlation window start, s before P (default pre_pick - cc_max_shift)
    cc_post: Optional[float] = None   # correlation window end, s after P (default post_pick - cc_max_shift)
    cc_max_shift: float = 0.5         # max lag (s) either way
    cc_individual_shifts: bool = False  # let each channel shift on its own (else one shift for all)
    # --- create-dataset ----------------------------------------------------
    dataset: Optional[str] = None     # output HDF5 (default <outdir>/dataset.h5)
    pos_cc: float = 0.8               # anchor-positive pairs: cc >= pos_cc
    neg_cc: float = 0.5               # negatives: cc < neg_cc with both anchor and positive
    neg_per_pos: int = 10             # negatives drawn per (anchor, positive) ordering
    neg_cc_bin: Optional[float] = None  # balance negatives over cc bins this wide below neg_cc (None = uniform)
    graded_cc_floor: Optional[float] = None  # with neg_cc_bin: all cc below this form one bin
    val_fraction: float = 0.2         # dev: fraction of events (with a positive pair) held out
    test_fraction: float = 0.0        # test: fraction of events with a positive pair, at random
    test_after: Optional[UTCDateTime] = None  # test: every event at/after this time (overrides test_fraction)
    seed: Optional[int] = None        # random seed for the split and negatives (default random)

    # -- helpers used by the fetchers ---------------------------------------
    def box(self) -> dict:
        """Lat/lon bounds as FDSN keyword arguments (only those set)."""
        pairs = {
            "minlatitude": self.minlat,
            "maxlatitude": self.maxlat,
            "minlongitude": self.minlon,
            "maxlongitude": self.maxlon,
        }
        return {k: v for k, v in pairs.items() if v is not None}

    def selectors(self) -> dict:
        """net/sta/loc/chan as comma-joined FDSN keyword arguments."""
        return {
            "network": ",".join(self.net),
            "station": ",".join(self.sta),
            "location": ",".join(self.loc),
            "channel": ",".join(self.chan),
        }

    def time_kwargs(self) -> dict:
        out = {}
        if self.starttime is not None:
            out["starttime"] = self.starttime
        if self.endtime is not None:
            out["endtime"] = self.endtime
        return out

    def require(self, *names: str) -> None:
        missing = [n for n in names if getattr(self, n) is None]
        if missing:
            raise ConfigError("missing required option(s): " + ", ".join(missing))

    def validate(self) -> None:
        for name, lo, hi in (
            ("minlat", -90, 90),
            ("maxlat", -90, 90),
            ("minlon", -180, 180),
            ("maxlon", -180, 180),
        ):
            v = getattr(self, name)
            if v is not None and not lo <= v <= hi:
                raise ConfigError(f"'{name}' must be between {lo} and {hi}")
        for lo_name, hi_name in (("minlat", "maxlat"), ("minlon", "maxlon"), ("minmag", "maxmag")):
            lo_v, hi_v = getattr(self, lo_name), getattr(self, hi_name)
            if lo_v is not None and hi_v is not None and lo_v > hi_v:
                raise ConfigError(f"'{lo_name}' must not exceed '{hi_name}'")
        if self.starttime and self.endtime and self.starttime >= self.endtime:
            raise ConfigError("'starttime' must be before 'endtime'")
        if self.level not in LEVELS:
            raise ConfigError(f"'level' must be one of {', '.join(LEVELS)}")
        if self.cat_chunk <= 0:
            raise ConfigError("'cat_chunk' must be a positive number of days")
        if self.chunk <= 0:
            raise ConfigError("'chunk' must be a positive number of seconds")
        if self.earthscope_auth not in ("auto", "true", "false"):
            raise ConfigError("'earthscope_auth' must be auto, true or false")
        if self.pre_pick is not None and self.pre_pick < 0:
            raise ConfigError("'pre_pick' must not be negative")
        for name in ("post_pick", "dist_cut"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise ConfigError(f"'{name}' must be positive")
        for name in ("freqmin", "freqmax", "sr", "edge_pad"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise ConfigError(f"'{name}' must be positive")
        if self.freqmin is not None and self.freqmax is not None and self.freqmin >= self.freqmax:
            raise ConfigError("'freqmin' must be below 'freqmax'")
        for name in ("cc_pre", "cc_max_shift"):
            v = getattr(self, name)
            if v is not None and v < 0:
                raise ConfigError(f"'{name}' must not be negative")
        if not -1 <= self.neg_cc < self.pos_cc <= 1:
            raise ConfigError("need -1 <= neg_cc < pos_cc <= 1")
        if self.neg_per_pos < 1:
            raise ConfigError("'neg_per_pos' must be at least 1")
        if self.neg_cc_bin is not None and not 0 < self.neg_cc_bin <= 2:
            raise ConfigError("'neg_cc_bin' must be in (0, 2] (a cc bin width, e.g. 0.1)")
        if self.graded_cc_floor is not None and not -1 < self.graded_cc_floor < self.neg_cc:
            raise ConfigError("'graded_cc_floor' must be above -1 and below neg_cc")
        if not 0 <= self.val_fraction < 1:
            raise ConfigError("'val_fraction' must be in [0, 1)")
        if not 0 <= self.test_fraction < 1 or self.val_fraction + self.test_fraction >= 1:
            raise ConfigError("'test_fraction' must be in [0, 1) and val_fraction + "
                              "test_fraction below 1")
        if self.jobs is not None and self.jobs < 1:
            raise ConfigError("'jobs' must be a whole number of at least 1")


def load_config(path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.load(path.read_text(), Loader=_StringLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc

    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError("config file must contain a mapping of option: value")

    known = {f.name for f in fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(
            f"unknown option(s): {', '.join(unknown)} "
            f"(valid: {', '.join(sorted(known))})"
        )

    chunk = _float(raw.get("chunk"), "chunk")
    auth = (_str(raw.get("earthscope_auth"), "earthscope_auth") or "auto").lower()
    jobs = _float(raw.get("jobs"), "jobs")
    max_shift = _float(raw.get("cc_max_shift"), "cc_max_shift")
    picks = (_str(raw.get("include_picks"), "include_picks") or "false").lower()
    picks = _BOOLISH.get(picks, picks)
    if picks not in ("true", "false"):
        raise ConfigError("'include_picks' must be true or false")
    indiv = (_str(raw.get("cc_individual_shifts"), "cc_individual_shifts") or "false").lower()
    indiv = _BOOLISH.get(indiv, indiv)
    if indiv not in ("true", "false"):
        raise ConfigError("'cc_individual_shifts' must be true or false")
    ints = {}
    for name in ("jobs", "neg_per_pos", "seed"):
        v = _float(raw.get(name), name)
        if v is not None and v != int(v):
            raise ConfigError(f"'{name}' must be a whole number, got {v}")
        ints[name] = int(v) if v is not None else None

    def num(name, default):
        v = _float(raw.get(name), name)
        return default if v is None else v
    cfg = Config(
        client=_str(raw.get("client"), "client") or "IRIS",
        minlat=_float(raw.get("minlat"), "minlat"),
        maxlat=_float(raw.get("maxlat"), "maxlat"),
        minlon=_float(raw.get("minlon"), "minlon"),
        maxlon=_float(raw.get("maxlon"), "maxlon"),
        starttime=_time(raw.get("starttime"), "starttime"),
        endtime=_time(raw.get("endtime"), "endtime"),
        staxml=_str(raw.get("staxml"), "staxml"),
        net=_codes(raw.get("net"), "net"),
        sta=_codes(raw.get("sta"), "sta"),
        chan=_codes(raw.get("chan"), "chan"),
        loc=_codes(raw.get("loc"), "loc"),
        level=(_str(raw.get("level"), "level") or "channel").lower(),
        minmag=_float(raw.get("minmag"), "minmag"),
        maxmag=_float(raw.get("maxmag"), "maxmag"),
        include_picks=picks == "true",
        cat_chunk=num("cat_chunk", 30.0),
        outdir=_str(raw.get("outdir"), "outdir") or ".",
        format=(_str(raw.get("format"), "format") or "MSEED").upper(),
        wfdir=_str(raw.get("wfdir"), "wfdir"),
        chunk=int(chunk) if chunk is not None else 86400,
        earthscope_auth=_BOOLISH.get(auth, auth),
        catalog=_str(raw.get("catalog"), "catalog"),
        pre_pick=_float(raw.get("pre_pick"), "pre_pick"),
        post_pick=_float(raw.get("post_pick"), "post_pick"),
        dist_cut=_float(raw.get("dist_cut"), "dist_cut"),
        jobs=int(jobs) if jobs is not None else None,
        freqmin=_float(raw.get("freqmin"), "freqmin"),
        freqmax=_float(raw.get("freqmax"), "freqmax"),
        sr=num("sr", 100.0),
        edge_pad=_float(raw.get("edge_pad"), "edge_pad"),
        cc_pre=_float(raw.get("cc_pre"), "cc_pre"),
        cc_post=_float(raw.get("cc_post"), "cc_post"),
        cc_max_shift=max_shift if max_shift is not None else 0.5,
        cc_individual_shifts=indiv == "true",
        dataset=_str(raw.get("dataset"), "dataset"),
        pos_cc=num("pos_cc", 0.8),
        neg_cc=num("neg_cc", 0.5),
        neg_per_pos=ints["neg_per_pos"] if ints["neg_per_pos"] is not None else 10,
        neg_cc_bin=_float(raw.get("neg_cc_bin"), "neg_cc_bin"),
        graded_cc_floor=_float(raw.get("graded_cc_floor"), "graded_cc_floor"),
        val_fraction=num("val_fraction", 0.2),
        test_fraction=num("test_fraction", 0.0),
        test_after=_time(raw.get("test_after"), "test_after"),
        seed=ints["seed"],
    )
    cfg.validate()
    return cfg
