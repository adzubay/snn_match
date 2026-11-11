"""Command-line entry points: ``snn-match`` plus one command per task (fetch-*)."""

import argparse
import importlib
import logging
import shutil
import sys
import textwrap

from .config import ConfigError, load_config
from .utils import setup_logging

log = logging.getLogger(__name__)


def _run(prog: str, description: str, target: str, argv=None, epilog: str = None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=description, epilog=epilog,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="path to a YAML config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    try:
        cfg = load_config(args.config)
        # Import lazily so --help and config errors stay fast.
        module_name, func_name = target.split(":")
        module = importlib.import_module(f".{module_name}", __package__)
        return getattr(module, func_name)(cfg)
    except ConfigError as exc:
        print(f"{prog}: config error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"\n{prog}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        log.error("%s", exc, exc_info=args.verbose)
        return 1


# name -> (one-line description, "module:function"). Order is the order shown by ``snn-match -h``.
COMMANDS = {
    "fetch-sta": ("Download station metadata described by a YAML config.",
                  "stations:fetch_stations"),
    "fetch-sta-rand": ("Download metadata for N random stations among those the YAML config "
                       "selects (prompts for N).",
                       "stations:fetch_random_stations"),
    "fetch-wf": ("Download waveform data described by a YAML config.",
                 "waveforms:fetch_waveforms"),
    "fetch-wf-events": ("Download a 3-component snippet around the P arrival of every QuakeML "
                        "catalog event at every station (pre_pick / post_pick seconds).",
                        "events:fetch_event_waveforms"),
    "calculate-cc": ("Cross-correlate the fetch-wf-events snippets of every pair of events at "
                     "each station (eqcorrscan, 3-component) and save the values.",
                     "cc:calculate_cc"),
    "report-cc": ("Plot the distribution of calculate-cc correlations and the waveforms of the "
                  "highest- and lowest-correlation event pairs.",
                  "reports:report_cc"),
    "create-dataset": ("Build an HDF5 triplet dataset (anchor, high-cc positive, low-cc negative) "
                       "for a siamese network, each window stored once, with held-out "
                       "validation events.",
                       "dataset:create_dataset"),
}

FETCH_WF_EVENTS_EPILOG = """\
catalog   `catalog` must be QuakeML. Each event's preferred origin (else its first)
          is used; events outside starttime/endtime (if set) are skipped.
stations  From the StationXML (`staxml`, default <outdir>/stations.xml; queried if
          absent), matching net/sta and the lat/lon box, and active at the origin
          time. With `dist_cut` (km), farther event-station pairs are skipped.
P time    The event's earliest P pick (phase hint P, Pg, Pn, Pb) at that station in
          the QuakeML. Stations without one are skipped for that event, and events
          without any P picks are skipped.
channels  One 3-component set per station: Z plus N/E or 1/2 with the same location
          and band/instrument code (e.g. 00.HH), matching loc/chan and active at the
          P time; the highest sample rate wins. Snippets missing a component are
          not written.
window    [P - pre_pick, P + post_pick] seconds, requested with `edge_pad` extra
          seconds at each end (default 3/freqmin, at least 2 s).
processing  In memory, before writing: merge (gaps -> not written); check that the
          three components share one sample rate (a mismatch with the StationXML is
          logged); demean; linear detrend; Hann taper over the padding only, so the
          window is untouched; zero-phase 4-pole bandpass freqmin-freqmax; resample
          to `sr` (default 100 Hz) if needed; cut to exactly the window
          (round((pre_pick + post_pick) * sr) + 1 float32 samples).
          <outdir>/waveforms/processing.json records the settings, and a run with
          different settings (or a directory of older raw snippets) is refused.
speed     One bulk request per event for up to 50 stations, `jobs` requests in
          parallel (default 4; capped at 5 for EarthScope, its concurrent-connection
          limit), request starts spaced >= 0.15 s apart, and all threads back off
          when the server answers 429 (too many requests).
output    <outdir>/waveforms/<event_id>_<NET>.<STA>.<ext>, one file with the three
          traces, event_id taken from the QuakeML resource id. Existing files are
          skipped, so an interrupted run can be restarted. <outdir>/event_waveforms.csv
          indexes every snippet (event, station, distance, P pick time, window,
          file).

required config keys: catalog, pre_pick, post_pick, freqmin, freqmax
"""

CALCULATE_CC_EPILOG = """\
input     <outdir>/event_waveforms.csv and the snippets it lists (from fetch-wf-events).
          Every pair of events with a snippet at the same station is correlated once.
data      The snippets as processed by fetch-wf-events (band, rate and window from
          waveforms/processing.json); nothing more is done to them.
window    [P - cc_pre, P + cc_post] (defaults: pre_pick - cc_max_shift and
          post_pick - cc_max_shift, i.e. the whole snippet) of the second event is
          slid across the first event's window +- `cc_max_shift` s (default 0.5).
value     eqcorrscan cross_chan_correlation: the normalised correlation of each
          channel (Z, N/1, E/2 matched by code) at the best lag, averaged over the
          channels. One lag for all channels, or one per channel with
          `cc_individual_shifts: true`. Range -1 to 1.
speed     eqcorrscan's FFTW correlation, one call per event against all later
          events at the station, on `jobs` threads (default min(4, CPUs)).
output    <outdir>/cc/cc_values.csv: station, event_1, event_2 (event_1 earlier),
          cc, shift_s (median lag over channels) and shifts_s (per channel E;N;Z, with
          cc_individual_shifts). Moving event 2's trace by shift_s lines it up with
          event 1's. <outdir>/cc/cc_params.json records the settings. Both are
          overwritten on each run.

required: processed snippets (fetch-wf-events) and their index
"""

REPORT_CC_EPILOG = """\
input     <outdir>/cc/ from calculate-cc and <outdir>/event_waveforms.csv.
output    <outdir>/reports/
            cc_distribution.png   histogram of all pair correlations (median, 90th
                                  and 99th percentiles), per-station box plots, and
                                  cc vs. hypocentre separation
            cc_examples_high.png  the 4 highest-cc pairs (distinct event pairs)
            cc_examples_low.png   the 4 lowest-cc pairs (distinct event pairs)
          Example pairs are re-processed with the settings in cc_params.json, cut to
          the correlation window, normalised, and overlaid (event 2 moved by its lag)
          on Z, N/1 and E/2.
"""

CREATE_DATASET_EPILOG = """\
input     <outdir>/cc/cc_values.csv (calculate-cc), <outdir>/event_waveforms.csv and
          the processed snippets.
split     Events with at least one pair cc >= `pos_cc` (default 0.8) at any station
          are candidates; `val_fraction` (default 0.2) of them, drawn with `seed`, are
          held out. Every window of a held-out event is left out of training.
train     At each station, every pair of training events with cc >= pos_cc gives two
          orderings (anchor, positive) and (positive, anchor). Each ordering gets up
          to `neg_per_pos` (default 10) negatives: training events at the same station
          whose cc with both the anchor and the positive is < `neg_cc` (default 0.5).
          Triplets are shuffled.
val       Each held-out window with at least one cc >= pos_cc partner at its station
          is a query. It is paired with all those partners (label 1; partners may be
          training windows) and with up to neg_per_pos partners with cc < neg_cc
          (label 0). Encode both windows of a pair and compare their distance.
storage   Each event-station window is stored once in X; triplets and pairs only
          hold indices into it, however many triplets use a window.
output    `dataset` (default <outdir>/dataset.h5), overwritten:
            X                  float32 [n_windows, npts, 3]  (Z, N/1, E/2), each window
                               divided by its peak |amplitude|
            windows/           station, event_id, split (train|val), p_time (epoch
                               s), scale (that peak), magnitude, ev_latitude,
                               ev_longitude, ev_depth_km, dist_km
            train/triplets     int32 [n, 3] anchor, positive, negative window indices
            train/cc_ap, cc_an cc of anchor-positive and anchor-negative
            val/pairs          int32 [m, 2] query, reference window indices
            val/cc, val/label  cc and 1 (cc >= pos_cc) / 0 (cc < neg_cc)
            val/ref_is_val     whether the reference is also a held-out window
          attrs: sr, pre_pick, post_pick, pos_cc, neg_cc, neg_per_pos, val_fraction,
          seed, val_events and the processing and cc settings (JSON).
"""

EPILOGS = {"fetch-wf-events": FETCH_WF_EVENTS_EPILOG, "calculate-cc": CALCULATE_CC_EPILOG,
           "report-cc": REPORT_CC_EPILOG, "create-dataset": CREATE_DATASET_EPILOG}


def _command(name: str, argv=None) -> int:
    description, target = COMMANDS[name]
    return _run(name, description, target, argv, epilog=EPILOGS.get(name))


def main(argv=None) -> int:
    """``snn-match -h`` lists every command; ``snn-match <command> config.yml`` runs one."""
    argv = sys.argv[1:] if argv is None else list(argv)
    width = max(map(len, COMMANDS)) + 2
    cols = max(60, min(shutil.get_terminal_size().columns, 100))
    listing = "\n".join(
        textwrap.fill(d, cols, initial_indent=f"  {n:<{width}}", subsequent_indent=" " * (width + 2))
        for n, (d, _) in COMMANDS.items()
    )
    usage = (
        "usage: snn-match <command> config.yml [-v]\n\n"
        "Seismic data download and cross-correlation tools for the SNN similarity project.\n\n"
        f"commands:\n{listing}\n\n"
        "Each command is also installed on its own (e.g. `fetch-sta config.yml`).\n"
        "Run `snn-match <command> -h` for that command's options."
    )
    if not argv or argv[0] in ("-h", "--help"):
        print(usage)
        return 0 if argv else 2
    name = argv[0].replace("_", "-")
    if name not in COMMANDS:
        print(f"snn-match: unknown command {argv[0]!r}\n\n{usage}", file=sys.stderr)
        return 2
    return _command(name, argv[1:])


def fetch_sta(argv=None) -> int:
    return _command("fetch-sta", argv)


def fetch_sta_rand(argv=None) -> int:
    return _command("fetch-sta-rand", argv)


def fetch_wf(argv=None) -> int:
    return _command("fetch-wf", argv)


def fetch_wf_events(argv=None) -> int:
    return _command("fetch-wf-events", argv)


def calculate_cc(argv=None) -> int:
    return _command("calculate-cc", argv)


def report_cc(argv=None) -> int:
    return _command("report-cc", argv)


def create_dataset(argv=None) -> int:
    return _command("create-dataset", argv)
