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
    "remove-sta": ("Interactively remove channels (NET.STA.LOC.CHA, wildcards allowed) from the "
                   "StationXML; the old file is kept as <name>_prev.xml.",
                   "stations:remove_stations"),
    "fetch-cat": ("Download an event catalog described by a YAML config (QuakeML + CSV; "
                  "picks with include_picks: true), in cat_chunk-day requests.",
                  "catalog:fetch_catalog"),
    "filter-cat": ("Write a copy of the QuakeML catalog with only the picks (and their arrivals, "
                   "amplitudes and station magnitudes) from stations in the StationXML.",
                   "catalog:filter_catalog"),
    "fetch-wf": ("Download waveform data described by a YAML config.",
                 "waveforms:fetch_waveforms"),
    "fetch-wf-events": ("Download a 3-component snippet around the P arrival of every QuakeML "
                        "catalog event at every station (pre_pick / post_pick seconds).",
                        "events:fetch_event_waveforms"),
    "cut-wf": ("Like fetch-wf-events, but cut the P snippets from local continuous waveforms "
               "(e.g. day files from fetch-wf) instead of downloading them.",
               "cut:cut_event_waveforms"),
    "report-sta": ("Map the downloaded stations and list their codes.",
                   "reports:report_stations"),
    "report-cat": ("Map the downloaded events and plot magnitude vs. time; with a QuakeML catalog "
                   "with picks, also S-P times per station and vs. distance.",
                   "reports:report_catalog"),
    "report-wf": ("Plot data availability of the continuous waveforms under wfdir (one row per "
                  "channel, with % coverage) and write it as a CSV.",
                  "reports:report_waveforms"),
    "calculate-cc": ("Cross-correlate the fetch-wf-events snippets of every pair of events at "
                     "each station (3-component, eqcorrscan-equivalent) and save them as one "
                     "matrix per station.",
                     "cc:calculate_cc"),
    "report-cc": ("Plot the distribution of calculate-cc correlations and the waveforms of the "
                  "highest- and lowest-correlation event pairs.",
                  "reports:report_cc"),
    "create-dataset": ("Build an HDF5 triplet dataset (anchor, high-cc positive, low-cc negative) "
                       "for a siamese network, each window stored once, with held-out "
                       "validation events.",
                       "dataset:create_dataset"),
}

# Commands with their own arguments instead of a config file: name -> (description, "module:function"),
# where the function takes argv and parses it itself.
ARG_COMMANDS = {
    "assess-validation": ("Usable pairings of a dataset's validation queries: histogram by the "
                          "number of references with cc >= --cc_thresh, or (--k) usable queries "
                          "vs. cc threshold (args: dataset min_pos_cc --cc_thresh T | --k K).",
                          "validation:run"),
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
          limit; 2 for SCEDC, whose connection pool is shared by all users), request
          starts spaced >= 0.15 s apart, and all threads pause together (30 s, 60 s,
          ... up to 2 min, 6 attempts) when the server is busy: HTTP 429, 503, or
          SCEDC's "STP clients exceeded". Requests that still fail are logged; re-run
          to fill them in (existing files are skipped).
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
value     Same as eqcorrscan's cross_chan_correlation: the normalised correlation
          of each channel (matched by location + channel code) at the best lag,
          averaged over the shared channels. One lag for all channels, or one per
          channel with `cc_individual_shifts: true`. Range -1 to 1; NaN if the two
          snippets share no channel.
speed     One matrix product per lag for a block of events against all later
          events at the station (numpy BLAS, all cores); a 7,000-event station
          (24M pairs) takes about 20 s.
output    <outdir>/cc/cc_matrix.h5, one group per station (NET.STA):
            event_id[N]  usable snippets in origin-time order
            cc[N, N]     float16; cc[i, j] for i < j (upper triangle), lower
                         triangle and diagonal 0 (snn_match.cc.load_cc fills in
                         the symmetric matrix)
            shift[N, N]  lag in samples (shifts[N, N, C] per channel with
                         cc_individual_shifts); moving event j by shift / sr s
                         lines it up with event i (i earlier)
          <outdir>/cc/cc_params.json records the settings. Both are overwritten on
          each run.

required: processed snippets (fetch-wf-events) and their index
"""

REPORT_CC_EPILOG = """\
input     <outdir>/cc/ from calculate-cc and <outdir>/event_waveforms.csv.
output    <outdir>/reports/
            cc_distribution.png   overview: histogram of all pair correlations
                                  (median, 90th and 99th percentiles), per-station
                                  box plots and cc vs. hypocentre separation
                                  (both on 50,000 random pairs per station)
            cc_distribution_combined.png  one histogram of every cc value at every
                                  station, with mean, median and the pos_cc line
            cc_distribution_combined_log.png  the same with a log count axis
            cc_summary.txt        all stations: # of unique events (and of those with a
                                  cc >= pos_cc partner), # of cc computations, # of
                                  snippets, mean / median cc, # of cc >= pos_cc
            cc_stations.csv       one row per station: pairs, events, median,
                                  90th percentile and max cc, pairs >= 0.8 / 0.9
            cc/<NET.STA>/         one report per station (pairs are always within
                                  one station):
              cc_distribution.png   that station's histogram and cc vs. separation
              cc_examples_high.png  its 4 highest-cc pairs
              cc_examples_low.png   its 4 lowest-cc pairs
          Example pairs are re-processed with the settings in cc_params.json, cut to
          the correlation window, normalised, and overlaid (event 2 moved by its lag)
          on Z, N/1 and E/2.
"""

CREATE_DATASET_EPILOG = """\
input     <outdir>/cc/cc_matrix.h5 (calculate-cc), <outdir>/event_waveforms.csv and
          the processed snippets.
split     Three groups of events; every window of an event is in its event's group.
            test   every event at or after `test_after` (a time split), else
                   `test_fraction` (default 0) of the events with a pair cc >= `pos_cc`
                   (default 0.8), at random. Score it once, at the end.
            dev    `val_fraction` (default 0.2) of the events with such a pair, drawn
                   from those not in test. Use it to compare settings.
            train  the rest.
          Draws use `seed`. Events whose windows overlap in time stay together.
          The split is per event, so an earthquake is in the same group at every
          station that recorded it.
train     At each station, every pair of training events with cc >= pos_cc gives two
          orderings (anchor, positive) and (positive, anchor). Each ordering gets up
          to `neg_per_pos` (default 10) negatives: training events at the same station
          whose cc with both the anchor and the positive is < `neg_cc` (default 0.5),
          drawn at random; with `neg_cc_bin` (e.g. 0.1) the draw is spread evenly over
          cc(anchor, negative) bins that wide below neg_cc (a bin short of candidates
          passes its share to the others), so hard negatives just below neg_cc are as
          common as easy ones near cc 0. `graded_cc_floor` (e.g. 0.3, with neg_cc_bin)
          puts every cc below it into a single bin: noise-level negatives together get
          one bin's share and the bins from the floor up to neg_cc the rest.
          Triplets never mix stations (checked before writing). Triplets are shuffled.
dev/test  Each dev (or test) window with at least one cc >= pos_cc partner at its
          station is a query. It is paired with all those partners (label 1; partners may be
          training windows) and with up to neg_per_pos partners with cc < neg_cc
          (balanced over cc bins too with `neg_cc_bin`)
          (label 0). Encode both windows of a pair and compare their distance.
storage   Each event-station window with correlations is stored once in X (also
          those in no triplet, so the reference catalogue is complete); triplets and
          pairs only hold indices into it, however many triplets use a window.
output    `dataset` (default <outdir>/dataset.h5), overwritten:
            X                  float32 [n_windows, npts, 3]  (Z, N/1, E/2), each window
                               divided by its peak |amplitude|
            windows/           station, event_id, split (train|dev|test), p_time (epoch
                               s), scale (that peak), magnitude, ev_latitude,
                               ev_longitude, ev_depth_km, dist_km
            train/triplets     int32 [n, 3] anchor, positive, negative window indices
            train/cc_ap, cc_an cc of anchor-positive and anchor-negative
            dev/, test/        per held-out group:
              pairs            int32 [m, 2] query, reference window indices
              cc, label        cc and 1 (cc >= pos_cc) / 0 (cc < neg_cc)
              ref_split        the reference's group (train, dev or test)
              all_pairs,       each query vs. every other window at its station
                all_cc         with its cc (for ranking metrics)
          attrs: sr, pre_pick, post_pick, pos_cc, neg_cc, neg_per_pos, neg_cc_bin, graded_cc_floor, val_fraction,
          test_fraction, test_after, seed, dev_events, test_events and the processing
          and cc settings (JSON).
"""

FILTER_CAT_EPILOG = """\
input     `catalog` (QuakeML) and the StationXML (`staxml`, default
          <outdir>/stations.xml). A station is kept if its NET.STA is in the
          StationXML (any location or channel).
removed   Picks from other stations, and what refers to them: origin arrivals of
          removed picks, amplitudes and station magnitudes of other stations (or of
          removed picks/amplitudes), and magnitude contributions of removed station
          magnitudes. Events, origins and magnitudes are kept, including events left
          with no picks (the log counts them).
output    <catalog>_filt.xml next to the input (overwritten; the input is left
          unchanged). Point `catalog` at it for fetch-wf-events.

required config keys: catalog
"""

CUT_WF_EPILOG = """\
Same events, stations, channels, window, processing and output as fetch-wf-events
(see `fetch-wf-events -h`), but the data come from local files, so nothing is
downloaded and no data-centre limits apply.

input     Continuous files under `wfdir` (default <outdir>/waveforms) in NET/STA/
          subdirectories, e.g. the day files written by fetch-wf
          (NET.STA.LOC.CHA__start__end.mseed). Other names work too; their time
          spans are read from the file headers. Files directly in `wfdir` (snippets,
          processing.json) are ignored. The StationXML must exist locally.
cutting   Events are handled in time order, so each file is read once and kept while
          needed (up to 24 files in memory). A window that crosses a file boundary is
          joined from both files. The window is padded by `edge_pad` as in
          fetch-wf-events, so the padding must be covered by the data too.
output    <outdir>/waveforms/<event_id>_<NET>.<STA>.<ext> and <outdir>/event_waveforms.csv,
          identical in form to fetch-wf-events (the two can fill the same directory).
          Existing snippets are skipped.

required config keys: catalog, pre_pick, post_pick, freqmin, freqmax
"""

EPILOGS = {"cut-wf": CUT_WF_EPILOG, "filter-cat": FILTER_CAT_EPILOG, "fetch-wf-events": FETCH_WF_EVENTS_EPILOG, "calculate-cc": CALCULATE_CC_EPILOG,
           "report-cc": REPORT_CC_EPILOG, "create-dataset": CREATE_DATASET_EPILOG}


def _command(name: str, argv=None) -> int:
    if name in ARG_COMMANDS:
        module_name, func_name = ARG_COMMANDS[name][1].split(":")
        module = importlib.import_module(f".{module_name}", __package__)
        return getattr(module, func_name)(argv)
    description, target = COMMANDS[name]
    return _run(name, description, target, argv, epilog=EPILOGS.get(name))


def main(argv=None) -> int:
    """``snn-match -h`` lists every command; ``snn-match <command> config.yml`` runs one."""
    argv = sys.argv[1:] if argv is None else list(argv)
    all_commands = {**COMMANDS, **ARG_COMMANDS}
    width = max(map(len, all_commands)) + 2
    cols = max(60, min(shutil.get_terminal_size().columns, 100))
    listing = "\n".join(
        textwrap.fill(d, cols, initial_indent=f"  {n:<{width}}", subsequent_indent=" " * (width + 2))
        for n, (d, _) in all_commands.items()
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
    if name not in all_commands:
        print(f"snn-match: unknown command {argv[0]!r}\n\n{usage}", file=sys.stderr)
        return 2
    return _command(name, argv[1:])


def fetch_sta(argv=None) -> int:
    return _command("fetch-sta", argv)


def fetch_sta_rand(argv=None) -> int:
    return _command("fetch-sta-rand", argv)


def remove_sta(argv=None) -> int:
    return _command("remove-sta", argv)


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


def fetch_cat(argv=None) -> int:
    return _command("fetch-cat", argv)


def report_sta(argv=None) -> int:
    return _command("report-sta", argv)


def report_cat(argv=None) -> int:
    return _command("report-cat", argv)


def report_wf(argv=None) -> int:
    return _command("report-wf", argv)


def filter_cat(argv=None) -> int:
    return _command("filter-cat", argv)


def cut_wf(argv=None) -> int:
    return _command("cut-wf", argv)


def assess_validation(argv=None) -> int:
    return _command("assess-validation", argv)
