# snn_match
Tools for SNN similarity model project

## Install

```bash
pip install -e .
```

eqcorrscan needs FFTW and is easiest to install from conda-forge first. eqcorrscan 0.5.2 does not work
with obspy 1.5, so obspy is pinned below 1.5. obspy 1.4 still imports `pkg_resources`, so keep
setuptools below 81:

```bash
conda create -n snn_match -c conda-forge python=3.12 eqcorrscan=0.5.2 "obspy<1.5" "setuptools<81"
conda activate snn_match
pip install -e .
```

## Download

All commands take one YAML config (see `config.yml`). `snn-match -h` lists them; `fetch-sta config.yml`
and `snn-match fetch-sta config.yml` are the same.

```bash
fetch-sta      config.yml   # station metadata -> StationXML (`staxml`, default <outdir>/stations.xml)
fetch-sta-rand config.yml   # same, but only N random stations (prompts for N)
remove-sta     config.yml   # prompts for NET.STA.LOC.CHA codes and drops them from the StationXML
fetch-cat      config.yml   # event catalog -> <outdir>/catalog.xml (QuakeML) + catalog.csv
filter-cat     config.yml   # keep only picks from StationXML stations -> catalog_filt.xml
fetch-wf       config.yml   # waveforms -> <outdir>/waveforms/NET/STA/NET.STA.LOC.CHA__start__end.mseed
fetch-wf-events config.yml  # 3-component P snippets per event/station -> <outdir>/waveforms/<event>_<NET>.<STA>.mseed
cut-wf         config.yml   # same snippets, cut from local continuous files (e.g. fetch-wf day files)
```

`remove-sta` asks for one or more comma-separated `NET.STA.LOC.CHA` codes, which may use the
wildcards `*`, `?` and `[...]`; use `--` for an empty location code (e.g. `CI.PAS.--.HHZ`,
`CI.PAS.*.HH[EN]`, `CI.PAS.*.*` for the whole station). It lists the matching channels (all epochs
of each) and asks for confirmation. The previous file is copied to `<name>_prev.xml` next to it
(overwriting any earlier copy) before the edited inventory is written. Stations left with no
channels, and networks left with no stations, are dropped. In a channel-less (`level: station`)
inventory, only `NET.STA.*.*` patterns match.

## Reports

```bash
report-sta     config.yml   # station map + station_codes.txt -> <outdir>/reports/
report-cat     config.yml   # event map + magnitude vs. time -> <outdir>/reports/catalog_report.png
                            # + S-P times per station -> sp_times.png / sp_times.csv
report-wf      config.yml   # waveform availability per channel -> availability.png / availability.csv
```

`fetch-cat` uses the lat/lon box, `starttime`/`endtime` and `minmag`/`maxmag`. With `include_picks: true`
it requests picks (`includearrivals`), which `fetch-wf-events` needs. The request is sent in chunks of
`cat_chunk` days (default 30), and any chunk that times out is split in half and retried. SCEDC supports this, but the
USGS event service does not return picks. `report-cat` reads `catalog` (QuakeML or CSV; default
<outdir>/catalog.csv, else catalog.xml). For a QuakeML catalog with picks it also computes S-P (earliest S
minus earliest P pick) for each event at each station. It plots them per station and against hypocentral
distance, with a Vp/Vs 1.73 reference line and a fitted line, so bad picks stand out.

`report-wf` reads the headers of every `format` file under `wfdir/NET/STA/` (default <outdir>/waveforms; files
directly in `wfdir`, such as event snippets, are skipped) and draws one
row per channel over `starttime`-`endtime` (default: the data's own span), labelled with its % coverage. If
the StationXML exists and both times are set, channels it lists (filtered by `net`/`sta`/`loc`/`chan` and the
lat/lon box) that have no data at all still get an empty row.

## Cross-correlation

```bash
calculate-cc   config.yml   # cc of every event pair at each station -> <outdir>/cc/cc_matrix.h5
report-cc      config.yml   # distribution + high/low examples -> <outdir>/reports/cc_*.png
create-dataset config.yml   # triplets + validation pairs -> <outdir>/dataset.h5
```

`fetch-wf` reads stations from the local StationXML if it exists (else queries the station service),
splits `starttime`–`endtime` into `chunk`-second requests, and skips files already present.

Requests to EarthScope (`client: IRIS`) send your EarthScope token if you have run `es login`, so they
count against your account quota. Set `earthscope_auth: true` to require it, or `false` to never send it.

`fetch-wf-events` reads a QuakeML `catalog` and cuts `[P - pre_pick, P + post_pick]` at each station.
Each request is padded by `edge_pad` s. In memory the data are demeaned, detrended, tapered over the
padding only, bandpassed (`freqmin`-`freqmax`) and resampled to `sr` if needed, then cut to the exact
window. `waveforms/processing.json` records the settings. The P
time is the event's P pick at that station in the QuakeML; stations without one are skipped. Requests are batched per event and run in parallel within EarthScope's limits. An index
of every snippet is written to `<outdir>/event_waveforms.csv`. Run `fetch-wf-events -h` for details.

`calculate-cc` bandpasses each snippet (`freqmin`/`freqmax`) and correlates every pair of events at a
station with eqcorrscan's `cross_chan_correlation`. The value is the normalised correlation of Z, N/1 and
E/2 at the best lag within ±`cc_max_shift` s, averaged over the channels. Events are only ever
correlated with other events at the same station. `report-cc` writes an all-station overview
(`reports/cc_distribution.png`, `reports/cc_stations.csv`) and a report per station in
`reports/cc/<NET.STA>/`: the distribution, cc against hypocentre separation, and the 4 highest- and
4 lowest-correlation event pairs. Run `calculate-cc -h` and `report-cc -h` for details.

`create-dataset` builds a siamese-network dataset. At each station, training triplets combine an
anchor, a positive (cc >= `pos_cc`) and a negative (cc < `neg_cc` with both of them). Both orderings
of each positive pair are used, each with up to `neg_per_pos` negatives. A dataset can hold many
stations: every triplet and every dev/test pair stays within one station, and the split is per
event, so an earthquake is held out at every station that recorded it. Every window is stored once
in `X`, and triplets are only indices into it. Events are held out entirely in two groups. **dev**
(`val_fraction`) is for comparing settings. **test** is every event from `test_after` on (a time split),
or a random `test_fraction`, and is scored once at the end. Their windows form query pairs with high-cc
(label 1) and low-cc (label 0) partners, which can be training windows, so you can compare embedding
distances for unseen events. See `create-dataset -h`
for the HDF5 layout.

```python
import h5py
with h5py.File("output/dataset.h5") as f:
    X = f["X"]                          # [n_windows, npts, 3], peak-normalised
    a, p, n = f["train/triplets"][0]    # window indices
    anchor, positive, negative = X[a], X[p], X[n]
    q, r = f["dev/pairs"][0]; same = f["dev/label"][0]  # held-out dev query vs reference
```
