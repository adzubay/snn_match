# snn_match

Siamese-network (SNN) waveform similarity for earthquake catalogues.

Finding repeating or near-repeating earthquakes usually means cross-correlating a new event's
waveform with every past event recorded at a station. `snn_match` trains a 1-D CNN encoder
that maps a 3-component P-wave window to a short vector instead, so that events with highly
correlated waveforms at a station get nearby vectors. A new event can then be compared with a
station's whole catalogue by vector distance.

The repository contains:

- a command-line pipeline that downloads stations, catalogues and event waveforms, computes
  the cross-correlation (cc) of every event pair at each station, and builds a triplet dataset
  for training (`snn_match/`, run with `snn-match <command> config.yml`);
- the training and evaluation notebook, `train_siamese_torch.ipynb` (PyTorch);
- an older TensorFlow version of the notebook, kept for reference only in `legacy/`.

## Repository layout

```
snn_match/                 Python package: CLI commands, dataset builder, training/evaluation helpers
  cli.py                   entry points (`snn-match -h` lists every command)
  training.py              framework-free loading, leakage checks, retrieval metrics and plots
  training_torch.py        PyTorch cropping, augmentation, training loop, embedding and checkpoint I/O
  legacy_tf.py             TensorFlow helpers used only by the legacy notebook
train_siamese_torch.ipynb  training notebook (current approach)
legacy/                    train_siamese_tensorflow.ipynb: older TensorFlow approach, superseded
config.yml                 example config (every key is commented)
```

## Install

eqcorrscan needs FFTW and is easiest to install from conda-forge first. eqcorrscan 0.5.2 does not
work with obspy 1.5, so obspy is pinned below 1.5. obspy 1.4 still imports `pkg_resources`, so
keep setuptools below 81:

```bash
conda create -n snn_match -c conda-forge python=3.12 eqcorrscan=0.5.2 "obspy<1.5" "setuptools<81"
conda activate snn_match
pip install -e ".[notebook]"        # the package, PyTorch, and JupyterLab for the notebook
python -m ipykernel install --user --name snn_match --display-name "Python (snn_match)"
```

PyTorch is installed from PyPI. For a CUDA build, install `torch` first following
<https://pytorch.org/get-started/locally/>. On a Mac the notebook uses Apple's Metal (MPS)
backend automatically.

The legacy TensorFlow notebook needs `pip install -e ".[tensorflow]"`. Use a separate
environment or kernel for it: importing PyTorch and TensorFlow in the same process can crash on
macOS.

## Workflow

Every command takes one YAML config file. `config.yml` documents every key; copy it and set the
region, time window, stations and output directory. `snn-match -h` lists the commands, and
`snn-match <command> -h` describes one in detail. `fetch-sta config.yml` and
`snn-match fetch-sta config.yml` are the same.

A typical run, from metadata to a training dataset:

```bash
fetch-sta       config.yml   # station metadata -> StationXML
fetch-cat       config.yml   # event catalogue with picks -> QuakeML + CSV
filter-cat      config.yml   # keep only picks at stations in the StationXML
fetch-wf-events config.yml   # 3-component P-wave snippet per event and station
calculate-cc    config.yml   # cc of every event pair at each station -> <outdir>/cc/cc_matrix.h5
create-dataset  config.yml   # training triplets + dev/test pairs -> `dataset` (HDF5)
```

`fetch-wf-events` reads the QuakeML named by `catalog`. After `filter-cat`, point `catalog` at
the filtered file. Use `cut-wf` instead of `fetch-wf-events` to cut the snippets from local
continuous data downloaded with `fetch-wf`.

The report commands are optional, but useful for checking each step: `report-sta`, `report-cat`,
`report-wf` and `report-cc`. Their output goes to `<outdir>/reports/`.

Then train a model with the notebook, as described in the next section.

## Training a model with the notebook

`train_siamese_torch.ipynb` trains the encoder on a `create-dataset` file, evaluates it on
held-out events, and saves it. It works on one station or many: with several stations, one
shared encoder is trained, but every triplet and every evaluation ranking stays within a single
station.

### 1. Open the notebook

Start Jupyter from the repository root (the notebook's paths are relative to it) and choose the
`Python (snn_match)` kernel:

```bash
jupyter lab train_siamese_torch.ipynb
```

### 2. Set the configuration cell

The third cell holds every setting. Each one is commented in place. The ones to check first:

| Setting | Meaning |
|---|---|
| `DATASET_PATH` | the HDF5 file written by `create-dataset` |
| `STATIONS` | `None` for every station in the file, or a list such as `["CI.CLC", "CI.SRT"]` |
| `CHECKPOINT` | where the trained encoder is saved (`.pt`, plus a `.json` of metadata) |
| `LOAD_ENCODER` | `None` to train, or a saved `.pt` to evaluate it without training |
| `MAX_TRIPLETS_PER_STATION` | caps each station's training triplets, so busy stations don't dominate |
| `REDRAW_TRIPLETS` | draw a fresh capped set of triplets every epoch |
| `EMB_DIM`, `POOL`, `RESIDUAL` | encoder size and architecture (see the *Architecture* section) |
| `TRIPLET_MODE`, `MARGIN`, `GRADED_MARGIN_SCALE` | fixed or cc-graded triplet margin |
| `AUGMENT`, `MAX_SHIFT_S`, `WEIGHT_DECAY` | augmentation, random-crop shift and regularisation |
| `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE` | training schedule (early stopping usually ends sooner) |
| `DEVICE` | `None` to pick MPS, CUDA or CPU automatically, or e.g. `"cpu"` |
| `REF_POOL`, `KS`, `EVAL_*`, `MIN_K` | evaluation settings (see *Evaluating on dev events*) |
| `SEED` | fixes the monitor split, triplet draws and initialisation |

### 3. Run the cells in order

1. **Confirm the stations**: loads the dataset and runs `check_no_leakage`. This asserts that no
   dev/test event appears in a training triplet and that no triplet or query mixes stations.
2. **Look at the data**: plots training triplets and the cc distributions of the selected set.
3. **Architecture**: builds the encoder. The default is a 1-D CNN with four conv blocks, time
   pooling (`POOL`), dense layers and an L2-normalised `EMB_DIM`-dimensional output.
4. **Training**: splits off a monitor set (by positive pair) for early stopping and
   learning-rate decay, trains with the triplet loss, plots the training curves, and saves the
   encoder to `CHECKPOINT`. It also saves the untrained network's encodings as a baseline.
5. **Evaluating on dev events**: ranks each dev window's same-station references by embedding
   distance and compares the ranking with the cc ranking. It reports NDCG@k, recall, Spearman,
   AUC and median best rank for the trained CNN, the untrained CNN, the raw waveform and a
   random ranking, overall and per station. Use these scores to compare settings.
6. **Diagnostics** (optional): distance-vs-cc plots per station, per-query tables and nearest
   neighbours, single-query recall and distance histograms, a pick-error tolerance test, and
   a browser for the held-out queries.
7. **Final test (run once)**: the same scores on the test events, which are a time split
   (`test_after`) by default. Run it only after you have settled on a model. Choosing settings
   by test scores makes them an optimistic estimate.

### 4. Reuse a trained encoder

Set `LOAD_ENCODER` to a saved `.pt` file and run the notebook again: training is skipped and
the saved training curves are plotted. The encoder's `.json` records its stations, dataset,
settings and training events. On loading, the notebook stops if the input shape differs. It
warns if the encoder was trained on events that are dev/test events in the current dataset.

Training time depends on the triplet cap and the hardware. Each epoch prints its wall time, so
the first epochs give an estimate.

## Command reference

### Download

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
wildcards `*`, `?` and `[...]`. Use `--` for an empty location code (e.g. `CI.PAS.--.HHZ`,
`CI.PAS.*.HH[EN]`, `CI.PAS.*.*` for the whole station). It lists the matching channels (all
epochs of each) and asks for confirmation. The previous file is copied to `<name>_prev.xml` next
to it, overwriting any earlier copy, before the edited inventory is written. Stations left with
no channels, and networks left with no stations, are dropped. In a channel-less
(`level: station`) inventory, only `NET.STA.*.*` patterns match.

`fetch-cat` uses the lat/lon box, `starttime`/`endtime` and `minmag`/`maxmag`. With
`include_picks: true` it requests picks (`includearrivals`), which `fetch-wf-events` needs. The
request is sent in chunks of `cat_chunk` days (default 30), and any chunk that times out is split
in half and retried. SCEDC supports picks, but the USGS event service does not return them.

`fetch-wf` reads stations from the local StationXML if it exists (else queries the station
service), splits `starttime`–`endtime` into `chunk`-second requests, and skips files already
present.

`fetch-wf-events` reads a QuakeML `catalog` and cuts `[P - pre_pick, P + post_pick]` at each
station. Each request is padded by `edge_pad` s. In memory the data are demeaned, detrended,
tapered over the padding only, bandpassed (`freqmin`-`freqmax`) and resampled to `sr` if needed,
then cut to the exact window. `waveforms/processing.json` records the settings. The P time is the
event's P pick at that station in the QuakeML; stations without one are skipped. Requests are
batched per event and run in parallel within EarthScope's limits. An index of every snippet is
written to `<outdir>/event_waveforms.csv`.

Requests to EarthScope (`client: IRIS`) send your EarthScope token if you have run `es login`, so
they count against your account quota. Set `earthscope_auth: true` to require it, or `false` to
never send it.

### Reports

```bash
report-sta     config.yml   # station map + station_codes.txt -> <outdir>/reports/
report-cat     config.yml   # event map + magnitude vs. time -> <outdir>/reports/catalog_report.png
                            # + S-P times per station -> sp_times.png / sp_times.csv
report-wf      config.yml   # waveform availability per channel -> availability.png / availability.csv
report-cc      config.yml   # cc distribution + high/low examples -> <outdir>/reports/cc_*.png
```

`report-cat` reads `catalog` (QuakeML or CSV; default `<outdir>/catalog.csv`, else
`catalog.xml`). For a QuakeML catalog with picks it also computes S-P (earliest S minus earliest
P pick) for each event at each station. It plots them per station and against hypocentral
distance, with a Vp/Vs 1.73 reference line and a fitted line, so bad picks stand out.

`report-wf` reads the headers of every `format` file under `wfdir/NET/STA/` (default
`<outdir>/waveforms`; files directly in `wfdir`, such as event snippets, are skipped). It draws
one row per channel over `starttime`-`endtime` (default: the data's own span), labelled with its
% coverage. If the StationXML exists and both times are set, channels it lists that have no data
at all still get an empty row. Those channels are filtered by `net`/`sta`/`loc`/`chan` and the
lat/lon box.

`report-cc` writes an all-station overview (`reports/cc_distribution.png`, a combined histogram,
`reports/cc_summary.txt` and `reports/cc_stations.csv`). It also writes a report per station in
`reports/cc/<NET.STA>/`: the distribution, cc against hypocentre separation, and the 4 highest-
and 4 lowest-correlation event pairs.

### Cross-correlation and datasets

```bash
calculate-cc      config.yml   # cc of every event pair at each station -> <outdir>/cc/cc_matrix.h5
create-dataset    config.yml   # triplets + dev/test pairs -> `dataset` (HDF5)
assess-validation <dataset.h5> <min_pos_cc> (--cc_thresh T | --k K ...)   # usable dev/test queries
```

`calculate-cc` correlates every pair of events at a station with eqcorrscan's
`cross_chan_correlation`. The value is the normalised correlation of Z, N/1 and E/2 at the best
lag within ±`cc_max_shift` s, averaged over the channels. Events are only ever correlated with
other events at the same station.

`create-dataset` builds the siamese-network dataset:

- **Triplets**: at each station, training triplets combine an anchor, a positive
  (cc >= `pos_cc`) and a negative (cc < `neg_cc` with both of them). Both orderings of each
  positive pair are used, each with up to `neg_per_pos` negatives. `neg_cc_bin` (with
  `graded_cc_floor`) balances the negatives over cc bins instead of drawing them uniformly.
- **Stations**: a dataset can hold many stations. Every triplet and every dev/test pair stays
  within one station.
- **Splits**: the split is per event, so an earthquake is held out at every station that
  recorded it. Events are held out in two groups:
  - **dev** (`val_fraction` of the events with a positive pair) is for comparing settings;
  - **test** (every event from `test_after` on, or a random `test_fraction`) is scored once at
    the end.

  Each held-out window that has a positive partner becomes a query. It gets labelled pairs with
  all its high-cc partners (label 1) and `neg_per_pos` low-cc ones (label 0). Its cc with every
  other window at its station is stored too (`all_pairs`, `all_cc`), for ranking metrics.
- **Storage**: every window is stored once in `X`, and triplets are only indices into it. See
  `create-dataset -h` for the full HDF5 layout.

```python
import h5py
with h5py.File("output/dataset.h5") as f:
    X = f["X"]                          # [n_windows, npts, 3], peak-normalised
    a, p, n = f["train/triplets"][0]    # window indices
    anchor, positive, negative = X[a], X[p], X[n]
    q, r = f["dev/pairs"][0]; same = f["dev/label"][0]  # held-out dev query vs reference
```

`assess-validation` counts, for a dataset's dev (or test) queries, how many usable high-cc
references each one has. It helps choose the notebook's `MIN_K` and `EVAL_CC_NOISE_THRESH`
filters. Run `assess-validation -h` for its options.

## Legacy TensorFlow notebook

`legacy/train_siamese_tensorflow.ipynb` is the project's first training approach, written in
TensorFlow/Keras. It has been superseded by `train_siamese_torch.ipynb` and is kept for
reference only. It is not maintained and lacks the newer architecture, training and evaluation
options. To run it, install the `tensorflow` extra and start Jupyter from `legacy/`, since its
paths are relative to that folder.
