# Historical forecast gust pilot

We completed a small forecast-matching experiment using NOAA HRRR wind gusts.
We sampled 250 labeled thunderstorm-wind events from each of 2021 and 2022
without balancing high and low outcomes. The 2021 sample is for training and
the 2022 sample is for development validation.

495 of 500 events matched: all 250 training records and 245 validation records.
Three records failed the original-file publication timestamp check and two
were missing the requested Zarr forecast. These five were all low-impact
2022 records. The final validation set has only five high-impact events.
Training has 11 high-impact events. No storm episodes overlap across the split.

Each match includes a source forecast run, valid time, original GRIB upload
time, prediction cutoff, nearest-grid distance, and Zarr chunk URL and hash.
The cutoff is six hours before the reported event. Only forecast files whose
original archive timestamp precedes the cutoff are accepted. The repackaged
Zarr file need not have existed at that time. These checks support the use of
historical forecast information, but are not a full dissemination audit.

## Model comparison

All models below use the same matched training and validation records.
Both preprocessing and model fitting use training records only. The forests
use the same settings as the earlier baseline: 200 trees, depth 12, minimum
10 samples per leaf, balanced class weights, and random seed 42. The
classification cutoff is fixed at 0.5; it is not tuned on this small sample.

| Model | Average precision | High-impact precision | High-impact recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 0.0204 | 0.00% | 0.00% | 0.495 |
| State/time | 0.0402 | 1.82% | 20.00% | 0.449 |
| State/time + county | 0.0213 | 0.00% | 0.00% | 0.448 |
| State/time + county + gust | 0.0243 | 0.00% | 0.00% | 0.473 |

Average precision summarizes ranking performance across cutoffs. The
high-impact prevalence baseline is 0.0204. Adding gusts to the county model
changes average precision from 0.0213 to 0.0243, but both models miss all five
high-impact validation events at the 0.5 cutoff. The simpler state/time model
has average precision 0.0402 and detects one of the five high-impact events,
with 54 false alarms. This pilot does not demonstrate a useful improvement
from forecast gusts. With only five positive validation cases, the scores
are unstable and should not replace the earlier full-data results.

## What this establishes

The data join, timing checks, model comparison, prediction exports, and plot
now run from Python files without Colab. The pilot shows that archived
forecast gusts can be matched to these records. It does not establish a
reliable live prediction system. Event location and time are supplied by
historical reports; a real forecast system would not know those exactly.

A larger natural-prevalence sample and additional years are needed before
judging predictive value. Future weather features should use the same timing
checks. Rain and temperature are not yet included. No current-weather UI or
language-model brief has been built. No fresh held-out test was evaluated.
The older all-event experiment remains unchanged.

## Reproduction and download limits

See ../../src/wind/README.md for commands and source documentation. The first
larger download was stopped when requests were throttled. The completed pilot
was rerun with two workers, a global two-request-per-second limit, and bounded
backoff. It has no remaining rate-limit failures. Raw forecast chunks and
incomplete checkpoints are stored only in the ignored local weather cache.

Sources:
- NOAA Storm Events format: https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf
- NOAA HRRR archive: https://registry.opendata.aws/noaa-hrrr-pds/
- University of Utah Zarr guide: https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html
