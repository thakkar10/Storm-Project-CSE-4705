# Larger wind-impact experiment

We expanded the natural-prevalence sample from 250 to 1,000 labeled
thunderstorm-wind events per year. The sample uses the same deterministic
hash ordering as the pilot. We trained on 2021 and used 2022 for development
validation. No separate test period was evaluated in this experiment.

## Data and matching

Of 2,000 requested records, 1,995 matched forecasts passed the checks:
1,000 training records with 35 high-impact events and 995 validation records
with 24 high-impact events. Five low-impact 2022 records were excluded because
the original forecast-file timestamp did not establish availability before
the prediction cutoff. There were no remaining rate-limit failures. Missing
outcomes were excluded before sampling, using the earlier impact-label rule.

We reused 590 verified cached matches and processed the remaining events
using the original NOAA HRRR GRIB inventory and byte ranges. The GRIB decoder
checked the surface gust parameter, m/s units, model reference time, forecast
valid time, grid, and original file timestamp. Ten independently decoded
records exactly matched the earlier Zarr values and grid distances. GRIB
values were rounded to the same float16 precision as the Zarr pilot.

The prediction cutoff is six hours before the reported event. Model
initialization is at least two hours before that cutoff, and the forecast
valid time is the whole hour preceding the event. NOAA local standard times
were converted using the recorded fixed UTC offset. Grid points must be
within 2.2 km in the model projection. S3 timestamps support archive
availability checks, but do not provide a full dissemination audit.

## Comparison at a fixed cutoff of 0.5

All variants use the same matched records. Preprocessing is fitted using
training data only. Forest settings remain fixed at 200 trees, maximum depth
12, minimum leaf size 10, balanced class weights, and seed 42.

| Model | Average precision | High-impact precision | High-impact recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 0.0241 | 0.00% | 0.00% | 0.494 |
| State/time | 0.0419 | 4.05% | 25.00% | 0.491 |
| State/time + county | 0.0841 | 6.49% | 20.83% | 0.525 |
| State/time + county + gust | 0.0571 | 9.09% | 20.83% | 0.545 |

The county-context forest had the highest observed average precision, 0.0841.
Adding forecast gusts reduced average precision to 0.0571. At the fixed 0.5
cutoff, gusts reduced false alarms from 72 to 50 while both models detected
5 of the 24 high-impact events. The different metrics describe different
tradeoffs, so the higher precision at one cutoff does not establish better
ranking across cutoffs.

We used 500 paired bootstrap resamples of storm episodes to check uncertainty.
The 95% percentile interval for the gust-minus-county average-precision
difference was -0.0687 to 0.0146. It includes zero. These development results
do not establish a clear gain from gusts. The intervals are exploratory,
conditional on this sample, and are not adjusted for model selection.

## Selected candidate and saved model

Before examining the larger sample's scores, we recorded the rule in
larger_sample_plan.json and committed it to GitHub. We selected the forest
with the highest validation average precision, then selected its cutoff by
macro-F1 over 0.05 to 0.95 in steps of 0.05. Ties use higher recall then a
lower cutoff. This selected the state/time plus county-context forest at
cutoff 0.55. The selected candidate does not use forecast gusts.

At that selected cutoff, validation precision is 9.09%, recall is 12.50%, and
macro-F1 is 0.5394. It detects 3 high-impact events, misses 21, and produces
30 false alarms. This is weak performance and is not suitable for operational
warnings. It is a research candidate whose limitations must be reported.

We exported the candidate to a local joblib bundle after fitting only the
2021 records. Its predictions reproduced every recorded validation score
within 1e-12. The saved model loaded and produced a prediction from the
fictional JSON scenario. The bundle records the cutoff, dataset hash,
training-ID hash, and software version. Code and commands are in
../../src/wind/README.md; the model bundle can be regenerated locally.

## What remains

The larger development comparison and saved-model workflow are complete.
A separate test period is still required before calling the wind-model
evaluation complete. The already examined 2024 results cannot be described
as a fresh test of this extension. We should keep the chosen features,
settings, and cutoff fixed during that test and report the outcome even
if performance is poor.

This classifier assumes a thunderstorm-wind event will occur at the supplied
location and time. It does not forecast storm occurrence. County population
and housing are 2019 context totals rather than exact exposed people or
buildings. Unknown outcomes and reporting differences can bias the sample.
The scores are not calibrated risk probabilities. Rainfall, temperature,
a live weather interface, and a sourced language-model brief are outside
this completed experiment. The original all-event results remain separate.

Sources and reproduction:
- NOAA Storm Events format: https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf
- NOAA HRRR archive: https://registry.opendata.aws/noaa-hrrr-pds/
- ecCodes Python reference: https://sites.ecmwf.int/docs/eccodes/namespaceec_codes.html
- Run instructions: ../../src/wind/README.md
