# Wind-impact development

Run from the repository root, using Python 3.11 or newer:

```bash
python -m pip install -r requirements.txt
python src/wind/audit_wind_data.py
python src/wind/join_county_context.py
python src/wind/compare_county_features.py
```

No Colab runtime is required. Paths default to this project's data/raw and
results/wind folders regardless of the current working directory. Set
STORM_DATA_DIR or WIND_RESULTS_DIR to override them. The audit verifies the
recorded NOAA revisions and downloads missing 2021–2023 files. The county
join downloads Census tables on its first run and caches the combined table.

The first script audits three wind-event types and selects county-based
Thunderstorm Wind records, where county identifiers and coordinates are
usable. It retains unknown labels for auditing. The second joins 2019
population and housing estimates released in 2020. County totals are context,
not the population actually exposed along a storm path. Unmatched identifiers
remain missing rather than being guessed.

The third script trains on labeled 2021 records and compares a majority
baseline and two random forests on the same labeled 2022 records. The forests
use state and circular month/hour; one also uses log population and housing.
Preprocessing fits on training records only. The 0.5 cutoff is fixed for this
comparison. Results are development validation, not a fresh held-out test.
All years previously examined, including 2024, must be disclosed as such in
later evaluation.

Reported gusts, damage, casualties, and narratives are excluded as inputs.
These county-only models exclude forecast weather. The pilot below adds
forecast wind gusts. Rainfall and temperature are not yet included. This classifier estimates impact
conditional on a reported thunderstorm-wind event; it does not forecast whether
a storm will occur. No live weather or language-model brief is implemented.

Generated files are in results/wind. The scripts do not modify the original
all-event results or push changes to GitHub.

## Historical forecast pilot

```bash
python src/wind/match_forecast_gusts.py --per-year 250 --workers 2
python src/wind/compare_county_features.py --forecast-file results/wind/forecast_pilot_250_per_year.csv
```

The pilot selects labeled 2021 and 2022 CONUS records in deterministic hash
order, without balancing outcomes. It matches HRRR surface GUST from the
University of Utah Zarr archive. A prediction cutoff is set six hours before
the reported event. The model initialization is rounded down from two hours
before that cutoff. NOAA timestamps are interpreted using their recorded
fixed standard-time offset, not daylight-saving time. Forecast valid time is
the whole hour preceding event time, and actual forecast-period and valid-time
coordinates are checked. Gust units are m/s. The nearest HRRR grid point must
be within 2.2 km in the model projection.

The original NOAA GRIB object's S3 Last-Modified must fall between model
initialization and prediction cutoff. This supports availability of that
forecast before cutoff. The Zarr copy may have been created later; its own
availability at the original cutoff is not assumed. File URLs, timestamps,
chunk hashes, errors, and match coverage are saved. S3 metadata is not a full
historical dissemination log. Missing or late forecasts are never replaced
with observations or reanalysis. Failed matches remain in the coverage report
and are excluded from all model variants equally.

The experiment is conditional on a storm occurring at the reported location
and time. Those future event details would not be known perfectly during a
live forecast. This is an impact-classification experiment, not an operational
six-hour warning service. The sample is too small for strong claims about rare
high-impact events. No parameters or thresholds are tuned on this comparison.

Downloads are cached under data/weather_cache. Keep this cache locally; do
not commit large raw chunks to GitHub. The matching CSV and JSON configuration
are the reproducible record of this pilot. Re-running the same sample reuses
cached responses. Increasing --per-year keeps previous samples nested.

Source documentation:
- NOAA Storm Events format: https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf
- HRRR archive: https://registry.opendata.aws/noaa-hrrr-pds/
- Zarr loading guide: https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html
- Zarr format: https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_HowToDownload.html

To run all preparation and comparison steps with one command:

```bash
python src/wind/run_wind_pipeline.py --per-year 250 --workers 2
```

The runner reuses a completed pilot CSV when present. Add --refresh-forecasts
to download or recheck forecast sources. This avoids repeat downloads when
retraining from the exported features.

The completed 250-per-year pilot and its preliminary scores are summarized
in [results/wind/pilot_findings.md](../../results/wind/pilot_findings.md).
Requests are limited to two per second with bounded backoff; avoid running
multiple download processes simultaneously. An initial larger download was
stopped after throttling. Its incomplete checkpoints are kept only in the
ignored local weather cache, not as evaluation results.

## Larger forecast sample

```bash
python src/wind/match_grib_gusts.py --per-year 1000 --workers 2
python src/wind/compare_county_features.py --forecast-file results/wind/grib_forecast_1000_per_year.csv
python src/wind/analyze_forecast_validation.py --forecast-file results/wind/grib_forecast_1000_per_year.csv
```

The expanded downloader uses NOAA's GRIB message inventory and HTTP byte
ranges to retrieve only the surface gust field. It checks the encoded model
reference time, valid time, parameter, units, grid, and original GRIB response
Last-Modified. Ten independently decoded events exactly matched the earlier
Zarr gusts and projected grid distances. GRIB gusts are rounded to float16 to
match the pilot's storage precision. The larger sample reuses compatible,
verified cached matches and saves provenance for both extraction methods.
Only one downloader should run at a time. The global rate limit remains two
requests per second with bounded retry backoff. Rerunning resumes successful
matches; failed matches are retried. A sample is complete only when the full
joined CSV and coverage table are written.

Before inspecting the larger sample's scores, the selection rule was fixed:
choose the random forest with the highest 2022 average precision, then choose
its cutoff by macro-F1 on a 0.05 to 0.95 grid. Ties use higher recall then
lower cutoff. These are validation choices, not test results. The analysis
also compares all variants at the fixed 0.5 cutoff and exports paired
EPISODE_ID bootstrap intervals for average precision and differences. These
intervals describe validation uncertainty and do not correct for model
selection. See the 2025 evaluation below for performance on a separate year.


## Saved-model research demo

After running the comparison and validation analysis, export the selected
candidate and run the fictional example scenario:

```bash
python src/wind/export_wind_model.py fit --forecast-file results/wind/grib_forecast_1000_per_year.csv --output models/wind/selected_candidate.joblib
python src/wind/export_wind_model.py predict --model models/wind/selected_candidate.joblib --input examples/wind_scenario.json
```

The export script refits only the 2021 training records and checks that every
2022 validation score exactly reproduces the recorded scores within 1e-12.
Feature preparation is shared with the comparison script. Exporting does
not train on validation data. The bundle records the selected cutoff, source
hash, training-ID hash, and scikit-learn version. It is a validation-selected
candidate until a separate test evaluation is completed.

The JSON example is fictional, not a live weather request. Month and hour
are local standard time at the assumed event, county totals are 2019 Census
values, and gusts must be historical/model-consistent forecasts in m/s. The
output identifies whether the selected model uses forecast gusts. Its score
is uncalibrated and must not be presented as an actual probability of harm.
Saved .joblib bundles are kept locally and can be recreated from the checked-in
code and dataset. No language-model API is involved.

## Gust area and time summaries

```bash
python src/wind/compare_gust_windows.py
python src/wind/verify_gust_windows.py
python src/wind/compare_window_logistic.py
```

These commands use the checked-in feature CSV, so they can run without downloading forecasts. Run the forest comparison before the verifier. It creates the local checksum snapshot that the verifier reads. To rebuild the feature CSV from the archive, run `python src/wind/build_gust_windows.py`.

This follow-up uses only the existing 2021/2022 development sample. It compares
county context alone, the original point gust, a 10-km disk maximum at the
original valid hour, a nearest-point maximum across three hourly forecast
valid times, and a disk maximum across those same times. The valid times are
one hour before, at, and one hour after the original anchor hour. These are
three hourly samples, not a continuous maximum over every moment in time.
The location and approximate storm time remain retrospective assumptions.

All values come from the same forecast initialization used originally. All
three original GRIB objects must have archive timestamps before the original
prediction cutoff. Every run's actual time-coordinate array is checked; every
original point value must exactly reproduce the previous independent match.
The fixed HRRR grid and float16 surface-GUST chunk layout are verified against
an actual archive schema and the documented archive format. Nearby chunks
are loaded when a disk crosses a chunk boundary. Missing or late files cause
the entire record to be excluded from every comparison equally.

No radius, window size, or classifier hyperparameter search is performed.
The comparison uses the same fixed forest settings and a common 0.55 cutoff;
average precision is the primary ranking comparison. Cutoff tradeoffs and
paired episode-bootstrap intervals are exploratory development analysis.
New development bundles have separate names. The original saved models and
2025 test artifacts are fingerprinted and must remain unchanged. No revised
model is evaluated on 2025, which has already been examined.

Outputs are in results/wind/window_experiment. Downloads resume from cached
responses and successful record checkpoints, with one process and a global
two-request-per-second limit. Large raw weather chunks stay out of GitHub.


## Completed separate 2025 evaluation

The frozen county-context candidate was evaluated on all eligible labeled
2025 CONUS thunderstorm-wind records. The cutoff stayed 0.55 and the model
was not refitted. The test plan records prior proposal-level exposure to
2025 data and the difference between the full eligible test cohort and the
forecast-matched development cohort. Results are in results/wind/test_2025.
The test detected 16 of 311 high-impact events among 16,021 labeled records,
with 644 false alarms. This is weak performance, not operational validation.

To reproduce the recorded result after cloning the repository:

```bash
python src/wind/export_wind_model.py fit --forecast-file results/wind/grib_forecast_1000_per_year.csv --output models/wind/selected_candidate.joblib
python data/download_test_2025.py
python src/wind/evaluate_2025.py --reproduce
```

The initial test used the exact saved model hash recorded in its pre-scoring
plan. Reproduction checks every event score and metric against the published
outputs, allowing regenerated bundle bytes to differ across software/platform
serialization. It does not tune the model or cutoff. The original test script
also saved an annotated evaluated_candidate.joblib bundle with unchanged
predictions; the original selected_candidate.joblib remains unchanged.

The subsequent diagnostic and window experiments are follow-up development.
They must not reuse 2025 as a fresh blind test for modified models.
