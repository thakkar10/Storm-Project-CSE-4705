# Separate 2025 wind-model evaluation

The selected county-context random forest was tested at its fixed 0.55
cutoff without retraining. The plan was committed before scoring. Model and
county-table hashes, the NOAA revision, and the test rules are recorded in
this directory. The candidate uses state, circular month/hour, and log county
population/housing. It does not use forecast gusts.

The NOAA revision contains 73,505 total events, including 21,931 county-based
thunderstorm-wind records. The fixed CONUS coordinate filter leaves 21,855
records. Of those, 5,834 have unknown impact labels and remain excluded from
supervised evaluation. The final test has 16,021 labeled events, including
311 high-impact cases (1.94%). All twelve months are represented. All test
records have population data, three lack housing totals, and 14 have a state
category absent from the small training sample. The existing fitted
preprocessing handles those values; it is not refitted on test data.

| Model | Average precision | High-impact precision | High-impact recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Always low impact | 0.0194 | 0.00% | 0.00% | 0.4951 |
| Frozen county-context forest | 0.0259 | 2.42% | 5.14% | 0.5014 |

The forest detects 16 high-impact events, misses 295, and produces 644 false
alarms. It correctly classifies 15,066 low-impact events. Performance is weak
and does not support operational warnings. The low recall and precision
should be presented prominently, rather than relying on accuracy in this
strongly imbalanced dataset.

Five hundred episode-bootstrap resamples give 95% percentile intervals of
0.0181–0.0436 for average precision and 0.0250–0.0783 for high-impact recall.
These describe variation across resampled test episodes, not uncertainty
from retraining the model or a guarantee of future performance.

This is a full eligible 2025 cohort. It is not restricted by weather-archive
availability, because the selected candidate has no weather input. The 2021
training and 2022 validation cohorts were smaller forecast-matched samples.
The test plan acknowledges that 2025 appeared in proposal-level exploration
of other event types. This is a separate temporal evaluation of the frozen
wind candidate, not a wholly unseen dataset throughout the entire project.
There is no overlap in event IDs or storm episodes with the development
cohort.

The original saved model stayed byte-for-byte unchanged. An annotated
saved-model copy reproduced every test score. A separate reproduction run
also reproduced all recorded event scores and metrics. No threshold or model
parameter was changed using these outcomes.

The completed test applies to this candidate. Later diagnostics and gust
window experiments are follow-up development and must not describe 2025 as
a fresh test for modified models. The model assumes the location and timing
of a reported thunderstorm-wind event; it does not predict storm occurrence.
Missing outcomes, reporting differences, old county context, and sparse
storm-specific information limit the result.

Reproduction commands are in src/wind/README.md. The exact data source is
recorded in data/test_2025_manifest.json. Original all-event 2024 experiments
remain separate.
