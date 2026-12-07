# Experiment notes

## Evaluation procedure

The 2023 development comparison uses an episode-grouped 80/20 split with random seed 42. It is exploratory because its results were inspected repeatedly. The chronological comparison trains on 2021 and validates on 2022. No preprocessing is fitted on validation or test data.

The selected candidate is the balanced random forest with circular month/hour features. It uses 200 trees, maximum depth 12, minimum leaf size 10, and random seed 42. Month and hour are replaced by sine/cosine pairs with periods 12 and 24. Event type and state are one-hot encoded. Other settings are unchanged from the ordinary-time forest.

The circular forest achieved validation average precision 0.2541 versus 0.2280 for ordinary time. A fixed grid of seven cutoffs (0.20 through 0.80 in steps of 0.10) selected 0.70 by highest 2022 macro-F1. Exact ties use higher recall, then a lower cutoff. The ordinary-time forest's comparison cutoff is 0.60. Logistic regression and the dummy use 0.50. This optimizes a class-level metric, not a measured public-warning cost.

These choices were recorded before loading 2024. The already-fitted 2021 models were retained without refitting. The test partition excludes episodes appearing in any development year; no overlaps were found. Unknown labels are reported separately and excluded from supervised metrics.

## Findings

On 2024, circular-time forest at 0.70 has precision 0.3559, recall 0.2172, macro-F1 0.6206, and average precision 0.2169. It detects 537 high-impact events, misses 1,935, and raises 972 false alarms. Ordinary-time forest at 0.60 has macro-F1 0.6394, precision 0.2945, and recall 0.3386. Logistic regression has average precision 0.2187 and recall 0.6125, with 12,168 false alarms.

The circular candidate's validation advantage did not translate into higher test macro-F1. Logistic regression also slightly exceeds its test average precision. Different cutoffs contribute to the precision/recall comparison, so those changes cannot be attributed to time encoding alone. The selected candidate stays the candidate selected before testing; the test is not a new tuning set.

The selected model misses all labeled high-impact thunderstorm-wind, flash-flood, and hail records at cutoff 0.70. Most false alarms are tornado records (958 of 972). These are major limitations, not evidence that the model is ready for warnings.

Missing outcomes may bias the labeled sample. Inputs are coarse and use historical recorded event types and times, whose real-time availability has not been validated. Weighted-model scores are not calibrated probabilities. This is retrospective classification, not an operational forecast. The agent, FEMA joins, radar, and satellite components from the proposal were not implemented.
