# Why the wind model performs poorly

This diagnosis concerns the newer wind-only extension, not the original
all-event classifier. It follows the frozen 2025 test. No modified model
was evaluated on 2025 during this diagnosis.

## The current inputs leave many events indistinguishable

The selected forest uses state, circular month/hour, and county population
and housing totals. It does not use forecast gusts. In the 2025 test,
171 of 311 high-impact records share an identical input vector with at least
one low-impact record. These occur in 137 mixed-label feature groups.
A deterministic model with those same inputs must give identical scores to
such records. This does not prove a limit for all possible weather models;
it demonstrates missing distinguishing information in this feature set.

## Learned patterns do not carry into later years

| Evaluation | Average precision | ROC AUC | High-impact recall at 0.55 |
| --- | ---: | ---: | ---: |
| 2021 training fit | 0.3903 | 0.9557 | 57.14% |
| 2022 validation | 0.0841 | 0.6087 | 12.50% |
| 2025 frozen test | 0.0259 | 0.5179 | 5.14% |

The training row is a resubstitution score, not evidence of generalization.
The gap is consistent with overfitting and/or changes between time periods.
The 2025 ROC AUC is close to the chance value of 0.5. Median scores are
0.3265 for low-impact and 0.3316 for high-impact events, showing weak
separation. Stored test scores reproduce from the frozen model.

## Training exposure is limited, but more rows alone did not fix it

The weather experiment trained on 1,000 events containing only 35
high-impact cases, across 33 positive storm episodes and 34 positive counties.
County IDs are not direct inputs; county totals provide local context.
Limited geographic exposure is supporting evidence, not proof of the cause
of each error.

We compared three training sizes using identical forest settings, cutoff
0.55, and the same 995-record 2022 validation set:

| Training records | High-impact training cases | Validation average precision |
| --- | ---: | ---: |
| 250 | 11 | 0.0381 |
| 1,000 | 35 | 0.0841 |
| 11,382 | 303 | 0.0776 |

The larger eligible cohort did not improve AP in this controlled comparison.
It also removes the forecast-availability restriction because the model has
no weather input. This is a follow-up development experiment, not a fresh
test result. It does not establish that more data could never help.

## The gust feature is a weak representation of storm intensity

Across the matched development records, the median forecast gust is
8.45 m/s for low-impact and 10.27 m/s for high-impact cases. Among 303
measured-gust reports, the median forecast is 9.86 m/s versus a reported
median of 27.27 m/s; their Spearman correlation is 0.026.

These are not equivalent measurements: the model feature is a forecast at
a grid point and whole-hour valid time, while the report describes a local
storm gust. The sample is also restricted to reported thunderstorm-wind
incidents. This is a diagnostic clue about feature representation, not a
complete forecast-verification study. Estimated reports are analyzed
separately. Reported gusts remain excluded as before-event predictors.

## The cutoff contributes, but cannot repair weak ranking

The chosen cutoff maximizes validation macro-F1, not high-impact recall.
Even on validation it catches only 3 of 24 high-impact cases at 0.55. At
0.30 it catches 16 of 24 but produces 504 false alarms, with 3.08% precision.
These are previously recorded 2022 validation tradeoffs; the 2025 cutoff
was not changed. A lower cutoff changes the warning tradeoff without adding
missing information.

## Recommended development direction

Keep the original test and its weak results unchanged. Test better
storm-specific features, including forecast gust summaries over a small
area and time window rather than one grid point and hour. Use the existing
2021 training and 2022 validation separation for development, with broader
training where appropriate. Compare changes on identical validation events
and avoid treating examined 2025 data as a new blind test. Do not add an AI
brief as a way to compensate for unreliable impact predictions.

Supporting outputs: generalization_gap.csv, identical_input_ambiguity.csv,
training_size_validation_only.csv, forecast_reported_gust_audit.csv,
forecast_gust_by_label.csv, training_coverage.json, and diagnostic_protocol.json.
