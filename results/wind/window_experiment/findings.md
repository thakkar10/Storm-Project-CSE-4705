# Gust neighborhood experiment

## What we tested

We replaced the single grid-point forecast gust with the maximum gust within 10 km, across three hourly forecast times, or both. The three times are the original valid hour and one hour on either side. They span two hours; this is not a continuous three-hour maximum. All forecasts came from the same original model run and were verified published before the original prediction cutoff. Reported wind measurements were used for an audit only, never as model inputs.

We processed 1,995 development events. All 1,000 training events from 2021 matched. Of 995 validation events from 2022, 983 matched and 12 were excluded, including one high-impact case. The final validation set has 23 high-impact cases (2.34%). Every model below uses these same records.

The settings, 10-km radius, time offsets, and fixed 0.55 cutoff were specified before these scores were calculated. There was no parameter search.

## Validation results

| Gust input | Forest AP | Logistic AP | Forest precision | Forest recall |
|---|---:|---:|---:|---:|
| County context only | 0.087 | 0.049 | 9.4% | 13.0% |
| Original point gust | 0.059 | 0.043 | 9.1% | 13.0% |
| Area maximum: 10 km | 0.078 | 0.057 | 9.1% | 8.7% |
| Time maximum: three hourly forecasts | 0.083 | 0.043 | 6.1% | 8.7% |
| Area and time maximum | 0.084 | 0.050 | 5.3% | 8.7% |

AP means average precision; higher is better. The prevalence reference is 0.023. Precision and recall use the unchanged 0.55 comparison cutoff.

## What we learned

The wider gust summaries improved forest AP over the original point gust (0.059). The combined area/time summary reached 0.084, but the model without gust remained highest at 0.087. At the fixed cutoff, the combined summary caught only 2 of 23 high-impact events and produced 36 false alarms. The county/time forest caught 3 and produced 29 false alarms.

The secondary logistic model reached its highest AP with the area maximum (0.057), below the best forest. Its paired episode-bootstrap interval for improvement over the original point gust was 0.002 to 0.078. This is an exploratory result across several comparisons, not proof of a general improvement. Its interval relative to no gust included zero. All forest gust-change intervals relative to both the county/time model and the original point model included zero.

Only 23 positive validation cases remain, so the estimates have wide uncertainty. Wider forecast summaries increased the median forecast gust among 302 measured-wind reports from 9.87 to 15.60 m/s, compared with a reported median of 27.27 m/s. Their correlation with reported gust remained weak (0.055 for the combined summary). Forecast grid summaries and local reported peak gusts measure different things, so this audit alone does not establish forecast bias.

## Conclusion and limits

This change partly addresses the point-location mismatch, but it does not solve impact prediction. We should report it as a useful feature experiment with limited gains. Stronger inputs would need to describe storm intensity and the exposure of people and buildings more accurately, and their value would need separate evaluation.

These are follow-up development results after the earlier 2025 errors were inspected. No modified model was evaluated on 2025, and these results are not a new independent test. The original model bundles and 2025 results were preserved unchanged. A future selected model needs a genuinely separate evaluation set.

## Saved evidence

- `full_window_features.csv`: extracted features and source provenance, including exclusions.
- `full_window_coverage.csv`: matching coverage by year and label.
- `validation_comparison.csv` and `logistic_validation_comparison.csv`: all model scores.
- `episode_bootstrap_intervals.csv` and `logistic_episode_bootstrap_intervals.csv`: paired episode uncertainty.
- `validation_precision_recall.png`: forest ranking comparison.
- `verification.json`: original-point equality, source timing, feature consistency, and original artifact checks.
- `comparison_plan.json`: settings recorded before model comparison.
