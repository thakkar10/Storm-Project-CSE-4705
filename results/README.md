# Recorded experiment outputs

The test CSVs reproduce the Colab confusion-matrix counts exactly. Predictions are gzip-compressed CSV. Validation comparison tables copied from notebook displays are rounded to the displayed precision; the test metrics CSV has full numeric precision.

- `test_2024_metrics.csv`: fixed-cutoff comparison.
- `test_2024_errors_by_type.csv`: selected-model errors by event type.
- `test_2024_predictions.csv.gz`: event IDs, labels, predictions, and model scores.
- `evaluation_plan.json`: recorded model settings, dataset revision, and test checksum.
- PNG files: figures for the report and presentation.

`src/run_analysis.py` regenerates the test outputs and displays development figures. The notebook preserves the full experiment sequence.
