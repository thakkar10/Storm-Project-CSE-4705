# Storm Impact Classification

CSE 4705 Artificial Intelligence, University of Connecticut

**Team:** Heet Thakkar, Albert Mundadan, and Lanre Ladejobi

We study whether recorded event type, state, month, and starting hour can identify weather events with high reported impact. The project compares a majority-class baseline, balanced logistic regression, and balanced random forests using NOAA Storm Events data. This is a retrospective classification study, not a live weather warning system.

## Files

| Location | Contents |
|---|---|
| `notebooks/storm_impact.ipynb` | Cleaned notebook with recorded outputs and plots |
| `src/run_analysis.py` | Same analysis as a runnable Python script |
| `data/` | Exact NOAA file manifest, checksums, and downloader |
| `results/` | Test metrics, predictions, error summaries, and figures |
| `docs/experiment_notes.md` | Split rules, model selection, findings, and limitations |
| `requirements.txt` | Package versions used for the successful reproduction |

## Run locally

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/download_data.py
MPLBACKEND=Agg python src/run_analysis.py
```

If NOAA is unavailable, see [manual dataset setup](data/README.md#dataset) for the exact revisions and checksum steps.

On Windows, activate with `.venv\Scripts\activate`; set `MPLBACKEND` separately if needed. The script reads `data/raw/` and writes `results/`. To use another location, set `STORM_DATA_DIR` and `STORM_RESULTS_DIR`. For the notebook on a local Jupyter installation, launch Jupyter from the repository root; Jupyter itself is an optional installation.

## Run in Colab

Open `notebooks/storm_impact.ipynb` in Google Colab, upload the four compressed details files listed in `data/manifest.json` into the Files panel, and run cells in order. Colab uses `/content` for data and `/content/storm_results` for exported results. Files in a runtime are temporary; download results before ending the session. The original working notebook is [available here](https://colab.research.google.com/drive/1BE5y25jdKzJms_qpM6zES6kAcOq6pDTl).

## Labels and evaluation

High impact means at least one reported direct/indirect injury or death, or at least USD 100,000 in available property plus crop damage. A low label requires both damage values to be known, total damage below that threshold, and no reported casualties. Other outcomes remain unknown and are excluded from supervised metrics. Damage amounts are nominal dollars. Outcome fields and narratives never enter the models.

- **2023:** exploratory episode-grouped development comparisons and feature ablation.
- **2021:** chronological training, with preprocessing fitted on training records only.
- **2022:** validation, circular-time comparison, and cutoff selection.
- **2024:** held-out evaluation after choices were fixed. No shared episodes with development years were found. The models remain trained on 2021, with no refit before testing.

The selected candidate was the circular-time random forest at cutoff **0.70**, chosen before reading 2024. It uses 200 trees, maximum depth 12, minimum leaf size 10, balanced class weights, and seed 42. Cutoff 0.70 maximized 2022 macro-F1 among seven tested cutoffs. The ordinary-time forest is compared at its validation-selected cutoff 0.60; logistic regression and the dummy use 0.50.

## Held-out 2024 results

There are 69,802 raw records, 16,879 unknown outcomes, and **52,923 labeled evaluation records**, including 2,472 high-impact events.

| Model | Cutoff | Precision | Recall | Macro-F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.50 | 0.0000 | 0.0000 | 0.4880 | 0.0467 |
| Logistic regression | 0.50 | 0.1107 | 0.6125 | 0.5206 | 0.2187 |
| Ordinary-time forest | 0.60 | 0.2945 | 0.3386 | 0.6394 | 0.2091 |
| Circular-time forest | 0.70 | 0.3559 | 0.2172 | 0.6206 | 0.2169 |

Circular time improved random-forest validation average precision from 0.2280 to 0.2541. This advantage did not produce higher test macro-F1 at the chosen cutoffs. The circular candidate generated fewer false alarms but missed more events. We report this result without changing the selection after testing. Model scores are not calibrated risk probabilities.

## Scope and limitations

Missing outcomes can bias the labeled sample. Four coarse inputs provide limited event-specific information. The selected cutoff misses all high-impact wind, flash-flood, and hail cases in this test. Real-time availability of the recorded inputs was not established. The original all-event comparison did not implement the proposal's language-model briefs, county joins, or forecast/satellite inputs. A separate wind-focused county and forecast-gust extension is described below.

## Sources

- [NOAA Storm Events Database](https://www.ncei.noaa.gov/stormevents/)
- [NOAA annual CSV files](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/)
- [NOAA CSV format documentation](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf)
- [scikit-learn](https://scikit-learn.org/stable/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), and [Matplotlib](https://matplotlib.org/)

The final report and slides are separate course deliverables.

## Wind and county feature extension

A separate Python workflow explores forecast wind gusts and county population
and housing without changing the original all-event results. See
[src/wind/README.md](src/wind/README.md) for sources, timing checks, sampling,
limitations, and commands. This extension uses 2021 training and 2022 development
validation. Its frozen county-context candidate was separately evaluated on
2025, with weak results: 16 of 311 high-impact events detected and 644 false
alarms among 16,021 labeled records. See results/wind/test_2025. Follow-up gust
window experiments remain development-only and do not change that result.
