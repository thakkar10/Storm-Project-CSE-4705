# Dataset

Source: [NOAA NCEI Storm Events bulk CSV directory](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/).

`manifest.json` records the exact four annual details files, byte sizes, download URLs, and SHA-256 checksums. Run `python data/download_data.py` from the repository root to download them into `data/raw/`. Keep the files compressed. Only one details file per year should be present. The 2023 filename was normalized by removing a browser-added `(1)`; its contents were not changed.

| Year | Total | Low impact | High impact | Unknown | Use |
|---|---:|---:|---:|---:|---|
| 2021 | 61,389 | 44,977 | 2,349 | 14,063 | Training |
| 2022 | 69,887 | 50,295 | 1,995 | 17,597 | Validation |
| 2023 | 75,593 | 53,264 | 2,556 | 19,773 | Exploratory grouped development |
| 2024 | 69,802 | 50,451 | 2,472 | 16,879 | Held-out evaluation |

Each raw file has 51 columns. Models use event type, state, month, and starting hour. Direct/indirect injuries and deaths and estimated damage amounts define outcomes, but are excluded from model inputs. Narratives, event IDs, and episode IDs are not predictors.

High impact means any reported injury/death or at least USD 100,000 in available property plus crop damage. Low impact requires both damage amounts to be known, a sum below the threshold, and zero casualties. Other outcomes remain unknown. Dollar amounts are nominal, not adjusted for inflation. Damage estimates and incomplete reporting limit the labels.

Raw files are downloaded rather than embedded in git. This keeps the exact dataset reproducible without bloating repository history. NOAA can revise files; check the manifest rather than silently substituting newer revisions.
