"""Verify extracted development features and preservation of prior test artifacts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/wind/window_experiment'


def main():
    snapshot = OUT / 'preserved_artifacts.json'
    if not snapshot.is_file():
        raise SystemExit(
            'Run python src/wind/compare_gust_windows.py first to record the local artifact checksums.'
        )

    data = pd.read_csv(OUT / 'full_window_features.csv')
    accepted = data[data.WINDOW_STATUS.eq('matched')].copy()
    assert not data.EVENT_ID.duplicated().any()
    assert set(data.YEAR) == {2021, 2022}
    assert np.array_equal(accepted.GUST_POINT_MPS, accepted.FORECAST_GUST_MPS)
    assert (accepted.GUST_AREA_MAX10KM_MPS >= accepted.GUST_POINT_MPS).all()
    assert (accepted.GUST_TIME_MAX3H_MPS >= accepted.GUST_POINT_MPS).all()
    assert (accepted.GUST_AREA_TIME_MAX10KM_3H_MPS >= accepted.GUST_AREA_MAX10KM_MPS).all()
    assert (accepted.GUST_AREA_TIME_MAX10KM_3H_MPS >= accepted.GUST_TIME_MAX3H_MPS).all()
    for row in accepted.itertuples(index=False):
        sources = json.loads(row.SOURCE_FORECASTS_JSON)
        assert len(sources) == 3
        cutoff = pd.Timestamp(row.PREDICTION_CUTOFF_UTC)
        run = pd.Timestamp(row.MODEL_RUN_UTC)
        assert all(run <= pd.Timestamp(s['last_modified']) <= cutoff for s in sources)
    original = json.loads(snapshot.read_text())
    for relative, expected in original.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    report = dict(records=len(data), matched=len(accepted), excluded=len(data)-len(accepted),
                  original_point_values_exact=True, maxima_monotonic=True,
                  source_publication_before_cutoff=True, unique_event_ids=True,
                  development_years_only=True, original_artifacts_unchanged=len(original),
                  source_sha256=hashlib.sha256((OUT / 'full_window_features.csv').read_bytes()).hexdigest())
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
