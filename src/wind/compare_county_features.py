"""Compare county features on 2022 validation; this is not a new held-out test."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('WIND_RESULTS_DIR', ROOT / 'results/wind'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast-file', type=Path)
    args = parser.parse_args()
    input_file = args.forecast_file or OUT / 'thunderstorm_wind_county_context.csv'
    prefix = f'{input_file.stem}_' if args.forecast_file else 'county_'
    data = pd.read_csv(input_file, dtype={'COUNTY_FIPS': str})
    if args.forecast_file:
        data = data[data.STATUS.eq('matched') & data.FORECAST_GUST_MPS.notna()].copy()
    data = data[data.HIGH_IMPACT.notna()].copy()
    month = data.BEGIN_YEARMONTH % 100
    hour = data.BEGIN_TIME // 100
    if not month.between(1, 12).all() or not hour.between(0, 23).all():
        raise ValueError('Unexpected month/hour values; inspect before modeling.')
    for name, values, period, offset in [('MONTH', month, 12, 1), ('HOUR', hour, 24, 0)]:
        data[name + '_SIN'] = np.sin(2 * np.pi * (values - offset) / period)
        data[name + '_COS'] = np.cos(2 * np.pi * (values - offset) / period)
    for field in ['POPULATION_2019', 'HOUSING_UNITS_2019']:
        if (data[field].dropna() < 0).any():
            raise ValueError('Negative county total.')
        data['LOG_' + field] = np.log1p(data[field])
    train, valid = data[data.YEAR.eq(2021)], data[data.YEAR.eq(2022)]
    if train.HIGH_IMPACT.nunique() != 2 or valid.HIGH_IMPACT.nunique() != 2:
        raise ValueError('Both classes must be present in training and validation.')
    if set(train.EPISODE_ID) & set(valid.EPISODE_ID):
        raise ValueError('Episodes overlap between training and validation.')
    time_features = ['MONTH_SIN', 'MONTH_COS', 'HOUR_SIN', 'HOUR_COS']
    context_features = ['LOG_POPULATION_2019', 'LOG_HOUSING_UNITS_2019']
    variants = [('Majority baseline', time_features, True),
                ('State + circular time', time_features, False),
                ('State + circular time + county context', time_features + context_features, False)]
    if args.forecast_file:
        variants.append(('State + circular time + county context + forecast gust',
                         time_features + context_features + ['FORECAST_GUST_MPS'], False))
    rows = []
    curve_scores = {}
    predictions = valid[['EVENT_ID', 'EPISODE_ID', 'YEAR', 'HIGH_IMPACT']].copy()
    for index, (name, numeric, dummy) in enumerate(variants):
        prep = ColumnTransformer([
            ('state', OneHotEncoder(handle_unknown='ignore'), ['STATE']),
            ('numeric', SimpleImputer(strategy='median', add_indicator=True), numeric),
        ])
        classifier = (DummyClassifier(strategy='most_frequent') if dummy else
                      RandomForestClassifier(n_estimators=200, max_depth=12,
                          min_samples_leaf=10, class_weight='balanced', random_state=42, n_jobs=-1))
        model = Pipeline([('prepare', prep), ('classifier', classifier)])
        features = ['STATE'] + numeric
        model.fit(train[features], train.HIGH_IMPACT.astype(int))
        scores = model.predict_proba(valid[features])[:, 1]
        actual = valid.HIGH_IMPACT.astype(int)
        predicted = (scores >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        rows.append(dict(Model=name, Train_records=len(train), Validation_records=len(valid),
            Train_high_impact=int(train.HIGH_IMPACT.sum()), Validation_high_impact=int(valid.HIGH_IMPACT.sum()),
            Threshold=0.5, Average_precision=average_precision_score(actual, scores),
            Precision=precision_score(actual, predicted, zero_division=0),
            Recall=recall_score(actual, predicted, zero_division=0),
            Macro_F1=f1_score(actual, predicted, average='macro'), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp)))
        predictions[f'model_{index}_score'] = scores
        if not dummy:
            curve_scores[name] = scores
    results = pd.DataFrame(rows)
    results.to_csv(OUT / (prefix + 'feature_comparison_2022.csv'), index=False)
    predictions.to_csv(OUT / (prefix + 'validation_predictions_2022.csv.gz'), index=False, compression='gzip')
    (OUT / (prefix + 'experiment_config.json')).write_text(json.dumps({
        'training_year': 2021, 'validation_year': 2022, 'threshold': 0.5,
        'cohort': 'County-based Thunderstorm Wind records with known outcomes',
        'comparison': 'Identical eligible records for both forests; missing county context is imputed using training medians.',
        'excluded_inputs': ['reported gust', 'damage', 'casualties', 'narratives', 'event IDs', 'episode IDs'],
        'evaluation_status': 'Development validation only, not a new held-out test.',
        'forecast_pilot': bool(args.forecast_file), 'input_file': str(input_file),
        'county_vintage': '2019 Census estimates, released 2020'
    }, indent=2))
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, scores in curve_scores.items():
        short_name = name.replace('State + circular time', 'State/time').replace('county context', 'county').replace('forecast gust', 'gust')
        PrecisionRecallDisplay.from_predictions(actual, scores, ax=ax,
            label=f'{short_name} (AP = {average_precision_score(actual, scores):.3f})')
    ax.axhline(actual.mean(), linestyle='--', color='gray', label=f'High-impact prevalence ({actual.mean():.3f})')
    ax.set_title('2022 development validation' + (' | forecast pilot' if args.forecast_file else ' | county feature comparison'))
    if args.forecast_file:
        ax.set_title(ax.get_title() + f'\n{len(train)} training / {len(valid)} validation records; {int(actual.sum())} validation high-impact cases')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / (prefix + 'precision_recall_2022.png'), dpi=160)
    plt.close(fig)
    print(results.to_string(index=False))

if __name__ == '__main__':
    main()
