"""Explain the frozen model's failures; follow-up fits use 2022 validation only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,precision_score,recall_score,f1_score,roc_auc_score
from wind_model import prepare_features,build_model,TIME_FEATURES,CONTEXT_FEATURES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/wind/diagnostics'


def measure(name,data,model,numeric):
    features=prepare_features(data)
    y=data.HIGH_IMPACT.astype(int).to_numpy()
    score=model.predict_proba(features[['STATE']+numeric])[:,1]
    predicted=score>=.55
    return dict(Split=name,Records=len(data),High_impact=int(y.sum()),Prevalence=float(y.mean()),
        Average_precision=average_precision_score(y,score),ROC_AUC=roc_auc_score(y,score),
        Precision=precision_score(y,predicted,zero_division=0),Recall=recall_score(y,predicted),
        Macro_F1=f1_score(y,predicted,average='macro'),
        Median_score_low=float(np.median(score[y==0])),Median_score_high=float(np.median(score[y==1])))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bundle=joblib.load(ROOT/'models/wind/selected_candidate.joblib')
    model=bundle['model'];numeric=bundle['numeric_features']
    development=pd.read_csv(ROOT/'results/wind/grib_forecast_1000_per_year.csv',dtype={'COUNTY_FIPS':str})
    development=development[development.STATUS.eq('matched')&development.HIGH_IMPACT.notna()].copy()
    train=development[development.YEAR.eq(2021)].copy();valid=development[development.YEAR.eq(2022)].copy()
    test=pd.read_csv(ROOT/'results/wind/test_2025/predictions.csv.gz',dtype={'COUNTY_FIPS':str})
    fit_rows=[measure('2021 training (resubstitution)',train,model,numeric),
              measure('2022 validation',valid,model,numeric),measure('2025 frozen test',test,model,numeric)]
    pd.DataFrame(fit_rows).to_csv(OUT/'generalization_gap.csv',index=False)
    positive=test[test.HIGH_IMPACT.eq(1)]
    coverage=dict(training_records=len(train),training_high_impact=int(train.HIGH_IMPACT.sum()),
        training_positive_episodes=int(train.loc[train.HIGH_IMPACT.eq(1),'EPISODE_ID'].nunique()),
        training_counties=int(train.COUNTY_FIPS.nunique()),
        training_positive_counties=int(train.loc[train.HIGH_IMPACT.eq(1),'COUNTY_FIPS'].nunique()),
        test_high_impact=len(positive),
        high_impact_test_records_in_counties_absent_from_training=int((~positive.COUNTY_FIPS.isin(train.COUNTY_FIPS)).sum()),
        high_impact_test_records_without_a_positive_training_example_in_same_county=int((~positive.COUNTY_FIPS.isin(train.loc[train.HIGH_IMPACT.eq(1),'COUNTY_FIPS'])).sum()),
        caveat='County ID is not a direct predictor. County totals act as context. Geographic coverage is evidence of limited experience, not proof of the cause of each error.')
    (OUT/'training_coverage.json').write_text(json.dumps(coverage,indent=2))
    state=train.groupby('STATE').HIGH_IMPACT.agg(Training_records='size',Training_high_impact='sum').reset_index()
    errors=pd.read_csv(ROOT/'results/wind/test_2025/errors_by_state.csv')
    state=state.merge(errors,on='STATE',how='outer').fillna({'Training_records':0,'Training_high_impact':0})
    state.to_csv(OUT/'state_training_and_test_errors.csv',index=False)
    # A controlled training-size check uses the SAME validation records, not 2025.
    full=pd.read_csv(ROOT/'results/wind/thunderstorm_wind_county_context.csv',dtype={'COUNTY_FIPS':str})
    full=full[full.YEAR.eq(2021)&full.HIGH_IMPACT.notna()&full.BEGIN_LAT.between(24,50)&full.BEGIN_LON.between(-125,-66)].copy()
    pilot=pd.read_csv(ROOT/'results/wind/forecast_pilot_250_per_year.csv',dtype={'COUNTY_FIPS':str})
    pilot=pilot[pilot.YEAR.eq(2021)&pilot.STATUS.eq('matched')]
    size_rows=[]
    for name,subset in [('250 matched training events',pilot),('1000 matched training events',train),('All eligible 2021 training events',full)]:
        candidate=build_model(TIME_FEATURES+CONTEXT_FEATURES)
        candidate.fit(prepare_features(subset)[['STATE']+TIME_FEATURES+CONTEXT_FEATURES],subset.HIGH_IMPACT.astype(int))
        result=measure(name,valid,candidate,TIME_FEATURES+CONTEXT_FEATURES)
        result['Training_records']=len(subset);result['Training_high_impact']=int(subset.HIGH_IMPACT.sum())
        result['Evaluation']='Same 995-record 2022 validation set; not tested on 2025'
        size_rows.append(result)
    pd.DataFrame(size_rows).to_csv(OUT/'training_size_validation_only.csv',index=False)
    # Reported gusts stay audit-only. Many are estimated rather than measured.
    gust_rows=[]
    for kind in ['MG','EG']:
        g=development[development.MAGNITUDE_TYPE.eq(kind)&development.REPORTED_GUST_MPS_AUDIT_ONLY.notna()]
        gust_rows.append(dict(Magnitude_type=kind,Records=len(g),
            Median_forecast_mps=float(g.FORECAST_GUST_MPS.median()),
            Median_reported_mps=float(g.REPORTED_GUST_MPS_AUDIT_ONLY.median()),
            Spearman_correlation=float(g[['FORECAST_GUST_MPS','REPORTED_GUST_MPS_AUDIT_ONLY']].corr(method='spearman').iloc[0,1])))
    pd.DataFrame(gust_rows).to_csv(OUT/'forecast_reported_gust_audit.csv',index=False)
    gust_by_label=development.groupby('HIGH_IMPACT').FORECAST_GUST_MPS.agg(Records='size',Median_forecast_mps='median',Mean_forecast_mps='mean')
    gust_by_label.to_csv(OUT/'forecast_gust_by_label.csv')
    config=dict(purpose='Post-test diagnosis, not a new blinded model-selection experiment',
        original_model_changed=False,original_2025_predictions_changed=False,
        followup_training_year=2021,followup_validation_year=2022,
        test_rule='No modified model is evaluated on 2025. This year has now been examined and cannot be advertised as a fresh holdout for subsequent changes.',
        learning_curve_limit='One deterministic nested sample per size; larger cohort also removes the forecast-availability restriction because this classifier has no weather input.',
        gust_limit='Reported gust audit is not an independent impact label or forecast verification benchmark. Estimated reports are analyzed separately from measured reports.')
    (OUT/'diagnostic_protocol.json').write_text(json.dumps(config,indent=2))
    print(pd.DataFrame(fit_rows).to_string(index=False));print(pd.DataFrame(size_rows).to_string(index=False));print(pd.DataFrame(gust_rows).to_string(index=False));print(json.dumps(coverage,indent=2))

if __name__=='__main__':main()
