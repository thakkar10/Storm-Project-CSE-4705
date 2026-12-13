"""Compare five gust representations on identical development records, never on 2025."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score,precision_score,recall_score,f1_score,
                            confusion_matrix,PrecisionRecallDisplay)
from wind_model import prepare_features,build_model,TIME_FEATURES,CONTEXT_FEATURES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/wind/window_experiment'
VARIANTS=[('County context only',None),('Original point gust','GUST_POINT_MPS'),
          ('Area maximum: 10 km','GUST_AREA_MAX10KM_MPS'),
          ('Time maximum: three hourly forecasts','GUST_TIME_MAX3H_MPS'),
          ('Area and time maximum','GUST_AREA_TIME_MAX10KM_3H_MPS')]


def metric(y,s,cutoff):
    predicted=s>=cutoff
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    return dict(Threshold=float(cutoff),Average_precision=average_precision_score(y,s),
        Precision=precision_score(y,predicted,zero_division=0),Recall=recall_score(y,predicted),
        Macro_F1=f1_score(y,predicted,average='macro'),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def check_preserved():
    snapshot=OUT/'preserved_artifacts.json'
    if not snapshot.exists():
        originals=[ROOT/'results/wind/test_2025'/n for n in ['metrics.csv','predictions.csv.gz','evaluation_status.json','test_plan.json']]
        originals += [ROOT/'models/wind'/n for n in ['selected_candidate.joblib','evaluated_candidate.joblib']]
        snapshot.write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in originals if p.exists()},indent=2))
    paths=json.loads(snapshot.read_text())
    for path,expected in paths.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'An original model or 2025 result changed: {path}')


def main():
    check_preserved()
    data=pd.read_csv(OUT/'full_window_features.csv',dtype={'COUNTY_FIPS':str})
    accepted=data[data.WINDOW_STATUS.eq('matched')&data.HIGH_IMPACT.notna()].copy()
    for feature in [f for _,f in VARIANTS if f]:
        if accepted[feature].isna().any():
            raise ValueError('Missing summary on a supposedly matched record')
    prepared=prepare_features(accepted)
    train=prepared[prepared.YEAR.eq(2021)]
    valid=prepared[prepared.YEAR.eq(2022)]
    if set(train.EPISODE_ID)&set(valid.EPISODE_ID):
        raise ValueError('Episode overlap')
    if train.HIGH_IMPACT.nunique()!=2 or valid.HIGH_IMPACT.nunique()!=2:
        raise ValueError('Both classes needed')
    y=valid.HIGH_IMPACT.astype(int).to_numpy()
    rows=[]
    thresholds=[]
    all_scores={}
    predictions=valid[['EVENT_ID','EPISODE_ID','YEAR','HIGH_IMPACT']].copy().reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10,6))
    for index,(name,feature) in enumerate(VARIANTS):
        numeric=TIME_FEATURES+CONTEXT_FEATURES+([feature] if feature else [])
        model=build_model(numeric)
        model.fit(train[['STATE']+numeric],train.HIGH_IMPACT.astype(int))
        scores=model.predict_proba(valid[['STATE']+numeric])[:,1]
        all_scores[index]=scores
        predictions[f'model_{index}_score']=scores
        rows.append(dict(Model_index=index,Model=name,Train_records=len(train),Train_high_impact=int(train.HIGH_IMPACT.sum()),
                         Validation_records=len(valid),Validation_high_impact=int(y.sum()),**metric(y,scores,.55)))
        for cutoff in np.round(np.arange(.05,1,.05),2):
            thresholds.append(dict(Model_index=index,Model=name,**metric(y,scores,float(cutoff))))
        PrecisionRecallDisplay.from_predictions(y,scores,ax=ax,label=f'{name} (AP={average_precision_score(y,scores):.3f})')
        # Save each new development candidate separately; original model bundles stay unchanged.
        path=ROOT/'models/wind'/f'window_development_{index}.joblib'
        path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(dict(model=model,numeric_features=numeric,feature=feature,name=name,
                        status='Follow-up development only, not independently tested',fixed_comparison_cutoff=.55),path,compress=3)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(OUT/'validation_comparison.csv',index=False)
    pd.DataFrame(thresholds).to_csv(OUT/'validation_cutoff_tradeoffs.csv',index=False)
    predictions.to_csv(OUT/'validation_predictions.csv.gz',index=False,compression='gzip')
    ax.axhline(y.mean(),color='gray',linestyle='--',label=f'Prevalence ({y.mean():.3f})')
    ax.set_title(f'Follow-up 2022 validation: {len(valid)} records, {int(y.sum())} high-impact cases')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'validation_precision_recall.png',dpi=170)
    plt.close(fig)
    # Paired episode bootstrap: all variants receive the same resampled records.
    groups=[g.index.to_numpy() for _,g in predictions.groupby('EPISODE_ID',sort=True)]
    rng=np.random.default_rng(42)
    boot=[]
    for rep in range(500):
        indices=np.concatenate([groups[i] for i in rng.integers(0,len(groups),size=len(groups))])
        if np.unique(y[indices]).size!=2:
            continue
        ap={i:average_precision_score(y[indices],s[indices]) for i,s in all_scores.items()}
        record={'Replicate':rep}
        for i in range(len(VARIANTS)):
            record[f'AP_{i}']=ap[i]
            if i>0:
                record[f'Difference_{i}_vs_county']=ap[i]-ap[0]
            if i>1:
                record[f'Difference_{i}_vs_point']=ap[i]-ap[1]
        boot.append(record)
    bootstrap=pd.DataFrame(boot)
    bootstrap.to_csv(OUT/'episode_bootstrap.csv',index=False)
    intervals=[]
    for field in bootstrap.columns.drop('Replicate'):
        low,high=bootstrap[field].quantile([.025,.975])
        intervals.append(dict(Quantity=field,Lower_95=float(low),Upper_95=float(high),Valid_replicates=len(bootstrap)))
    pd.DataFrame(intervals).to_csv(OUT/'episode_bootstrap_intervals.csv',index=False)
    report=[]
    for label,g in accepted.groupby('HIGH_IMPACT'):
        for name,feature in VARIANTS[1:]:
            report.append(dict(High_impact=int(label),Representation=name,Records=len(g),Median_mps=float(g[feature].median()),Mean_mps=float(g[feature].mean())))
    pd.DataFrame(report).to_csv(OUT/'summaries_by_label.csv',index=False)
    measured=accepted[accepted.MAGNITUDE_TYPE.eq('MG')&accepted.REPORTED_GUST_MPS_AUDIT_ONLY.notna()]
    audit=[]
    for name,feature in VARIANTS[1:]:
        audit.append(dict(Representation=name,Measured_reports=len(measured),Median_forecast_mps=float(measured[feature].median()),
                          Median_reported_mps=float(measured.REPORTED_GUST_MPS_AUDIT_ONLY.median()),
                          Spearman_correlation=float(measured[[feature,'REPORTED_GUST_MPS_AUDIT_ONLY']].corr(method='spearman').iloc[0,1])))
    pd.DataFrame(audit).to_csv(OUT/'measured_gust_audit.csv',index=False)
    protocol=dict(training_year=2021,validation_year=2022,
        forecast_features='One representation at a time; same county/time features and forest settings',
        fixed_comparison_cutoff=.55,primary_metric='Average precision',
        interval_note='Exploratory paired episode-bootstrap percentile intervals, not adjusted for multiple comparisons or model selection.',
        model_status='Development candidates only. No modified model is scored on the examined 2025 period.',
        original_test_artifacts_preserved=True,original_model_bundles_preserved=True,
        source_sha256=hashlib.sha256((OUT/'full_window_features.csv').read_bytes()).hexdigest())
    (OUT/'comparison_protocol.json').write_text(json.dumps(protocol,indent=2))
    check_preserved()
    print(metrics.to_string(index=False))
    print(pd.DataFrame(intervals).to_string(index=False))
    print(pd.DataFrame(audit).to_string(index=False))
    from compare_window_logistic import main as compare_logistic
    compare_logistic()
    check_preserved()

if __name__=='__main__':
    main()
