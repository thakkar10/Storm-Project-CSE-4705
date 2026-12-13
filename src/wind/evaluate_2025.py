"""Evaluate the frozen county-context wind candidate on the separate 2025 cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score,precision_score,recall_score,
                            f1_score,confusion_matrix,PrecisionRecallDisplay,ConfusionMatrixDisplay)
from wind_model import prepare_features,TIME_FEATURES,CONTEXT_FEATURES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/wind/test_2025'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def damage_usd(value):
    if pd.isna(value):
        return np.nan
    text=str(value).strip().upper()
    if not text:
        return np.nan
    multiplier={'K':1000,'M':1000000,'B':1000000000}
    return float(text[:-1])*multiplier[text[-1]] if text[-1:] in multiplier else float(text)


def scores(truth,probability,cutoff):
    predicted=(probability>=cutoff).astype(int)
    tn,fp,fn,tp=confusion_matrix(truth,predicted,labels=[0,1]).ravel()
    return dict(Threshold=cutoff,Average_precision=average_precision_score(truth,probability),
        Precision=precision_score(truth,predicted,zero_division=0),
        Recall=recall_score(truth,predicted,zero_division=0),
        Macro_F1=f1_score(truth,predicted,average='macro'),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reproduce',action='store_true',help='Reproduce the published test; require identical event scores and metrics.')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    metrics_path=OUT/'metrics.csv'
    predictions_path=OUT/'predictions.csv.gz'
    previous_metrics=pd.read_csv(metrics_path) if metrics_path.exists() else None
    previous_predictions=pd.read_csv(predictions_path) if predictions_path.exists() else None
    if previous_metrics is not None and not args.reproduce:
        parser.error('This test was already evaluated. Use --reproduce to verify the fixed published result.')
    if args.reproduce and (previous_metrics is None or previous_predictions is None):
        parser.error('No published test outputs exist to reproduce.')
    plan=json.loads((OUT/'test_plan.json').read_text())
    model_path=ROOT/plan['model_file']
    source_manifest=ROOT/'data/test_2025_manifest.json'
    manifest=json.loads(source_manifest.read_text())
    raw_path=ROOT/'data/raw'/manifest['filename']
    model_hash=digest(model_path)
    if not args.reproduce and model_hash!=plan['model_sha256']:
        raise ValueError('Saved model differs from the one frozen before testing.')
    selection_path=ROOT/plan['selection_file']
    if digest(selection_path)!=plan['selection_sha256']:
        raise ValueError('Selection file changed after test planning.')
    if digest(ROOT/'results/wind/county_context2019.csv')!=plan['county_context_sha256']:
        raise ValueError('County-context table changed after test planning.')
    if digest(raw_path)!=manifest['sha256']:
        raise ValueError('2025 source checksum mismatch.')
    bundle=joblib.load(model_path)
    selection=json.loads(selection_path.read_text())
    if bundle['selection']!=selection or selection['cutoff']!=plan['cutoff']:
        raise ValueError('Model selection or cutoff differs from the frozen selection.')
    if bundle['numeric_features']!=TIME_FEATURES+CONTEXT_FEATURES:
        raise ValueError('Expected the fixed county-context model without gust inputs.')
    development_path=ROOT/'results/wind'/selection['source_file']
    if digest(development_path)!=selection['source_sha256']:
        raise ValueError('Development dataset changed.')
    development=pd.read_csv(development_path)
    development=development[development.STATUS.eq('matched')&development.HIGH_IMPACT.notna()]
    frame=pd.read_csv(raw_path,compression='gzip',low_memory=False)
    if frame.YEAR.nunique()!=1 or int(frame.YEAR.iloc[0])!=2025:
        raise ValueError('Unexpected source year.')
    if frame.EVENT_ID.duplicated().any():
        raise ValueError('Duplicate event IDs in the raw test source.')
    county_wind=frame[frame.EVENT_TYPE.eq('Thunderstorm Wind')&frame.CZ_TYPE.eq('C')].copy()
    conus=county_wind[county_wind.BEGIN_LAT.between(24,50)&county_wind.BEGIN_LON.between(-125,-66)].copy()
    prop=conus.DAMAGE_PROPERTY.map(damage_usd)
    crop=conus.DAMAGE_CROPS.map(damage_usd)
    total=pd.concat([prop,crop],axis=1).sum(axis=1,min_count=1)
    casualties=conus[['INJURIES_DIRECT','INJURIES_INDIRECT','DEATHS_DIRECT','DEATHS_INDIRECT']].sum(axis=1)
    conus['HIGH_IMPACT']=pd.Series(pd.NA,index=conus.index,dtype='Int64')
    conus.loc[(total>=100000)|(casualties>0),'HIGH_IMPACT']=1
    conus.loc[prop.notna()&crop.notna()&(total<100000)&casualties.eq(0),'HIGH_IMPACT']=0
    conus['COUNTY_FIPS']=conus.STATE_FIPS.astype(int).astype(str).str.zfill(2)+conus.CZ_FIPS.astype(int).astype(str).str.zfill(3)
    counts=conus.HIGH_IMPACT.value_counts(dropna=False)
    county=pd.read_csv(ROOT/'results/wind/county_context2019.csv',dtype={'COUNTY_FIPS':str})
    merged=conus.merge(county,on='COUNTY_FIPS',how='left',validate='many_to_one')
    keep=['YEAR','EVENT_ID','EPISODE_ID','STATE','EVENT_TYPE','COUNTY_FIPS','BEGIN_YEARMONTH','BEGIN_TIME','BEGIN_DATE_TIME',
          'BEGIN_LAT','BEGIN_LON','POPULATION_2019','HOUSING_UNITS_2019','HIGH_IMPACT']
    audit=merged[keep].copy()
    data=audit[audit.HIGH_IMPACT.notna()].copy()
    if set(data.EVENT_ID)&set(development.EVENT_ID) or set(data.EPISODE_ID)&set(development.EPISODE_ID):
        raise ValueError('Test records or storm episodes overlap with development.')
    data=prepare_features(data)
    actual=data.HIGH_IMPACT.astype(int).to_numpy()
    if np.unique(actual).size!=2:
        raise ValueError('Test cohort must contain both outcome classes.')
    features=['STATE']+bundle['numeric_features']
    probability=bundle['model'].predict_proba(data[features])[:,1]
    cutoff=selection['cutoff']
    predicted=(probability>=cutoff).astype(int)
    metrics=pd.DataFrame([
        dict(Model='Always low impact',Records=len(data),High_impact=int(actual.sum()),**scores(actual,np.zeros(len(actual)),.5)),
        dict(Model='Frozen county-context forest',Records=len(data),High_impact=int(actual.sum()),**scores(actual,probability,cutoff)),
    ])
    predictions=audit.loc[data.index].copy()
    predictions['MODEL_SCORE']=probability
    predictions['PREDICTED_HIGH_IMPACT']=predicted
    predictions['ERROR_TYPE']=np.select([(actual==1)&(predicted==0),(actual==0)&(predicted==1)],
        ['Missed high impact','False alarm'],default='Correct')
    seen=bundle['model'].named_steps['prepare'].named_transformers_['state'].categories_[0]
    predictions['UNSEEN_STATE']=~predictions.STATE.isin(seen)
    if args.reproduce:
        left=previous_predictions[['EVENT_ID','MODEL_SCORE','PREDICTED_HIGH_IMPACT']].sort_values('EVENT_ID').reset_index(drop=True)
        right=predictions[['EVENT_ID','MODEL_SCORE','PREDICTED_HIGH_IMPACT']].sort_values('EVENT_ID').reset_index(drop=True)
        pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=0,atol=1e-12)
        pd.testing.assert_frame_equal(previous_metrics,metrics,check_exact=False,rtol=0,atol=1e-12)
        if digest(model_path)!=model_hash:
            raise ValueError('Model file was modified during reproduction.')
        print('Published event-level test scores and metrics reproduced; model file unchanged.')
        print(metrics.to_string(index=False))
        return
    audit.to_csv(OUT/'eligible_wind_records_2025.csv.gz',index=False,compression='gzip')
    predictions.to_csv(predictions_path,index=False,compression='gzip')
    metrics.to_csv(metrics_path,index=False)
    audit_info=dict(raw_records=len(frame),county_thunderstorm_wind_records=len(county_wind),
        conus_records=len(conus),excluded_outside_conus_or_missing_coordinates=len(county_wind)-len(conus),
        labeled_records=len(data),low_impact=int(counts.get(0,0)),high_impact=int(counts.get(1,0)),
        unknown=int(conus.HIGH_IMPACT.isna().sum()),population_available=int(predictions.POPULATION_2019.notna().sum()),
        housing_available=int(predictions.HOUSING_UNITS_2019.notna().sum()),unseen_state_records=int(predictions.UNSEEN_STATE.sum()),
        shared_event_ids=0,shared_episode_ids=0,months_present=sorted((data.BEGIN_YEARMONTH%100).unique().tolist()),
        county_vintage='2019 estimates released in 2020',
        cohort_note='Full eligible 2025 county-based wind cohort; no forecast-availability filter because selected model has no weather input.')
    (OUT/'dataset_audit.json').write_text(json.dumps(audit_info,indent=2))
    by_state=predictions.groupby('STATE').agg(Records=('EVENT_ID','size'),Actual_high_impact=('HIGH_IMPACT','sum'),
        False_alarms=('ERROR_TYPE',lambda x:x.eq('False alarm').sum()),Missed_high_impact=('ERROR_TYPE',lambda x:x.eq('Missed high impact').sum()))
    by_state['High_impact_recall']=(by_state.Actual_high_impact-by_state.Missed_high_impact)/by_state.Actual_high_impact.replace(0,np.nan)
    by_state.to_csv(OUT/'errors_by_state.csv')
    groups=[g.index.to_numpy() for _,g in predictions.reset_index(drop=True).groupby('EPISODE_ID',sort=True)]
    rng=np.random.default_rng(42)
    replicates=[]
    for iteration in range(500):
        indices=np.concatenate([groups[i] for i in rng.integers(0,len(groups),size=len(groups))])
        if np.unique(actual[indices]).size!=2:
            continue
        replicates.append(dict(Replicate=iteration,**scores(actual[indices],probability[indices],cutoff)))
    boot=pd.DataFrame(replicates)
    boot.to_csv(OUT/'episode_bootstrap.csv',index=False)
    intervals=[]
    for field in ['Average_precision','Precision','Recall','Macro_F1']:
        low,high=boot[field].quantile([.025,.975])
        intervals.append(dict(Metric=field,Lower_95=float(low),Upper_95=float(high),Valid_replicates=len(boot)))
    pd.DataFrame(intervals).to_csv(OUT/'episode_bootstrap_intervals.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    PrecisionRecallDisplay.from_predictions(actual,probability,ax=axes[0],name='Frozen county-context forest')
    axes[0].axhline(actual.mean(),color='gray',linestyle='--',label=f'Prevalence ({actual.mean():.3f})')
    axes[0].legend(fontsize=8)
    axes[0].set_title('2025 separate temporal evaluation')
    ConfusionMatrixDisplay.from_predictions(actual,predicted,labels=[0,1],display_labels=['Low impact','High impact'],
        ax=axes[1],colorbar=False,cmap='Blues',values_format='d')
    axes[1].set_title(f'Frozen cutoff = {cutoff:.2f}')
    fig.tight_layout()
    fig.savefig(OUT/'evaluation_2025.png',dpi=170)
    plt.close(fig)
    if digest(model_path)!=model_hash:
        raise ValueError('Model file was modified during evaluation.')
    status=dict(status='Separate 2025 temporal evaluation completed; research model, not operationally validated',
        test_year=2025,model_sha256_before=model_hash,model_sha256_after=digest(model_path),
        model_unchanged=True,no_refit=True,no_threshold_tuning=True,cutoff=cutoff,
        test_plan_sha256=digest(OUT/'test_plan.json'),source_sha256=manifest['sha256'],
        source_manifest='data/test_2025_manifest.json',
        prior_exposure=plan['prior_exposure'],cohort_note=audit_info['cohort_note'],metrics_file='results/wind/test_2025/metrics.csv')
    (OUT/'evaluation_status.json').write_text(json.dumps(status,indent=2))
    evaluated=dict(bundle)
    evaluated['evaluation']=status
    evaluated['note']='Separate 2025 temporal evaluation completed without refit or cutoff tuning. Scores remain uncalibrated.'
    annotated_path=ROOT/'models/wind/evaluated_candidate.joblib'
    joblib.dump(evaluated,annotated_path,compress=3)
    loaded=joblib.load(annotated_path)
    if not np.allclose(loaded['model'].predict_proba(data[features])[:
        ,1],probability,rtol=0,atol=1e-12):
        raise ValueError('Annotated saved model failed test-score reproduction.')
    print(json.dumps(audit_info,indent=2))
    print(metrics.to_string(index=False))
    print('Original model unchanged; no refit or threshold tuning. Annotated saved model reproduced all test scores.')

if __name__=='__main__':
    main()
