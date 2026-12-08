"""Summarize development scores, cutoff tradeoffs, and paired episode-bootstrap uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, confusion_matrix


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast-file',type=Path,required=True)
    parser.add_argument('--bootstrap',type=int,default=500)
    args=parser.parse_args()
    if args.bootstrap < 1:
        parser.error('--bootstrap must be positive')
    folder=args.forecast_file.parent
    prefix=args.forecast_file.stem+'_'
    predictions_path=folder/(prefix+'validation_predictions_2022.csv.gz')
    metrics_path=folder/(prefix+'feature_comparison_2022.csv')
    predictions=pd.read_csv(predictions_path)
    metrics=pd.read_csv(metrics_path)
    actual=predictions.HIGH_IMPACT.astype(int).to_numpy()
    candidates=metrics.iloc[1:].copy()
    # Criterion fixed before the larger sample's results are examined.
    selected_index=int(candidates.Average_precision.idxmax())
    selected_score=predictions[f'model_{selected_index}_score'].to_numpy()
    threshold_rows=[]
    for index,row in candidates.iterrows():
        scores=predictions[f'model_{index}_score'].to_numpy()
        for cutoff in np.round(np.arange(.05,1,.05),2):
            predicted=(scores>=cutoff).astype(int)
            tn,fp,fn,tp=confusion_matrix(actual,predicted,labels=[0,1]).ravel()
            threshold_rows.append(dict(Model_index=int(index),Model=row.Model,Cutoff=float(cutoff),
                Precision=precision_score(actual,predicted,zero_division=0),
                Recall=recall_score(actual,predicted,zero_division=0),
                Macro_F1=f1_score(actual,predicted,average='macro'),
                High_impact_F1=f1_score(actual,predicted,zero_division=0),
                TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
    thresholds=pd.DataFrame(threshold_rows)
    thresholds.to_csv(folder/(prefix+'cutoff_tradeoffs_2022.csv'),index=False)
    selection=thresholds[thresholds.Model_index.eq(selected_index)].sort_values(
        ['Macro_F1','Recall','Cutoff'],ascending=[False,False,True]).iloc[0]
    groups=[group.index.to_numpy() for _,group in predictions.groupby('EPISODE_ID',sort=True)]
    rng=np.random.default_rng(42)
    bootstrap_rows=[]
    for iteration in range(args.bootstrap):
        indices=np.concatenate([groups[i] for i in rng.integers(0,len(groups),size=len(groups))])
        truth=actual[indices]
        if np.unique(truth).size<2:
            continue
        scores={index:average_precision_score(truth,predictions[f'model_{index}_score'].to_numpy()[indices]) for index in [1,2,3]}
        bootstrap_rows.append(dict(Replicate=iteration,State_time_AP=scores[1],County_AP=scores[2],
                                  Gust_AP=scores[3],Gust_minus_county_AP=scores[3]-scores[2],
                                  Gust_minus_state_time_AP=scores[3]-scores[1]))
    boot=pd.DataFrame(bootstrap_rows)
    boot.to_csv(folder/(prefix+'episode_bootstrap_2022.csv'),index=False)
    intervals=[]
    for field in boot.columns.drop('Replicate'):
        low,high=boot[field].quantile([.025,.975])
        intervals.append(dict(Quantity=field,Lower_95=float(low),Upper_95=float(high),
                              Valid_replicates=len(boot),Requested_replicates=args.bootstrap))
    pd.DataFrame(intervals).to_csv(folder/(prefix+'episode_bootstrap_intervals_2022.csv'),index=False)
    source=pd.read_csv(args.forecast_file,dtype={'COUNTY_FIPS':str})
    validation=source[source.YEAR.eq(2022)&source.STATUS.eq('matched')].merge(
        predictions[['EVENT_ID',f'model_{selected_index}_score']],on='EVENT_ID',validate='one_to_one')
    validation['PREDICTED_HIGH_IMPACT']=(validation[f'model_{selected_index}_score']>=selection.Cutoff).astype(int)
    validation['ERROR_TYPE']=np.select([
        validation.HIGH_IMPACT.eq(1)&validation.PREDICTED_HIGH_IMPACT.eq(0),
        validation.HIGH_IMPACT.eq(0)&validation.PREDICTED_HIGH_IMPACT.eq(1)],
        ['Missed high impact','False alarm'],default='Correct')
    validation.to_csv(folder/(prefix+'validation_errors_2022.csv.gz'),index=False,compression='gzip')
    chosen_name=metrics.loc[selected_index,'Model']
    decision=dict(status='Validation-selected candidate only; no fresh test evaluation yet',
        training_year=2021,validation_year=2022,model_selection='Highest validation average precision among the three fixed random forests; first listed wins an exact tie',
        cutoff_selection='Highest validation macro-F1 on cutoffs 0.05 through 0.95 by 0.05; ties use higher recall then lower cutoff',
        model_index=selected_index,model_name=chosen_name,cutoff=float(selection.Cutoff),
        validation_average_precision=float(metrics.loc[selected_index,'Average_precision']),
        validation_macro_f1=float(selection.Macro_F1),validation_recall=float(selection.Recall),
        bootstrap='Paired resampling of validation EPISODE_ID groups; percentile intervals are exploratory and unadjusted for model selection',
        source_file=args.forecast_file.name,source_sha256=sha(args.forecast_file),
        predictions_sha256=sha(predictions_path),
        forest_parameters=dict(n_estimators=200,max_depth=12,min_samples_leaf=10,class_weight='balanced',random_state=42),
        original_2024_status='Already examined; cannot serve as a fresh test of this extension',
        deployment='Not a calibrated or operational warning model')
    (folder/(prefix+'validation_selection.json')).write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision,indent=2))
    print(pd.DataFrame(intervals).to_string(index=False))

if __name__=='__main__':main()
