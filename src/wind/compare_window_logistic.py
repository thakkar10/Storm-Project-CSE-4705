"""Secondary check: does a regularized classifier generalize better with the same summaries?"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import average_precision_score,precision_score,recall_score,f1_score,confusion_matrix
from wind_model import prepare_features,TIME_FEATURES,CONTEXT_FEATURES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/wind/window_experiment'
VARIANTS=[('County context only',None),('Original point gust','GUST_POINT_MPS'),
          ('Area maximum: 10 km','GUST_AREA_MAX10KM_MPS'),('Time maximum: three hourly forecasts','GUST_TIME_MAX3H_MPS'),
          ('Area and time maximum','GUST_AREA_TIME_MAX10KM_3H_MPS')]


def main():
    data=pd.read_csv(OUT/'full_window_features.csv')
    data=prepare_features(data[data.WINDOW_STATUS.eq('matched')&data.HIGH_IMPACT.notna()])
    train=data[data.YEAR.eq(2021)]
    valid=data[data.YEAR.eq(2022)]
    y=valid.HIGH_IMPACT.astype(int).to_numpy()
    rows=[]
    predictions=valid[['EVENT_ID','EPISODE_ID','HIGH_IMPACT']].reset_index(drop=True).copy()
    scores_all={}
    for index,(name,feature) in enumerate(VARIANTS):
        numeric=TIME_FEATURES+CONTEXT_FEATURES+([feature] if feature else [])
        prep=ColumnTransformer([
            ('state',OneHotEncoder(handle_unknown='ignore'),['STATE']),
            ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),numeric)])
        model=Pipeline([('prepare',prep),('classifier',LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42))])
        model.fit(train[['STATE']+numeric],train.HIGH_IMPACT.astype(int))
        score=model.predict_proba(valid[['STATE']+numeric])[:,1]
        predicted=score>=.55
        scores_all[index]=score
        tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
        rows.append(dict(Model_index=index,Representation=name,Classifier='Balanced logistic regression',
            Train_records=len(train),Train_high_impact=int(train.HIGH_IMPACT.sum()),Validation_records=len(valid),Validation_high_impact=int(y.sum()),
            Threshold=.55,Average_precision=average_precision_score(y,score),Precision=precision_score(y,predicted,zero_division=0),
            Recall=recall_score(y,predicted),Macro_F1=f1_score(y,predicted,average='macro'),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
        predictions[f'model_{index}_score']=score
    pd.DataFrame(rows).to_csv(OUT/'logistic_validation_comparison.csv',index=False)
    predictions.to_csv(OUT/'logistic_validation_predictions.csv.gz',index=False,compression='gzip')
    rng=np.random.default_rng(42)
    groups=[g.index.to_numpy() for _,g in predictions.groupby('EPISODE_ID',sort=True)]
    boot=[]
    for rep in range(500):
        indices=np.concatenate([groups[i] for i in rng.integers(0,len(groups),size=len(groups))])
        if np.unique(y[indices]).size!=2:
            continue
        ap={i:average_precision_score(y[indices],s[indices]) for i,s in scores_all.items()}
        row={'Replicate':rep}
        for i in range(5):
            row[f'AP_{i}']=ap[i]
            if i>0:
                row[f'Difference_{i}_vs_county']=ap[i]-ap[0]
            if i>1:
                row[f'Difference_{i}_vs_point']=ap[i]-ap[1]
        boot.append(row)
    boot=pd.DataFrame(boot)
    boot.to_csv(OUT/'logistic_episode_bootstrap.csv',index=False)
    intervals=[]
    for field in boot.columns.drop('Replicate'):
        low,high=boot[field].quantile([.025,.975])
        intervals.append(dict(Quantity=field,Lower_95=float(low),Upper_95=float(high)))
    pd.DataFrame(intervals).to_csv(OUT/'logistic_episode_bootstrap_intervals.csv',index=False)
    (OUT/'logistic_protocol.json').write_text(json.dumps(dict(purpose='Secondary fixed regularization check motivated by the diagnosed training/generalization gap',
        C=1,class_weight='balanced',max_iter=2000,random_state=42,cutoff=.55,
        preprocessing='Training-only median imputation, scaling, and categorical encoding',
        search=False,test_2025_used=False,status='Follow-up development; not an independently tested replacement'),indent=2))
    print('SECONDARY LOGISTIC COMPARISON')
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    main()
