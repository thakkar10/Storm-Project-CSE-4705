"""Shared feature preparation and fixed classifier settings for the wind experiments."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TIME_FEATURES=['MONTH_SIN','MONTH_COS','HOUR_SIN','HOUR_COS']
CONTEXT_FEATURES=['LOG_POPULATION_2019','LOG_HOUSING_UNITS_2019']
FEATURE_SETS={1:TIME_FEATURES,2:TIME_FEATURES+CONTEXT_FEATURES,
              3:TIME_FEATURES+CONTEXT_FEATURES+['FORECAST_GUST_MPS']}


def prepare_features(data):
    data=data.copy()
    month=data['MONTH'] if 'MONTH' in data else data.BEGIN_YEARMONTH%100
    hour=data['HOUR'] if 'HOUR' in data else data.BEGIN_TIME//100
    if not month.between(1,12).all() or not hour.between(0,23).all() or not (month%1).eq(0).all() or not (hour%1).eq(0).all():
        raise ValueError('Month and hour must be integers in 1–12 and 0–23.')
    for name,values,period,offset in [('MONTH',month,12,1),('HOUR',hour,24,0)]:
        data[name+'_SIN']=np.sin(2*np.pi*(values-offset)/period)
        data[name+'_COS']=np.cos(2*np.pi*(values-offset)/period)
    for field in ['POPULATION_2019','HOUSING_UNITS_2019']:
        if field not in data:data[field]=np.nan
        if (data[field].dropna()<0).any() or np.isinf(data[field].dropna()).any():
            raise ValueError('County totals must be nonnegative finite values or missing.')
        data['LOG_'+field]=np.log1p(data[field])
    if 'FORECAST_GUST_MPS' in data:
        known=data.FORECAST_GUST_MPS.dropna()
        if not known.between(0,150).all():raise ValueError('Gust must be in m/s within 0–150, or missing.')
    return data


def build_model(numeric,dummy=False):
    prep=ColumnTransformer([
        ('state',OneHotEncoder(handle_unknown='ignore'),['STATE']),
        ('numeric',SimpleImputer(strategy='median',add_indicator=True),numeric),
    ])
    classifier=(DummyClassifier(strategy='most_frequent') if dummy else
                RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_leaf=10,
                    class_weight='balanced',random_state=42,n_jobs=-1))
    return Pipeline([('prepare',prep),('classifier',classifier)])
