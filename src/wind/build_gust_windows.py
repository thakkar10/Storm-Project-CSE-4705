"""Build 10-km and three-hour gust summaries from the same pre-event forecast run."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
import httpx
import numpy as np
import pandas as pd
import match_forecast_gusts as archive

OUT=archive.OUT/'window_experiment'
SOURCE=archive.OUT/'grib_forecast_1000_per_year.csv'
RADIUS_M=10000
XS=YS=TIME_META=FIELD_META=None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize_grid(source):
    """Read one actual archive schema; validate each run's time axis and baseline point later."""
    global XS,YS,TIME_META,FIELD_META
    first=source[source.ZARR_CHUNK_URL.notna()].iloc[0]
    run=pd.Timestamp(first.MODEL_RUN_UTC)
    group=archive.ZARR+run.strftime('sfc/%Y%m%d/%Y%m%d_%Hz_fcst.zarr/surface/GUST')
    meta=archive.metadata(group+'/.zmetadata')['metadata']
    XS,_=archive.vector(group,'projection_x_coordinate',meta)
    YS,_=archive.vector(group,'projection_y_coordinate',meta)
    TIME_META=meta['time/.zarray']
    FIELD_META=meta['surface/GUST/.zarray']
    if len(XS)!=1799 or len(YS)!=1059 or not np.allclose(np.diff(XS),3000) or not np.allclose(np.diff(YS),3000):
        raise ValueError('Unexpected fixed HRRR grid')
    if FIELD_META['dtype']!='<f2' or meta['surface/GUST/.zattrs']['units']!='m s-1' or FIELD_META['chunks'][1:]!=[150,150]:
        raise ValueError('Unexpected surface GUST schema')
    if meta['time/.zattrs']['units']!='hours since 1970-01-01' or TIME_META['dtype']!='<f8':
        raise ValueError('Unexpected forecast time encoding')
    return dict(reference_group=group,field_dtype=FIELD_META['dtype'],time_dtype=TIME_META['dtype'],
                grid_shape=[len(YS),len(XS)],chunk_shape_yx=[150,150],
                checks='Each forecast run time array is read and matched to actual valid hours; each extracted baseline point must exactly reproduce the prior independent match.')


def extract(row):
    result=dict(EVENT_ID=int(row.EVENT_ID),YEAR=int(row.YEAR),WINDOW_STATUS='error')
    try:
        run=pd.Timestamp(row.MODEL_RUN_UTC)
        anchor=pd.Timestamp(row.VALID_UTC)
        cutoff=pd.Timestamp(row.PREDICTION_CUTOFF_UTC)
        valid_hours=[anchor+pd.Timedelta(hours=offset) for offset in [-1,0,1]]
        # One public inventory request checks actual timestamps for all three original files.
        prefix=run.strftime('hrrr.%Y%m%d/conus/hrrr.t%Hz.wrfsfcf')
        listing_url=archive.GRIB+'?'+urlencode({'list-type':'2','prefix':prefix,'max-keys':200})
        listing,listing_info=archive.fetch(listing_url)
        tree=ET.fromstring(listing)
        if tree.findtext('{*}IsTruncated')!='false':
            raise ValueError('Source inventory was truncated')
        availability={node.findtext('{*}Key'):pd.Timestamp(node.findtext('{*}LastModified')) for node in tree.findall('{*}Contents')}
        original=[]
        for valid in valid_hours:
            lead=int((valid-run).total_seconds()//3600)
            key=prefix+f'{lead:02d}.grib2'
            if key not in availability or not run<=availability[key]<=cutoff:
                raise ValueError(f'Forecast hour {lead} not verified available before cutoff')
            original.append(dict(key=key,last_modified=availability[key].isoformat(),valid_utc=valid.isoformat()))
        group=archive.ZARR+run.strftime('sfc/%Y%m%d/%Y%m%d_%Hz_fcst.zarr/surface/GUST')
        time_bytes,time_info=archive.fetch(group+'/time/0')
        times=archive.decode(time_bytes,TIME_META)
        if len(times) not in [18,48]:
            raise ValueError('Unexpected forecast-hour count')
        expected=np.array([(run+pd.Timedelta(hours=i)-pd.Timestamp('1970-01-01',tz='UTC')).total_seconds()/3600 for i in range(1,len(times)+1)])
        if not np.array_equal(times,expected):
            raise ValueError('Run time axis does not follow verified F01..F18/F48 archive layout')
        indices=[]
        for valid in valid_hours:
            value=(valid-pd.Timestamp('1970-01-01',tz='UTC')).total_seconds()/3600
            found=np.flatnonzero(times==value)
            if len(found)!=1:
                raise ValueError('Requested valid hour absent from time coordinates')
            indices.append(int(found[0]))
        x,y=archive.PROJECT.transform(float(row.BEGIN_LON),float(row.BEGIN_LAT))
        ix=int(np.abs(XS-x).argmin())
        iy=int(np.abs(YS-y).argmin())
        if np.hypot(XS[ix]-x,YS[iy]-y)>2200:
            raise ValueError('Grid point too distant')
        # Include grid centers inside a true 10-km disk around the event location.
        x_indices=np.flatnonzero(np.abs(XS-x)<=RADIUS_M)
        y_indices=np.flatnonzero(np.abs(YS-y)<=RADIUS_M)
        if x-RADIUS_M<XS[0] or x+RADIUS_M>XS[-1] or y-RADIUS_M<YS[0] or y+RADIUS_M>YS[-1]:
            raise ValueError('Full neighborhood is outside the model grid')
        yy,xx=np.meshgrid(y_indices,x_indices,indexing='ij')
        inside=(XS[xx]-x)**2+(YS[yy]-y)**2<=RADIUS_M**2
        points=list(zip(yy[inside].tolist(),xx[inside].tolist()))
        chunks={}
        sources=[]
        for gy,gx in points+[(iy,ix)]:
            key=(gy//150,gx//150)
            if key in chunks:
                continue
            url=group+f'/surface/GUST/0.{key[0]}.{key[1]}'
            payload,info=archive.fetch(url)
            values=archive.decode(payload,FIELD_META)
            if values.size!=len(times)*150*150:
                raise ValueError('Gust chunk shape differs from the actual time axis')
            chunks[key]=values.reshape(len(times),150,150)
            sources.append(dict(url=url,sha256=info['sha256']))
        def cell(gy,gx):
            return chunks[(gy//150,gx//150)][indices,gy%150,gx%150].astype(float)
        point=cell(iy,ix)
        area=np.array([cell(gy,gx) for gy,gx in points]).T
        if not np.isfinite(area).all() or (area<0).any() or (area>150).any():
            raise ValueError('Invalid gust within requested neighborhood')
        if point[1]!=float(row.FORECAST_GUST_MPS):
            raise ValueError('Baseline point does not exactly reproduce the saved original gust')
        result.update(WINDOW_STATUS='matched',GUST_POINT_MPS=float(point[1]),
            GUST_AREA_MAX10KM_MPS=float(area[1].max()),GUST_TIME_MAX3H_MPS=float(point.max()),
            GUST_AREA_TIME_MAX10KM_3H_MPS=float(area.max()),GRID_POINTS_10KM=len(points),
            WINDOW_START_UTC=valid_hours[0].isoformat(),WINDOW_END_UTC=valid_hours[-1].isoformat(),
            SOURCE_FORECASTS_JSON=json.dumps(original),SOURCE_CHUNKS_JSON=json.dumps(sources),
            SOURCE_LIST_SHA256=listing_info['sha256'],TIME_COORDINATE_SHA256=time_info['sha256'])
    except Exception as error:
        result['WINDOW_ERROR']=f'{type(error).__name__}: {error}'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,help='Small extraction smoke check; does not run model comparisons.')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    archive.HTTP=httpx.Client(timeout=30,limits=httpx.Limits(max_connections=4,max_keepalive_connections=4))
    source=pd.read_csv(SOURCE,dtype={'COUNTY_FIPS':str})
    source=source[source.STATUS.eq('matched')&source.HIGH_IMPACT.notna()].copy()
    if not source.YEAR.isin([2021,2022]).all():
        raise ValueError('Development years only')
    schema=initialize_grid(source)
    tag=f'smoke_{args.limit}' if args.limit else 'full'
    if args.limit:
        source=source.head(args.limit)
    matches_file=OUT/(tag+'_window_matches.csv')
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(SOURCE),
        radius_m=RADIUS_M,valid_hour_offsets=[-1,0,1],forecast_run='Unchanged from the original matched event',
        cutoff='Same six-hour cutoff; all three original forecast files must have been archived by that cutoff',
        schema=schema,variants=['County context only','Original point gust','10-km maximum at original hour','Nearest-point maximum across three valid hours','10-km maximum across three valid hours'],
        forest_settings='Same 200-tree, depth-12, leaf-10 balanced forest; no radius/window/hyperparameter search',
        primary_comparison='Average precision on identical successfully matched 2022 validation records',
        status='Follow-up development after the 2025 failure was inspected; no modified model is tested on 2025')
    plan_path=OUT/(tag+'_window_plan.json')
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan,indent=2))
    else:
        prior=json.loads(plan_path.read_text())
        if prior['source_sha256']!=plan['source_sha256']:
            raise ValueError('Original dataset changed')
    prior={}
    if matches_file.exists():
        old=pd.read_csv(matches_file)
        prior={int(r['EVENT_ID']):r for r in old[old.WINDOW_STATUS.eq('matched')].to_dict('records')}
    results=[prior[int(row.EVENT_ID)] for row in source.itertuples(index=False) if int(row.EVENT_ID) in prior]
    pending=[row for row in source.itertuples(index=False) if int(row.EVENT_ID) not in prior]
    print(f'{len(results)} completed window matches reused; {len(pending)} events to process.',flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(extract,row) for row in pending]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results)%25==0 or len(results)==len(source):
                pd.DataFrame(results).to_csv(matches_file,index=False)
                print(f'{len(results)}/{len(source)} processed; {sum(r["WINDOW_STATUS"]=="matched" for r in results)} matched',flush=True)
    archive.HTTP.close()
    matches=pd.DataFrame(results)
    matches.to_csv(matches_file,index=False)
    joined=source.merge(matches.drop(columns='YEAR'),on='EVENT_ID',validate='one_to_one')
    joined.to_csv(OUT/(tag+'_window_features.csv'),index=False)
    joined.groupby(['YEAR','WINDOW_STATUS']).agg(Records=('EVENT_ID','size'),High_impact=('HIGH_IMPACT','sum')).to_csv(OUT/(tag+'_window_coverage.csv'))
    print(matches.WINDOW_STATUS.value_counts().to_string())
    if 'WINDOW_ERROR' in matches:
        print(matches.WINDOW_ERROR.value_counts().head().to_string())

if __name__=='__main__':
    main()
