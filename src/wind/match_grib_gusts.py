"""Expand the gust sample using byte ranges from the original NOAA GRIB files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import threading
import httpx
import numpy as np
import pandas as pd
import eccodes as ec
import match_forecast_gusts as archive

DECODE_LOCK = threading.Lock()


def event_timing(row):
    local = pd.to_datetime(row.BEGIN_DATE_TIME, format='%d-%b-%y %H:%M:%S')
    zone = re.fullmatch(r'[A-Z]+([+-]\d+)', row.CZ_TIMEZONE)
    if zone is None:
        raise ValueError('Unrecognized NOAA fixed-offset timezone')
    event = (local - pd.Timedelta(hours=int(zone.group(1)))).tz_localize('UTC')
    cutoff = event - pd.Timedelta(hours=6)
    run = (cutoff - pd.Timedelta(hours=2)).floor('h')
    valid = event.floor('h')
    return event, cutoff, run, valid


def extract(row):
    result = dict(EVENT_ID=int(row.EVENT_ID), YEAR=int(row.YEAR), STATUS='error', EXTRACTION='NOAA GRIB byte range')
    try:
        event, cutoff, run, valid = event_timing(row)
        lead = int((valid-run).total_seconds() // 3600)
        url = archive.GRIB + run.strftime('hrrr.%Y%m%d/conus/hrrr.t%Hz.wrfsfcf') + f'{lead:02d}.grib2'
        result.update(EVENT_UTC=event.isoformat(), PREDICTION_CUTOFF_UTC=cutoff.isoformat(),
            MODEL_RUN_UTC=run.isoformat(), VALID_UTC=valid.isoformat(), LEAD_HOURS=lead, SOURCE_GRIB_URL=url)
        # Fetch the small message inventory, then only the surface GUST message.
        inventory, index_info = archive.fetch(url + '.idx')
        lines = inventory.decode().splitlines()
        positions = [i for i, line in enumerate(lines) if ':GUST:surface:' in line]
        if len(positions) != 1 or positions[0] + 1 >= len(lines):
            raise ValueError('Expected one surface gust message with a following byte offset')
        i = positions[0]
        start = int(lines[i].split(':')[1]); end = int(lines[i+1].split(':')[1])-1
        payload, source_info = archive.fetch(url, byte_range=f'{start}-{end}')
        published = pd.Timestamp(parsedate_to_datetime(source_info['last_modified']))
        result['SOURCE_LAST_MODIFIED_UTC'] = published.isoformat()
        if not run <= published <= cutoff:
            raise ValueError('Original forecast publication was not verified before cutoff')
        # Serial decoding avoids sharing ecCodes' native state between threads.
        with DECODE_LOCK:
            handle = ec.codes_new_from_message(payload)
            try:
                parameter = tuple(ec.codes_get(handle, key) for key in ['discipline', 'parameterCategory', 'parameterNumber'])
                if parameter != (0, 2, 22) or ec.codes_get(handle, 'typeOfLevel') != 'surface':
                    raise ValueError('Downloaded message is not surface wind gust')
                if ec.codes_get(handle, 'units') not in ['m s**-1', 'm s-1']:
                    raise ValueError('Unexpected GRIB gust units')
                reference = pd.to_datetime(f'{ec.codes_get(handle,"dataDate"):08d}{ec.codes_get(handle,"dataTime"):04d}',format='%Y%m%d%H%M',utc=True)
                stored_valid = pd.to_datetime(f'{ec.codes_get(handle,"validityDate"):08d}{ec.codes_get(handle,"validityTime"):04d}',format='%Y%m%d%H%M',utc=True)
                if reference != run or stored_valid != valid or int(ec.codes_get(handle, 'endStep')) != lead:
                    raise ValueError('GRIB initialization/valid time does not match requested forecast')
                # Use the grid's encoded projection and first point, rather than hard-coded origins.
                if ec.codes_get(handle, 'gridType') != 'lambert' or int(ec.codes_get(handle,'iScansNegatively')) or not int(ec.codes_get(handle,'jScansPositively')) or int(ec.codes_get(handle,'jPointsAreConsecutive')):
                    raise ValueError('Unexpected HRRR grid or scanning order')
                nx, ny = int(ec.codes_get(handle,'Nx')), int(ec.codes_get(handle,'Ny'))
                lon0 = float(ec.codes_get(handle,'longitudeOfFirstGridPointInDegrees'))
                lat0 = float(ec.codes_get(handle,'latitudeOfFirstGridPointInDegrees'))
                x0, y0 = archive.PROJECT.transform(lon0, lat0)
                dx, dy = float(ec.codes_get(handle,'DxInMetres')), float(ec.codes_get(handle,'DyInMetres'))
                x, y = archive.PROJECT.transform(float(row.BEGIN_LON),float(row.BEGIN_LAT))
                ix, iy = int(np.rint((x-x0)/dx)), int(np.rint((y-y0)/dy))
                if not 0 <= ix < nx or not 0 <= iy < ny:
                    raise ValueError('Outside HRRR grid')
                distance = float(np.hypot(x0+ix*dx-x,y0+iy*dy-y))
                if distance > 2200:
                    raise ValueError('Grid point more than 2.2 km away')
                gust = float(ec.codes_get_double_element(handle, 'values', iy*nx+ix))
                if not np.isfinite(gust) or not 0 <= gust <= 150:
                    raise ValueError('Invalid gust value')
            finally:
                ec.codes_release(handle)
        # Match the float16 precision used by the initial Zarr pilot.
        result.update(STATUS='matched',FORECAST_GUST_MPS=float(np.float16(gust)),
            GRID_DISTANCE_M=distance, GRIB_BYTE_RANGE=f'{start}-{end}',
            GRIB_MESSAGE_SHA256=source_info['sha256'], GRIB_MESSAGE_BYTES=len(payload),
            INDEX_SHA256=index_info['sha256'])
    except Exception as error:
        result['ERROR'] = f'{type(error).__name__}: {error}'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-year',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--verify-pilot',action='store_true',help='Independently decode the first five events per year from GRIB.')
    args=parser.parse_args()
    if args.per_year<1 or not 1<=args.workers<=2:
        parser.error('Use positive sample size and one or two workers.')
    archive.CACHE.mkdir(parents=True,exist_ok=True)
    archive.HTTP=httpx.Client(timeout=30,limits=httpx.Limits(max_connections=4,max_keepalive_connections=4),headers={'User-Agent':'CSE4705-StormResearch/1.0'})
    source=pd.read_csv(archive.OUT/'thunderstorm_wind_county_context.csv',dtype={'COUNTY_FIPS':str})
    eligible=source[source.YEAR.isin([2021,2022]) & source.HIGH_IMPACT.notna() & source.BEGIN_LAT.between(24,50) & source.BEGIN_LON.between(-125,-66)].copy()
    eligible['SAMPLE_KEY']=eligible.EVENT_ID.map(lambda n:hashlib.sha256(f'42:{n}'.encode()).hexdigest())
    sample=eligible.sort_values('SAMPLE_KEY').groupby('YEAR',group_keys=False).head(args.per_year)
    if sample.groupby('YEAR').size().to_dict()!={2021:args.per_year,2022:args.per_year}:
        raise ValueError('Insufficient eligible events')
    prefix=f'grib_forecast_{args.per_year}_per_year'
    path=archive.OUT/(prefix+'_matches.csv')
    config=dict(sample_per_year=args.per_year,training_year=2021,validation_year=2022,
        sampling='SHA256 order of 42:event_id, natural prevalence; same sample rule as Zarr pilot',
        cutoff_hours_before_event=6,extra_model_age_hours=2,quantization='float16 to match Zarr pilot',
        source=archive.GRIB,availability='Original GRIB GET Last-Modified must lie between model initialization and prediction cutoff',
        forecast_valid_time='Whole hour preceding reported event UTC',
        limitations=['Event occurrence, time, and location assumed known retrospectively.','Development validation only. 2024 was already examined.','S3 metadata is not a full dissemination log.'])
    path.with_suffix('.json').write_text(json.dumps(config,indent=2))
    reuse={}
    if not args.verify_pilot:
        files=[archive.OUT/'forecast_matches_250_per_year.csv',path]
        files+=sorted((archive.CACHE/'interrupted_bulk_runs').rglob('forecast_matches_500_per_year.csv'))
        for file in files:
            if file.exists():
                old=pd.read_csv(file)
                for record in old.loc[old.STATUS.eq('matched')].to_dict('records'):
                    reuse[int(record['EVENT_ID'])]=record
    results=[];pending=[]
    for row in sample.itertuples(index=False):
        saved=reuse.get(int(row.EVENT_ID))
        if saved:
            event,cutoff,run,valid=event_timing(row)
            if (pd.Timestamp(saved['PREDICTION_CUTOFF_UTC'])!=cutoff or pd.Timestamp(saved['MODEL_RUN_UTC'])!=run or pd.Timestamp(saved['VALID_UTC'])!=valid or not run<=pd.Timestamp(saved['SOURCE_LAST_MODIFIED_UTC'])<=cutoff):
                raise ValueError('Cached match timing is incompatible')
            saved['EXTRACTION']=saved.get('EXTRACTION','Reused verified Zarr match')
            results.append(saved)
        else:
            pending.append(row)
    print(f'{len(results)} verified cached matches reused; {len(pending)} events need GRIB matching.',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(extract,row) for row in pending]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results)%25==0 or len(results)==len(sample):
                pd.DataFrame(results).to_csv(path,index=False)
                print(f'{len(results)}/{len(sample)} complete; {sum(r["STATUS"]=="matched" for r in results)} matched',flush=True)
    archive.HTTP.close()
    matches=pd.DataFrame(results)
    matches.to_csv(path,index=False)
    joined=sample.drop(columns='SAMPLE_KEY').merge(matches.drop(columns='YEAR'),on='EVENT_ID',validate='one_to_one')
    joined.to_csv(archive.OUT/(prefix+'.csv'),index=False)
    joined.groupby(['YEAR','STATUS']).agg(Records=('EVENT_ID','size'),High_impact=('HIGH_IMPACT','sum')).to_csv(archive.OUT/(prefix+'_coverage.csv'))
    print(joined.groupby(['YEAR','STATUS']).size().to_string())
    if 'ERROR' in matches:print(matches.ERROR.value_counts().head().to_string())

if __name__=='__main__':main()
