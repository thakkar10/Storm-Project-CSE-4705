"""Match a reproducible sample to pre-event HRRR forecasts, without full-grid downloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import httpx
import json
import os
from pathlib import Path
import re
import time
import threading
import numpy as np
import pandas as pd
from numcodecs import get_codec
from pyproj import CRS, Transformer

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('WIND_RESULTS_DIR', ROOT / 'results/wind'))
CACHE = ROOT / 'data/weather_cache'
ZARR = 'https://hrrrzarr.s3.amazonaws.com/'
GRIB = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/'
PROJECTION = CRS.from_proj4('+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=262.5 +a=6371229 +b=6371229 +units=m')
PROJECT = Transformer.from_crs('EPSG:4326', PROJECTION, always_xy=True)
HTTP = None
REQUEST_LOCK = threading.Lock()
LAST_REQUEST = 0.0

def fetch(url, head=False, byte_range=None):
    """Cache exact bytes and headers so a completed pilot can run offline."""
    global LAST_REQUEST
    key = hashlib.sha256((('HEAD ' if head else 'GET ') + url + (f' RANGE {byte_range}' if byte_range else '')).encode()).hexdigest()
    path = CACHE / key
    meta = CACHE / (key + '.json')
    if meta.exists() and (head or path.exists()):
        return (b'' if head else path.read_bytes()), json.loads(meta.read_text())
    for attempt in range(3):
        try:
            with REQUEST_LOCK:
                delay = 0.5 - (time.monotonic() - LAST_REQUEST)
                if delay > 0:
                    time.sleep(delay)
                LAST_REQUEST = time.monotonic()
            response = HTTP.request('HEAD' if head else 'GET', url,
                                    headers={'Range': f'bytes={byte_range}'} if byte_range else None)
            response.raise_for_status()
            break
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError) as error:
            retryable = not isinstance(error, httpx.HTTPStatusError) or error.response.status_code in [429, 500, 502, 503, 504]
            if not retryable or attempt == 2:
                raise
            retry_after = response.headers.get('Retry-After') if isinstance(error, httpx.HTTPStatusError) else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 5 * (attempt + 1)
            if delay > 30:
                raise RuntimeError('Server requested a longer pause; retry this cached run later.') from error
            time.sleep(delay)
    if byte_range and (response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {byte_range}/')):
        raise ValueError('Server did not honor the requested byte range.')
    payload = b'' if head else response.content
    info = {'url': url, 'last_modified': response.headers.get('Last-Modified'),
            'etag': response.headers.get('ETag'), 'bytes': len(payload),
            'content_range': response.headers.get('Content-Range'),
            'retrieved_utc': datetime.now(timezone.utc).isoformat(),
            'sha256': hashlib.sha256(payload).hexdigest()}
    # Each URL has an independent cache entry; replace files atomically.
    import tempfile
    for target, content in [(path, payload), (meta, json.dumps(info).encode())]:
        if head and target == path:
            continue
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as stream:
            stream.write(content)
            temporary = stream.name
        os.replace(temporary, target)
    return payload, info

def metadata(url):
    return json.loads(fetch(url)[0])

def decode(payload, meta):
    if meta.get('filters'):
        raise ValueError('Unexpected Zarr filters; do not guess the encoding.')
    codec = meta.get('compressor')
    unpacked = get_codec(codec).decode(payload) if codec else payload
    return np.frombuffer(unpacked, dtype=meta['dtype'])

def vector(group, name, consolidated=None):
    url = group + '/' + name
    meta = consolidated[name + '/.zarray'] if consolidated else metadata(url + '/.zarray')
    attrs = consolidated[name + '/.zattrs'] if consolidated else metadata(url + '/.zattrs')
    if len(meta['shape']) != 1 or meta['chunks'][0] < meta['shape'][0]:
        raise ValueError('Expected a single coordinate chunk.')
    return decode(fetch(url + '/0')[0], meta)[:meta['shape'][0]], attrs

def one_event(row):
    result = dict(EVENT_ID=int(row.EVENT_ID), YEAR=int(row.YEAR), STATUS='error')
    try:
        local = pd.to_datetime(row.BEGIN_DATE_TIME, format='%d-%b-%y %H:%M:%S')
        match = re.fullmatch(r'[A-Z]+([+-]\d+)', row.CZ_TIMEZONE)
        if not match:
            raise ValueError('Unrecognized NOAA fixed-offset timezone')
        event = (local - pd.Timedelta(hours=int(match.group(1)))).tz_localize('UTC')
        cutoff = event - pd.Timedelta(hours=6)
        # Two additional hours allow model production before the six-hour cutoff.
        run = (cutoff - pd.Timedelta(hours=2)).floor('h')
        target = event.floor('h')
        lead = int((target-run).total_seconds() // 3600)
        group = ZARR + run.strftime('sfc/%Y%m%d/%Y%m%d_%Hz_fcst.zarr/surface/GUST')
        array_url = group + '/surface/GUST'
        grib_url = GRIB + run.strftime('hrrr.%Y%m%d/conus/hrrr.t%Hz.wrfsfcf') + f'{lead:02d}.grib2'
        result.update(EVENT_UTC=event.isoformat(), PREDICTION_CUTOFF_UTC=cutoff.isoformat(),
                      MODEL_RUN_UTC=run.isoformat(), VALID_UTC=target.isoformat(),
                      LEAD_HOURS=lead, SOURCE_GRIB_URL=grib_url)
        # The original GRIB object's Last-Modified is evidence of archival availability.
        _, original = fetch(grib_url, head=True)
        published = pd.Timestamp(parsedate_to_datetime(original['last_modified']))
        result['SOURCE_LAST_MODIFIED_UTC'] = published.isoformat()
        if not run <= published <= cutoff:
            raise ValueError('Original forecast publication was not verified before cutoff')
        consolidated = metadata(group + '/.zmetadata')['metadata']
        meta = consolidated['surface/GUST/.zarray']
        attrs = consolidated['surface/GUST/.zattrs']
        if attrs.get('units') != 'm s-1':
            raise ValueError('Unexpected gust units')
        xs, _ = vector(group, 'projection_x_coordinate', consolidated)
        ys, _ = vector(group, 'projection_y_coordinate', consolidated)
        periods, period_attrs = vector(group, 'forecast_period', consolidated)
        if period_attrs.get('units') != 'hours':
            raise ValueError(f'Unexpected forecast period units: {period_attrs}')
        indices = np.flatnonzero(periods == lead)
        if len(indices) != 1:
            raise ValueError('Requested forecast lead absent or duplicated')
        times, time_attrs = vector(group, 'time', consolidated)
        unit, origin = time_attrs['units'].split(' since ', 1)
        unit_map = {'hours': 'h', 'seconds': 's', 'nanoseconds': 'ns'}
        stored_valid = pd.Timestamp(origin).tz_localize('UTC') + pd.to_timedelta(float(times[indices[0]]), unit=unit_map[unit])
        if stored_valid != target:
            raise ValueError('Forecast valid-time coordinate mismatch')
        x, y = PROJECT.transform(float(row.BEGIN_LON), float(row.BEGIN_LAT))
        if not xs.min() <= x <= xs.max() or not ys.min() <= y <= ys.max():
            raise ValueError('Outside HRRR CONUS grid')
        ix, iy = int(np.abs(xs-x).argmin()), int(np.abs(ys-y).argmin())
        distance = float(np.hypot(xs[ix]-x, ys[iy]-y))
        if distance > 2200:
            raise ValueError('Nearest grid point unexpectedly distant')
        ct, cy, cx = meta['chunks']
        ti = int(indices[0])
        chunk_url = array_url + f'/{ti//ct}.{iy//cy}.{ix//cx}'
        payload, chunk_info = fetch(chunk_url)
        values = decode(payload, meta).reshape(meta['chunks'], order=meta['order'])
        gust = float(values[ti % ct, iy % cy, ix % cx])
        if not np.isfinite(gust) or gust == meta['fill_value'] or not 0 <= gust <= 150:
            raise ValueError('Invalid gust value')
        result.update(STATUS='matched', FORECAST_GUST_MPS=gust, GRID_DISTANCE_M=distance,
                      ZARR_CHUNK_URL=chunk_url, ZARR_CHUNK_SHA256=chunk_info['sha256'],
                      ZARR_CHUNK_BYTES=chunk_info['bytes'])
    except Exception as error:
        result['ERROR'] = f'{type(error).__name__}: {error}'
    return result

def main():
    global HTTP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-year', type=int, default=250)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.per_year < 1 or not 1 <= args.workers <= 8:
        parser.error('Use positive sample size and 1–8 workers.')
    HTTP = httpx.Client(timeout=30, limits=httpx.Limits(max_connections=2 * args.workers, max_keepalive_connections=2 * args.workers),
                        headers={'User-Agent': 'CSE4705-StormResearch/1.0'})
    CACHE.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(OUT / 'thunderstorm_wind_county_context.csv', dtype={'COUNTY_FIPS': str})
    # Sampling never balances or selects using the high/low outcome value.
    eligible = source[source.YEAR.isin([2021, 2022]) & source.HIGH_IMPACT.notna()
                      & source.BEGIN_LAT.between(24, 50) & source.BEGIN_LON.between(-125, -66)].copy()
    eligible['SAMPLE_KEY'] = eligible.EVENT_ID.map(lambda n: hashlib.sha256(f'42:{n}'.encode()).hexdigest())
    sample = eligible.sort_values('SAMPLE_KEY').groupby('YEAR', group_keys=False).head(args.per_year)
    if not sample.groupby('YEAR').size().eq(args.per_year).all():
        raise ValueError('Not enough eligible records')
    filename = OUT / f'forecast_matches_{args.per_year}_per_year.csv'
    config = dict(sample_per_year=args.per_year, seed=42, sampling='SHA256 order of 42:event_id; natural class distribution',
                  prediction_hours_before_event=6, additional_model_age_hours=2,
                  valid_time='Floor event UTC to preceding whole hour; instantaneous forecast gust at that hour',
                  source=ZARR, availability_check='Original NOAA GRIB S3 Last-Modified must be between run initialization and prediction cutoff',
                  limits=['Pilot development validation only; 2024 already examined.',
                          'Event location and occurrence are assumed known; not an operational six-hour warning system.',
                          'S3 metadata is archival evidence, not a complete original dissemination log.',
                          'Zarr is a repackaged forecast; upstream GRIB timestamp does not establish original Zarr availability.'])
    filename.with_suffix('.json').write_text(json.dumps(config, indent=2))
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one_event, row) for row in sample.itertuples(index=False)]
        for completed, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if completed % 25 == 0 or completed == len(sample):
                pd.DataFrame(results).to_csv(filename, index=False)
                print(f'{completed}/{len(sample)} processed; {sum(r["STATUS"] == "matched" for r in results)} matched', flush=True)
    HTTP.close()
    matches = pd.DataFrame(results)
    joined = sample.drop(columns='SAMPLE_KEY').merge(matches.drop(columns='YEAR'), on='EVENT_ID', validate='one_to_one')
    joined.to_csv(OUT / f'forecast_pilot_{args.per_year}_per_year.csv', index=False)
    coverage = joined.groupby(['YEAR', 'STATUS']).agg(Records=('EVENT_ID', 'size'), High_impact=('HIGH_IMPACT', 'sum'))
    coverage.to_csv(OUT / f'forecast_coverage_{args.per_year}_per_year.csv')
    print(matches.groupby(['YEAR', 'STATUS']).size().to_string())
    if 'ERROR' in matches:
        print(matches.ERROR.value_counts().head(10).to_string())

if __name__ == '__main__':
    main()
