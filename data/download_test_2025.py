"""Retrieve the frozen NOAA revision for the separate 2025 wind-model evaluation."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
FILENAME='StormEvents_details-ftp_v1.0_d2025_c20261119.csv.gz'
URL='https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/'+FILENAME
MANIFEST=ROOT/'data/test_2025_manifest.json'
TARGET=ROOT/'data/raw'/FILENAME


def main():
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    expected=json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    if not TARGET.exists():
        temporary=TARGET.with_suffix(TARGET.suffix+'.part')
        with urllib.request.urlopen(URL,timeout=120) as response,temporary.open('wb') as stream:
            modified=response.headers.get('Last-Modified')
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        digest=hashlib.sha256(temporary.read_bytes()).hexdigest()
        if expected and digest!=expected['sha256']:
            temporary.unlink()
            raise ValueError('Downloaded NOAA revision differs from the frozen checksum.')
        temporary.replace(TARGET)
    else:
        digest=hashlib.sha256(TARGET.read_bytes()).hexdigest()
        modified=None
    if expected:
        if digest != expected['sha256']:
            raise ValueError('Local test source checksum differs from manifest.')
    else:
        MANIFEST.write_text(json.dumps(dict(year=2025,filename=FILENAME,url=URL,sha256=digest,
            bytes=TARGET.stat().st_size,retrieved_utc=datetime.now(timezone.utc).isoformat(),
            last_modified=modified,selection='Latest listed details revision for 2025 at first retrieval; filename and checksum frozen before parsing outcomes.'),indent=2))
    print(f'Frozen 2025 source: {TARGET.name}; {TARGET.stat().st_size:,} bytes; SHA256 {digest}')

if __name__ == '__main__':
    main()
