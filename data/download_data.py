"""Download the exact NOAA revisions used in this study and verify SHA-256."""
import hashlib
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen


def download(url, target, expected_sha256):
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                break
            except HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise OSError(
                        f"Could not download {target.name} (HTTP {error.code}). "
                        "See data/README.md for manual setup."
                    ) from error
                sleep(2 ** (attempt + 1))

        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError(f"Checksum mismatch: {target.name}. NOAA may have revised the file.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    directory = Path(__file__).resolve().parent
    destination = directory / "raw"
    destination.mkdir(exist_ok=True)
    for entry in json.loads((directory / "manifest.json").read_text()):
        target = destination / entry["filename"]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]:
            print(f"Verified {target.name}")
            continue
        download(entry["url"], target, entry["sha256"])
        print(f"Downloaded and verified {target.name}")


if __name__ == "__main__":
    main()
