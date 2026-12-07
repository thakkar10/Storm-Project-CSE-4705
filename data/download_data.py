"""Download the exact NOAA revisions used in this study and verify SHA-256."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    directory = Path(__file__).resolve().parent
    destination = directory / "raw"
    destination.mkdir(exist_ok=True)
    for entry in json.loads((directory / "manifest.json").read_text()):
        target = destination / entry["filename"]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]:
            print(f"Verified {target.name}")
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        with urlopen(entry["url"], timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {target.name}. NOAA may have revised the file.")
        temporary.replace(target)
        print(f"Downloaded and verified {target.name}")


if __name__ == "__main__":
    main()
