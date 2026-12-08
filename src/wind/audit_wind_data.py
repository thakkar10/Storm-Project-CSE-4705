# Audit wind-event intensity and prepare county/weather joins
# Run this script independently of the original modeling pipeline.
# 2024 is already inspected; do not reuse it as a fresh test for new choices.
import os
import json
import hashlib
import urllib.request
from pathlib import Path
import pandas as pd
from IPython.display import display

project_root = Path(__file__).resolve().parents[2]
wind_data_dir = Path(os.environ.get("STORM_DATA_DIR", project_root / "data/raw"))
wind_output_dir = Path(os.environ.get("WIND_RESULTS_DIR", project_root / "results/wind"))
wind_data_dir.mkdir(parents=True, exist_ok=True)
wind_output_dir.mkdir(parents=True, exist_ok=True)
wind_revisions = {
    2021: ("StormEvents_details-ftp_v1.0_d2021_c20260323.csv.gz", "60c1daf96dbe8eafd48c80df5b70df51a0125ab95d467ee7009a646761d57715"),
    2022: ("StormEvents_details-ftp_v1.0_d2022_c20260625.csv.gz", "7d6b79d0049a6edec96b061738289daddba90be26fc9afe7b0a6fd617f21452e"),
    2023: ("StormEvents_details-ftp_v1.0_d2023_c20260323.csv.gz", "713784bed40d9e5a95b1d6240a654f865f3ef97703713105c7b35437270da134")
}

def wind_damage_usd(value):
    if pd.isna(value): return float("nan")
    text = str(value).strip().upper()
    multiplier = {"K": 1000, "M": 1000000, "B": 1000000000}
    if text[-1:] in multiplier:
        return float(text[:-1]) * multiplier[text[-1]]
    return float(text)

wind_audit_rows, wind_frames = [], []
for year, (filename, checksum) in wind_revisions.items():
    matches = list(wind_data_dir.glob(f"StormEvents_details*d{year}*.gz"))
    if len(matches) > 1:
        raise ValueError(f"Multiple details files found for {year}; keep only the recorded revision.")
    path = matches[0] if matches else wind_data_dir / filename
    if not path.exists():
        print(f"Downloading NOAA details for {year}...")
        url = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/" + filename
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError(f"NOAA revision/checksum changed for {year}.")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected data revision for {year}.")
    frame = pd.read_csv(path, compression="gzip", low_memory=False)
    assert not frame["EVENT_ID"].duplicated().any()
    wind = frame[frame["EVENT_TYPE"].isin(["Thunderstorm Wind", "High Wind", "Strong Wind"])].copy()
    wind["VALID_COORDINATES"] = wind["BEGIN_LAT"].between(-90, 90) & wind["BEGIN_LON"].between(-180, 180)
    for event_type, group in wind.groupby("EVENT_TYPE"):
        wind_audit_rows.append({
            "Year": year, "Event type": event_type, "Records": len(group),
            "County records": int(group["CZ_TYPE"].eq("C").sum()),
            "Zone records": int(group["CZ_TYPE"].eq("Z").sum()),
            "Valid coordinates": int(group["VALID_COORDINATES"].sum()),
            "Recorded magnitude": int(group["MAGNITUDE"].notna().sum()),
            "Measured gust": int(group["MAGNITUDE_TYPE"].eq("MG").sum()),
            "Estimated gust": int(group["MAGNITUDE_TYPE"].eq("EG").sum()),
            "Sustained wind": int(group["MAGNITUDE_TYPE"].isin(["MS", "ES"]).sum())
        })
    # Restrict the first join to county-based thunderstorm wind reports.
    subset = wind[wind["EVENT_TYPE"].eq("Thunderstorm Wind") & wind["CZ_TYPE"].eq("C")].copy()
    subset["COUNTY_FIPS"] = subset["STATE_FIPS"].astype(int).astype(str).str.zfill(2) + subset["CZ_FIPS"].astype(int).astype(str).str.zfill(3)
    # Gust measurements remain audit-only, not before-event model inputs.
    subset["REPORTED_GUST_MPS_AUDIT_ONLY"] = (pd.to_numeric(subset["MAGNITUDE"], errors="coerce") * 0.514444).where(subset["MAGNITUDE_TYPE"].isin(["EG", "MG"]))
    prop = subset["DAMAGE_PROPERTY"].map(wind_damage_usd)
    crop = subset["DAMAGE_CROPS"].map(wind_damage_usd)
    damage = pd.concat([prop, crop], axis=1).sum(axis=1, min_count=1)
    casualties = subset[["INJURIES_DIRECT", "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT"]].sum(axis=1)
    subset["HIGH_IMPACT"] = pd.Series(pd.NA, index=subset.index, dtype="Int64")
    subset.loc[(damage >= 100000) | (casualties > 0), "HIGH_IMPACT"] = 1
    subset.loc[prop.notna() & crop.notna() & (damage < 100000) & (casualties == 0), "HIGH_IMPACT"] = 0
    keep = ["YEAR", "EVENT_ID", "EPISODE_ID", "STATE", "EVENT_TYPE", "COUNTY_FIPS", "CZ_TIMEZONE", "BEGIN_DATE_TIME", "BEGIN_YEARMONTH", "BEGIN_TIME", "BEGIN_LAT", "BEGIN_LON", "VALID_COORDINATES", "MAGNITUDE_TYPE", "REPORTED_GUST_MPS_AUDIT_ONLY", "HIGH_IMPACT"]
    wind_frames.append(subset[keep])

wind_audit = pd.DataFrame(wind_audit_rows)
wind_candidates = pd.concat(wind_frames, ignore_index=True)
wind_audit.to_csv(wind_output_dir / "wind_data_audit.csv", index=False)
wind_candidates.to_csv(wind_output_dir / "thunderstorm_wind_candidates.csv", index=False)
print("WIND DATA COVERAGE (2021-2023 development years only)")
display(wind_audit)
wind_label_counts = wind_candidates.groupby("YEAR")["HIGH_IMPACT"].agg(Records="size", Labeled="count", High_impact="sum")
wind_label_counts["Unknown"] = wind_label_counts["Records"] - wind_label_counts["Labeled"]
print("THUNDERSTORM WIND: candidate population and labels")
display(wind_label_counts)
print("County FIPS are constructed only for county records; forecast zones are not county IDs.")
print("Recorded/estimated gusts describe the event. They are NOT forecast gusts.")
print("Next join: county population/housing and forecasts published before the prediction cutoff.")
print("No new model has been trained and no test scores have been used for selection.")
