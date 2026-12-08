# Join public county population and housing estimates (2019 vintage)
# Downloads published in 2020 avoid needing a Census API key.
# County totals describe local context, not exact storm-path exposure.
import os
import json
from pathlib import Path
import pandas as pd
from IPython.display import display

project_root = Path(__file__).resolve().parents[2]
wind_output_dir = Path(os.environ.get("WIND_RESULTS_DIR", project_root / "results/wind"))
wind_output_dir.mkdir(parents=True, exist_ok=True)
wind_candidates = pd.read_csv(
    wind_output_dir / "thunderstorm_wind_candidates.csv",
    dtype={"COUNTY_FIPS": str, "HIGH_IMPACT": "Int64"},
)
population_url = "https://www2.census.gov/programs-surveys/popest/datasets/2010-2019/counties/totals/co-est2019-alldata.csv"
housing_url = "https://www2.census.gov/programs-surveys/popest/tables/2010-2019/housing/totals/CO-EST2019-ANNHU.xlsx"
county_cache = wind_output_dir / "county_context2019.csv"
if county_cache.exists():
    county_context = pd.read_csv(county_cache, dtype={"COUNTY_FIPS": str})
else:
    population_raw = pd.read_csv(population_url, encoding="latin1", dtype={"STATE": str, "COUNTY": str})
    housing_raw = pd.read_excel(housing_url, header=None)
    population = population_raw[population_raw["SUMLEV"].eq(50)].copy()
    population["COUNTY_FIPS"] = population["STATE"].str.zfill(2) + population["COUNTY"].str.zfill(3)
    population["NAME_KEY"] = (population["CTYNAME"] + ", " + population["STNAME"]).str.strip().str.casefold()
    population = population.rename(columns={"POPESTIMATE2019": "POPULATION_2019"})
    # This official table uses county/state names; map exactly to Census FIPS.
    # Use the column explicitly labeled 2019, not a positional assumption.
    header = housing_raw.iloc[3]
    housing_column = header.index[pd.to_numeric(header, errors="coerce").eq(2019)].item()
    housing = housing_raw[housing_raw[0].astype(str).str.startswith(".")][[0, housing_column]].copy()
    housing.columns = ["COUNTY_NAME", "HOUSING_UNITS_2019"]
    housing["COUNTY_NAME"] = housing["COUNTY_NAME"].str.lstrip(".").str.strip()
    housing["NAME_KEY"] = housing["COUNTY_NAME"].str.casefold()
    housing["HOUSING_UNITS_2019"] = pd.to_numeric(housing["HOUSING_UNITS_2019"], errors="coerce")
    assert not population["NAME_KEY"].duplicated().any()
    assert not housing["NAME_KEY"].duplicated().any()
    county_context = population[["COUNTY_FIPS", "NAME_KEY", "POPULATION_2019"]].merge(
        housing[["NAME_KEY", "COUNTY_NAME", "HOUSING_UNITS_2019"]], on="NAME_KEY", how="left", validate="one_to_one")
    print("Census counties with no exact housing-table match:", county_context["HOUSING_UNITS_2019"].isna().sum())
    county_context = county_context.drop(columns="NAME_KEY")
    assert not county_context["COUNTY_FIPS"].duplicated().any()
    county_context.to_csv(county_cache, index=False)
    (wind_output_dir / "county_context_source.json").write_text(json.dumps({
        "population_source": population_url, "housing_source": housing_url,
        "vintage": "Census Population Estimates Program 2019, released 2020",
        "notes": "Exact Census names link housing totals to FIPS; storm records join only on county FIPS."
    }, indent=2))

wind_with_context = wind_candidates.merge(county_context, on="COUNTY_FIPS", how="left", validate="many_to_one", indicator="COUNTY_JOIN")
county_join_summary = wind_with_context.groupby("YEAR").agg(
    Records=("EVENT_ID", "size"),
    Matched_counties=("COUNTY_JOIN", lambda values: values.eq("both").sum()),
    Population_available=("POPULATION_2019", "count"), Housing_available=("HOUSING_UNITS_2019", "count"))
print("COUNTY JOIN COVERAGE")
display(county_join_summary)
print("Unmatched county identifiers (no fuzzy or zone-to-county guesses):")
display(wind_with_context.loc[wind_with_context["COUNTY_JOIN"].eq("left_only"), ["COUNTY_FIPS", "STATE"]].drop_duplicates())
wind_with_context.to_csv(wind_output_dir / "thunderstorm_wind_county_context.csv", index=False)
county_join_summary.to_csv(wind_output_dir / "county_join_coverage.csv")
print("County context joined. Historical forecast gusts are still needed for a before-event model.")
