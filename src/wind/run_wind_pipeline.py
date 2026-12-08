"""Run the wind-impact data preparation and historical-forecast pilot."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-year', type=int, default=250)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--refresh-forecasts', action='store_true', help='Recheck archived forecasts instead of reusing a saved completed pilot.')
    args = parser.parse_args()
    commands = [
        ['audit_wind_data.py'],
        ['join_county_context.py'],
        ['compare_county_features.py'],
        ['match_forecast_gusts.py', '--per-year', str(args.per_year), '--workers', str(args.workers)],
        ['compare_county_features.py', '--forecast-file', str(ROOT / 'results/wind' / f'forecast_pilot_{args.per_year}_per_year.csv')],
    ]
    # Output paths follow WIND_RESULTS_DIR when overridden.
    import os
    if 'WIND_RESULTS_DIR' in os.environ:
        commands[-1][-1] = str(Path(os.environ['WIND_RESULTS_DIR']) / f'forecast_pilot_{args.per_year}_per_year.csv')
    pilot_path = Path(commands[-1][-1])
    if pilot_path.exists() and not args.refresh_forecasts:
        import pandas as pd
        saved = pd.read_csv(pilot_path)
        counts = saved.groupby('YEAR').size().to_dict()
        if counts != {2021: args.per_year, 2022: args.per_year} or saved.EVENT_ID.duplicated().any():
            raise ValueError('Saved forecast sample is incomplete or duplicated; use --refresh-forecasts.')
        commands = [command for command in commands if command[0] != 'match_forecast_gusts.py']
        print('Using the saved completed forecast sample. Use --refresh-forecasts to recheck sources.', flush=True)
    for script, *arguments in commands:
        print(f'Running {script}', flush=True)
        subprocess.run([sys.executable, str(HERE / script), *arguments], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
