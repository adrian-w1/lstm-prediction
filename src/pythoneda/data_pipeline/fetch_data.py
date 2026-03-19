"""Download S&P 500 dataset from Kaggle and persist as CSV in data/raw/.

Run once:  python -m pythoneda.fetch_data
After that the pipeline reads directly from the saved CSV.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'raw'
OUTPUT_FILE = OUTPUT_DIR / 'sp500.csv'


def fetch_sp500() -> Path:
    """Download dataset, merge all CSVs into one, save locally."""
    if OUTPUT_FILE.exists():
        print(f'  Dataset already exists at {OUTPUT_FILE} -- skipping download.')
        return OUTPUT_FILE

    cache_path = Path(kagglehub.dataset_download('camnugent/sandp500'))
    print(f'  Kaggle cache: {cache_path}')

    main_csv = cache_path / 'all_stocks_5yr.csv'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if main_csv.exists():
        shutil.copy(main_csv, OUTPUT_FILE)
    else:
        csv_files = sorted(cache_path.rglob('*.csv'))
        if not csv_files:
            message = f'No CSV files found in {cache_path}'
            raise FileNotFoundError(message)
        frames = [pd.read_csv(f, encoding='utf-8-sig') for f in csv_files]
        merged = pd.concat(frames, ignore_index=True)
        merged.to_csv(OUTPUT_FILE, index=False)

    print(f'  Saved to {OUTPUT_FILE}')
    return OUTPUT_FILE


if __name__ == '__main__':
    path = fetch_sp500()
    print(f'  Output: {path}')
