
from pathlib import Path
import pandas as pd

DATA_DIR = Path("dataset/raw")

DATASETS = {
    "cta_rail_daily_ridership.csv": {
        "sep": ";",
        "skiprows": 0
    },
    "cta_bus_daily_ridership.csv": {
        "sep": ",",
        "skiprows": 0
    },
    "chicago_historical_weather.csv": {
        "sep": ",",
        "skiprows": 3
    },
    "chicago_public_holidays.csv": {
        "sep": ",",
        "skiprows": 0
    }
}

for filename, config in DATASETS.items():

    path = DATA_DIR / filename

    print("\n" + "=" * 70)
    print(f"DATASET: {filename}")
    print("=" * 70)

    if not path.exists():
        print("File not found:", path)
        continue

    try:
        df = pd.read_csv(
            path,
            sep=config["sep"],
            skiprows=config["skiprows"],
            encoding="utf-8-sig",
            nrows=1000,
            thousands=","
        )

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nDuplicate sample rows:")
        print(df.duplicated().sum())

        print("\nSample shape:")
        print(df.shape)

        print("\nInspection completed.")

    except Exception as e:
        print(f"ERROR: {e}")

print("\n" + "=" * 70)
print("ALL DATASET INSPECTIONS COMPLETED")
print("=" * 70)
