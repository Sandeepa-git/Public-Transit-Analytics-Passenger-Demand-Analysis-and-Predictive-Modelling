
import pandas as pd

datasets = {
    "dataset/raw/cta_rail_daily_ridership.csv": ";",
    "dataset/raw/cta_bus_daily_ridership.csv": ","
}

for file, separator in datasets.items():

    total = 0

    print(f"\nCounting records: {file}")

    for chunk in pd.read_csv(
        file,
        sep=separator,
        chunksize=100000,
        encoding="utf-8-sig"
    ):
        total += len(chunk)

    print("Total records:", f"{total:,}")

print("\nRecord counting completed!")
