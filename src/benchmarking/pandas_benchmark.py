
import pandas as pd


AGGREGATION_COLUMNS = [
    "service_date",
    "rides",
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "precipitation",
    "snowfall",
    "is_holiday",
]


def aggregate_with_pandas(df):
    """Aggregate passenger demand and weather by service date."""

    df = df.copy()
    df["service_date"] = pd.to_datetime(df["service_date"])

    result = (
        df.groupby("service_date", as_index=False, dropna=False)
        .agg(
            rides=("rides", "sum"),
            temperature_mean=("temperature_mean", "mean"),
            temperature_max=("temperature_max", "mean"),
            temperature_min=("temperature_min", "mean"),
            precipitation=("precipitation", "mean"),
            snowfall=("snowfall", "mean"),
            is_holiday=("is_holiday", "max"),
        )
        .sort_values("service_date")
        .reset_index(drop=True)
    )

    return result


def run_pandas_benchmark(df, repetitions=3):
    """Measure Pandas aggregation execution time."""

    import time

    # Warm-up
    aggregate_with_pandas(df)

    execution_times = []
    result = None

    for iteration in range(repetitions):
        start = time.perf_counter()

        result = aggregate_with_pandas(df)

        elapsed = time.perf_counter() - start
        execution_times.append(elapsed)

        print(
            f"Pandas run {iteration + 1}: "
            f"{elapsed:.4f} seconds"
        )

    return result, execution_times
