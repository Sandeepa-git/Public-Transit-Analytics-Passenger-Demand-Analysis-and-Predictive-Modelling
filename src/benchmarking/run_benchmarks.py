
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.spark_session import get_spark_session

from src.benchmarking.pandas_benchmark import (
    run_pandas_benchmark,
)

from src.benchmarking.spark_benchmark import (
    run_spark_benchmark,
)


# ==================================================
# CONFIGURATION
# ==================================================

DATASETS = {
    "RAIL": "/transit/integrated/rail",
    "BUS": "/transit/integrated/bus",
}

REQUIRED_COLUMNS = [
    "service_date",
    "rides",
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "precipitation",
    "snowfall",
    "is_holiday",
]

REPETITIONS = 3

REPORT_PATH = Path("outputs/benchmark_results.csv")


# ==================================================
# RESULT VALIDATION
# ==================================================

def verify_results(pandas_result, spark_result, mode):

    print(f"\nVerifying {mode} results...")

    pandas_result = pandas_result.copy()
    spark_result = spark_result.copy()

    pandas_result["service_date"] = (
        pd.to_datetime(pandas_result["service_date"])
        .dt.strftime("%Y-%m-%d")
    )

    spark_result["service_date"] = (
        pd.to_datetime(spark_result["service_date"])
        .dt.strftime("%Y-%m-%d")
    )

    pandas_result = pandas_result.sort_values(
        "service_date"
    ).reset_index(drop=True)

    spark_result = spark_result.sort_values(
        "service_date"
    ).reset_index(drop=True)

    if len(pandas_result) != len(spark_result):
        raise ValueError(
            f"{mode}: Different output record counts."
        )

    if not pandas_result["service_date"].equals(
        spark_result["service_date"]
    ):
        raise ValueError(
            f"{mode}: Service dates do not match."
        )

    numeric_columns = [
        "rides",
        "temperature_mean",
        "temperature_max",
        "temperature_min",
        "precipitation",
        "snowfall",
        "is_holiday",
    ]

    for column in numeric_columns:

        pandas_values = pandas_result[column].to_numpy(
            dtype=float
        )

        spark_values = spark_result[column].to_numpy(
            dtype=float
        )

        if not np.allclose(
            pandas_values,
            spark_values,
            rtol=1e-7,
            atol=1e-6,
            equal_nan=True,
        ):
            raise ValueError(
                f"{mode}: Results differ in {column}."
            )

    print(f"{mode}: RESULTS MATCH")
    print(f"Verified output records: {len(pandas_result)}")


# ==================================================
# MAIN BENCHMARK
# ==================================================

def main():

    spark = get_spark_session(
        "TransitPerformanceBenchmark"
    )

    report_rows = []

    try:

        for mode, hdfs_path in DATASETS.items():

            print("\n" + "=" * 65)
            print(f"BENCHMARKING {mode}")
            print("=" * 65)

            # --------------------------------------
            # LOAD HDFS DATA
            # --------------------------------------

            print(f"\nReading HDFS dataset: {hdfs_path}")

            spark_df = spark.read.parquet(hdfs_path)

            missing = [
                column
                for column in REQUIRED_COLUMNS
                if column not in spark_df.columns
            ]

            if missing:
                raise ValueError(
                    f"{mode}: Missing columns: {missing}"
                )

            spark_df = spark_df.select(
                *REQUIRED_COLUMNS
            ).cache()

            spark_input_count = spark_df.count()

            print(
                f"Spark input records: {spark_input_count}"
            )

            # --------------------------------------
            # CREATE PANDAS INPUT
            # --------------------------------------

            print("\nConverting input to Pandas...")

            pandas_df = spark_df.toPandas()

            if len(pandas_df) != spark_input_count:
                raise ValueError(
                    f"{mode}: Input counts do not match."
                )

            print(
                f"Pandas input records: {len(pandas_df)}"
            )

            # --------------------------------------
            # PANDAS BENCHMARK
            # --------------------------------------

            print("\nRunning Pandas benchmark...")

            pandas_result, pandas_times = (
                run_pandas_benchmark(
                    pandas_df,
                    REPETITIONS
                )
            )

            # --------------------------------------
            # SPARK BENCHMARK
            # --------------------------------------

            print("\nRunning Spark benchmark...")

            spark_result, spark_times = (
                run_spark_benchmark(
                    spark_df,
                    REPETITIONS
                )
            )

            # --------------------------------------
            # VERIFY RESULTS
            # --------------------------------------

            spark_result_pd = spark_result.toPandas()

            verify_results(
                pandas_result,
                spark_result_pd,
                mode
            )

            # --------------------------------------
            # CALCULATE PERFORMANCE
            # --------------------------------------

            pandas_avg = float(np.mean(pandas_times))
            spark_avg = float(np.mean(spark_times))

            speedup = (
                pandas_avg / spark_avg
                if spark_avg > 0
                else math.nan
            )

            report_rows.append({
                "dataset": mode,
                "input_records": spark_input_count,
                "output_records": len(pandas_result),
                "pandas_avg_seconds": pandas_avg,
                "spark_avg_seconds": spark_avg,
                "pandas_min_seconds": min(pandas_times),
                "spark_min_seconds": min(spark_times),
                "spark_speedup_vs_pandas": speedup,
            })

            print("\nPERFORMANCE SUMMARY")
            print(f"Pandas average: {pandas_avg:.4f} seconds")
            print(f"Spark average: {spark_avg:.4f} seconds")
            print(f"Spark speedup: {speedup:.2f}x")

            spark_df.unpersist()

        # ------------------------------------------
        # SAVE BENCHMARK REPORT
        # ------------------------------------------

        report = pd.DataFrame(report_rows)

        REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        report.to_csv(
            REPORT_PATH,
            index=False
        )

        print("\n" + "=" * 65)
        print("BENCHMARKING COMPLETED SUCCESSFULLY")
        print("=" * 65)

        print(report.to_string(index=False))

        print(
            f"\nReport saved to: {REPORT_PATH.resolve()}"
        )

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
