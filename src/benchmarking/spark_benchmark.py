
import time

from pyspark.sql import functions as F


def aggregate_with_spark(df):
    """Aggregate passenger demand and weather by service date."""

    return (
        df.groupBy("service_date")
        .agg(
            F.sum("rides").alias("rides"),
            F.avg("temperature_mean").alias("temperature_mean"),
            F.avg("temperature_max").alias("temperature_max"),
            F.avg("temperature_min").alias("temperature_min"),
            F.avg("precipitation").alias("precipitation"),
            F.avg("snowfall").alias("snowfall"),
            F.max("is_holiday").alias("is_holiday"),
        )
        .orderBy("service_date")
    )


def run_spark_benchmark(spark_df, repetitions=3):

    # Warm-up execution
    aggregate_with_spark(spark_df).collect()

    execution_times = []
    result = None

    for iteration in range(repetitions):

        start = time.perf_counter()

        result = aggregate_with_spark(spark_df)

        # Collect forces Spark to execute the full query.
        result.collect()

        elapsed = time.perf_counter() - start
        execution_times.append(elapsed)

        print(
            f"Spark run {iteration + 1}: "
            f"{elapsed:.4f} seconds"
        )

    return result, execution_times
