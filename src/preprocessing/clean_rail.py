
from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session


RAW_PATH = "/transit/raw/rail/cta_rail_daily_ridership.csv"
OUTPUT_PATH = "/transit/curated/rail"
QUARANTINE_PATH = "/transit/quality/rail_duplicates"


def main():
    spark = get_spark_session("RailDataCleaning")

    try:
        print("\nReading raw rail data...")

        rail = (
            spark.read
            .option("header", True)
            .option("sep", ";")
            .option("quote", '"')
            .csv(RAW_PATH)
        )

        # Standardize column names and data types
        rail = (
            rail
            .withColumn("station_id", F.col("station_id").cast("integer"))
            .withColumn("stationname", F.trim(F.col("stationname")))
            .withColumn(
                "service_date",
                F.to_date(F.col("date"), "MM/dd/yyyy")
            )
            .withColumn("day_type", F.trim(F.col("daytype")))
            .withColumn(
                "rides",
                F.regexp_replace(F.col("rides"), ",", "").cast("long")
            )
            .select(
                "station_id",
                "stationname",
                "service_date",
                "day_type",
                "rides"
            )
        )

        # Remove invalid records
        valid = rail.filter(
            F.col("station_id").isNotNull()
            & F.col("stationname").isNotNull()
            & F.col("service_date").isNotNull()
            & F.col("day_type").isNotNull()
            & F.col("rides").isNotNull()
            & (F.col("rides") >= 0)
        )

        # Identify conflicting station-date keys
        key_stats = (
            valid.groupBy("station_id", "service_date")
            .agg(
                F.count("*").alias("record_count"),
                F.countDistinct("rides").alias("distinct_rides")
            )
        )

        conflicting_keys = key_stats.filter(
            (F.col("record_count") > 1)
            & (F.col("distinct_rides") > 1)
        ).select("station_id", "service_date")

        # Preserve conflicting records separately
        quarantine = valid.join(
            conflicting_keys,
            ["station_id", "service_date"],
            "inner"
        )

        # Keep only unambiguous station-date records
        clean = valid.join(
            conflicting_keys,
            ["station_id", "service_date"],
            "left_anti"
        )

        # Add partition columns
        clean = (
            clean
            .withColumn("year", F.year("service_date"))
            .withColumn("month", F.month("service_date"))
        )

        quarantine = (
            quarantine
            .withColumn("year", F.year("service_date"))
            .withColumn("month", F.month("service_date"))
        )

        print("\nCleaning summary")
        print("-----------------------------")
        print("Raw records:", rail.count())
        print("Valid records:", valid.count())
        print("Conflicting keys:", conflicting_keys.count())
        print("Quarantined records:", quarantine.count())
        print("Clean records:", clean.count())

        # Save curated and quarantined data
        clean.write.mode("overwrite").partitionBy(
            "year", "month"
        ).parquet(OUTPUT_PATH)

        quarantine.write.mode("overwrite").parquet(
            QUARANTINE_PATH
        )

        print("\nRail cleaning completed successfully.")
        print("Curated output:", OUTPUT_PATH)
        print("Quarantine output:", QUARANTINE_PATH)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
