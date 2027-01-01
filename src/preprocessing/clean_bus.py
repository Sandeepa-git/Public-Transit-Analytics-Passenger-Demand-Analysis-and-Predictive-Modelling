
from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session
from config.settings import BUS_COLUMNS

from src.preprocessing.etl_utils import (
    parse_service_date,
    save_partitioned_parquet
)


# ============================================================
# CONFIGURATION - HDFS PATHS
# ============================================================

RAW_PATH = (
    "hdfs://localhost:8020/transit/raw/bus/"
    "cta_bus_daily_ridership.csv"
)

INVALID_PATH = (
    "hdfs://localhost:8020/transit/quality/invalid/bus"
)

DUPLICATE_PATH = (
    "hdfs://localhost:8020/transit/quality/duplicates/bus"
)

CONFLICT_PATH = (
    "hdfs://localhost:8020/transit/quality/conflicts/bus"
)

CURATED_PATH = (
    "hdfs://localhost:8020/transit/curated/bus"
)


# ============================================================
# MAIN ETL PIPELINE
# ============================================================

def main():

    spark = get_spark_session("BusDataCleaning")

    try:

        print("\n========== BUS DATA CLEANING ==========")

        # 1. Read raw CSV from HDFS

        print("\n[1] Reading raw bus dataset...")

        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", False)
            .csv(RAW_PATH)
        )

        original_count = df.count()

        print("Original records:", original_count)

        df.printSchema()

        # 2. Validate source columns

        print("\n[2] Validating source columns...")

        required = list(BUS_COLUMNS.values())

        missing = [
            c for c in required
            if c not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing bus columns: {missing}. "
                f"Available: {df.columns}"
            )

        print("Required columns validated.")

        # 3. Standardize columns

        print("\n[3] Standardizing columns...")

        bus = df.select(

            F.trim(
                F.col(BUS_COLUMNS["route"])
            ).alias("route"),

            F.trim(
                F.col(BUS_COLUMNS["date"])
            ).alias("date_raw"),

            F.upper(
                F.trim(
                    F.col(BUS_COLUMNS["day_type"])
                )
            ).alias("day_type"),

            F.regexp_replace(
                F.trim(
                    F.col(BUS_COLUMNS["rides"])
                ),
                ",",
                ""
            ).alias("rides_raw")
        )

        # 4. Convert data types

        print("\n[4] Converting data types...")

        bus = (
            bus
            .withColumn(
                "service_date",
                parse_service_date(F.col("date_raw"))
            )
            .withColumn(
                "rides",
                F.expr(
                    "try_cast(rides_raw AS BIGINT)"
                )
            )
        )

        # 5. Identify invalid records

        print("\n[5] Identifying invalid records...")

        invalid_condition = (
            F.col("route").isNull()
            | (F.trim(F.col("route")) == "")
            | F.col("service_date").isNull()
            | F.col("rides").isNull()
            | (F.col("rides") < 0)
        )

        invalid = bus.filter(invalid_condition)

        invalid_count = invalid.count()

        print("Invalid records:", invalid_count)

        invalid.write.mode(
            "overwrite"
        ).parquet(INVALID_PATH)

        # 6. Extract valid records

        print("\n[6] Extracting valid records...")

        valid = bus.filter(~invalid_condition)

        valid_before_dedup = valid.count()

        print("Valid records before deduplication:",
              valid_before_dedup)

        # 7. Identify exact duplicates

        print("\n[7] Detecting exact duplicates...")

        duplicate_count = (
            valid_before_dedup
            - valid.dropDuplicates().count()
        )

        print("Exact duplicates:", duplicate_count)

        duplicate_groups = (
            valid
            .groupBy(valid.columns)
            .count()
            .filter(F.col("count") > 1)
        )

        duplicate_groups.write.mode(
            "overwrite"
        ).parquet(DUPLICATE_PATH)

        valid = valid.dropDuplicates()

        # 8. Detect conflicting route-date records

        print("\n[8] Detecting conflicting records...")

        conflicts = (
            valid
            .groupBy("route", "service_date")
            .agg(
                F.count("*").alias("record_count"),

                F.countDistinct(
                    "rides"
                ).alias("different_ride_values"),

                F.min(
                    "rides"
                ).alias("minimum_rides"),

                F.max(
                    "rides"
                ).alias("maximum_rides")
            )
            .filter(
                F.col("different_ride_values") > 1
            )
        )

        conflict_count = conflicts.count()

        print("Conflicting route-date groups:",
              conflict_count)

        conflicts.write.mode(
            "overwrite"
        ).parquet(CONFLICT_PATH)

        # 9. Preserve zero-ridership records

        print("\n[9] Checking zero-ridership records...")

        zero_count = valid.filter(
            F.col("rides") == 0
        ).count()

        print("Zero-ridership records:", zero_count)

        # 10. Prepare curated output

        print("\n[10] Preparing curated dataset...")

        # Keep conflicting records for investigation.
        # Do not automatically remove or aggregate them.

        curated = valid.drop(
            "date_raw",
            "rides_raw"
        )

        # 11. Save partitioned Parquet

        print("\n[11] Writing curated Parquet dataset...")

        save_partitioned_parquet(
            curated,
            CURATED_PATH
        )

        # 12. Verify output

        print("\n[12] Verifying curated dataset...")

        result = spark.read.parquet(CURATED_PATH)

        final_count = result.count()

        print("\n========== BUS SUMMARY ==========")

        print("Original records:", original_count)

        print("Invalid records:", invalid_count)

        print("Exact duplicates removed:", duplicate_count)

        print("Conflicting route-date groups:",
              conflict_count)

        print("Zero-ridership records:", zero_count)

        print("Final records:", final_count)

        print("\nCurated dataset schema:")

        result.printSchema()

        print("\nSample curated records:")

        result.show(10, truncate=False)

        print("\nBus cleaning completed successfully.")

    finally:

        spark.stop()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
