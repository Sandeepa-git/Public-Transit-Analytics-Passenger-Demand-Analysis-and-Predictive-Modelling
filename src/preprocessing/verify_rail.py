
"""
PUBLIC TRANSIT ANALYTICS
RAIL DATA QUALITY AND PRESERVATION VERIFICATION

Checks:
1. RAW, CURATED and QUARANTINE record counts
2. Schema consistency
3. Exact record preservation
4. Duplicate station-date keys
5. Null values
6. Quarantine completeness
7. Date coverage
8. Partition consistency
9. Final validation status
"""

from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session


RAW_PATH = "/transit/raw/rail/cta_rail_daily_ridership.csv"
CURATED_PATH = "/transit/curated/rail"
QUARANTINE_PATH = "/transit/quality/rail_duplicates"

KEYS = ["station_id", "service_date"]

DATA_COLUMNS = [
    "station_id",
    "stationname",
    "service_date",
    "day_type",
    "rides"
]


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def compare_schemas(expected, actual, label):
    print(f"\n{label} SCHEMA COMPARISON")

    expected.printSchema()
    actual.printSchema()

    expected_types = {
        field.name: field.dataType.simpleString()
        for field in expected.schema.fields
    }

    actual_types = {
        field.name: field.dataType.simpleString()
        for field in actual.schema.fields
    }

    schema_match = expected_types == actual_types

    print("Schema match:", schema_match)

    if not schema_match:
        print("Expected types:", expected_types)
        print("Actual types:", actual_types)

    return schema_match


def main():

    spark = get_spark_session("RailOutputVerification")

    try:

        print_section(
            "RAIL DATA QUALITY AND PRESERVATION VERIFICATION"
        )

        # --------------------------------------------------
        # 1. READ DATASETS
        # --------------------------------------------------

        print("\nReading RAW RAIL...")

        raw = (
            spark.read
            .option("header", True)
            .option("sep", ";")
            .option("quote", '"')
            .csv(RAW_PATH)
        )

        print("Reading CURATED RAIL...")

        rail = spark.read.parquet(CURATED_PATH)

        print("Reading QUARANTINE RAIL...")

        quarantine = spark.read.parquet(QUARANTINE_PATH)

        # --------------------------------------------------
        # 2. RECONSTRUCT VALID RAW DATA
        # --------------------------------------------------

        print_section("RECONSTRUCTING VALID RAW DATA")

        valid = (
            raw
            .withColumn(
                "station_id",
                F.col("station_id").cast("integer")
            )
            .withColumn(
                "stationname",
                F.trim(F.col("stationname"))
            )
            .withColumn(
                "service_date",
                F.to_date(
                    F.col("date"),
                    "MM/dd/yyyy"
                )
            )
            .withColumn(
                "day_type",
                F.trim(F.col("daytype"))
            )
            .withColumn(
                "rides",
                F.regexp_replace(
                    F.col("rides"),
                    ",",
                    ""
                ).cast("long")
            )
            .select(*DATA_COLUMNS)
            .filter(
                F.col("station_id").isNotNull()
                & F.col("stationname").isNotNull()
                & F.col("service_date").isNotNull()
                & F.col("day_type").isNotNull()
                & F.col("rides").isNotNull()
                & (F.col("rides") >= 0)
            )
        )

        # --------------------------------------------------
        # 3. IDENTIFY CONFLICTING KEYS
        # --------------------------------------------------

        key_stats = (
            valid
            .groupBy(*KEYS)
            .agg(
                F.count("*").alias("record_count"),
                F.countDistinct("rides").alias(
                    "distinct_rides"
                )
            )
        )

        conflicting_keys = (
            key_stats
            .filter(
                (F.col("record_count") > 1)
                & (F.col("distinct_rides") > 1)
            )
            .select(*KEYS)
        )

        expected_quarantine = valid.join(
            conflicting_keys,
            KEYS,
            "inner"
        )

        expected_curated = valid.join(
            conflicting_keys,
            KEYS,
            "left_anti"
        )

        actual_curated = rail.select(*DATA_COLUMNS)

        actual_quarantine = quarantine.select(
            *DATA_COLUMNS
        )

        # --------------------------------------------------
        # 4. RECORD COUNTS
        # --------------------------------------------------

        print_section("1. RECORD COUNTS")

        raw_count = raw.count()
        valid_count = valid.count()

        expected_quarantine_count = (
            expected_quarantine.count()
        )

        actual_quarantine_count = quarantine.count()

        expected_curated_count = expected_curated.count()
        actual_curated_count = rail.count()

        print(f"RAW records: {raw_count:,}")
        print(f"Valid RAW records: {valid_count:,}")

        print(
            f"Expected quarantine: "
            f"{expected_quarantine_count:,}"
        )

        print(
            f"Actual quarantine: "
            f"{actual_quarantine_count:,}"
        )

        print(
            f"Expected curated: "
            f"{expected_curated_count:,}"
        )

        print(
            f"Actual curated: "
            f"{actual_curated_count:,}"
        )

        count_ok = (
            valid_count
            == actual_curated_count + actual_quarantine_count
            and expected_curated_count == actual_curated_count
            and expected_quarantine_count == actual_quarantine_count
        )

        print("Record count balance:", "PASS" if count_ok else "FAIL")

        # --------------------------------------------------
        # 5. SCHEMA DIAGNOSTICS
        # --------------------------------------------------

        print_section("2. SCHEMA DIAGNOSTICS")

        curated_schema_ok = compare_schemas(
            expected_curated,
            actual_curated,
            "CURATED"
        )

        quarantine_schema_ok = compare_schemas(
            expected_quarantine,
            actual_quarantine,
            "QUARANTINE"
        )

        # --------------------------------------------------
        # 6. SAMPLE RECORD COMPARISON
        # --------------------------------------------------

        print_section("3. SAMPLE RECORD COMPARISON")

        print("\nEXPECTED CURATED:")
        expected_curated.show(5, truncate=False)

        print("\nACTUAL CURATED:")
        actual_curated.show(5, truncate=False)

        print("\nEXPECTED QUARANTINE:")
        expected_quarantine.show(5, truncate=False)

        print("\nACTUAL QUARANTINE:")
        actual_quarantine.show(5, truncate=False)

        # --------------------------------------------------
        # 7. EXACT RECORD PRESERVATION
        # --------------------------------------------------

        print_section("4. EXACT RECORD PRESERVATION")

        # Cast corresponding columns to identical types
        # before comparison to prevent type mismatch.

        def normalize_for_comparison(df):

            return df.select(
                F.col("station_id").cast("integer"),
                F.col("stationname").cast("string"),
                F.col("service_date").cast("date"),
                F.col("day_type").cast("string"),
                F.col("rides").cast("long")
            )

        expected_curated_normalized = (
            normalize_for_comparison(expected_curated)
        )

        actual_curated_normalized = (
            normalize_for_comparison(actual_curated)
        )

        expected_quarantine_normalized = (
            normalize_for_comparison(expected_quarantine)
        )

        actual_quarantine_normalized = (
            normalize_for_comparison(actual_quarantine)
        )

        curated_missing = (
            expected_curated_normalized
            .exceptAll(actual_curated_normalized)
            .count()
        )

        curated_extra = (
            actual_curated_normalized
            .exceptAll(expected_curated_normalized)
            .count()
        )

        quarantine_missing = (
            expected_quarantine_normalized
            .exceptAll(actual_quarantine_normalized)
            .count()
        )

        quarantine_extra = (
            actual_quarantine_normalized
            .exceptAll(expected_quarantine_normalized)
            .count()
        )

        print("Missing curated records:", curated_missing)
        print("Unexpected curated records:", curated_extra)

        print("Missing quarantine records:", quarantine_missing)
        print("Unexpected quarantine records:", quarantine_extra)

        preservation_ok = (
            curated_missing == 0
            and curated_extra == 0
            and quarantine_missing == 0
            and quarantine_extra == 0
        )

        print(
            "Record preservation:",
            "PASS" if preservation_ok else "FAIL"
        )

        if not preservation_ok:

            print("\nCURATED DIFFERENCE SAMPLE:")

            expected_curated_normalized.exceptAll(
                actual_curated_normalized
            ).show(10, truncate=False)

            print("\nQUARANTINE DIFFERENCE SAMPLE:")

            expected_quarantine_normalized.exceptAll(
                actual_quarantine_normalized
            ).show(10, truncate=False)

        # --------------------------------------------------
        # 8. DUPLICATE KEY CHECK
        # --------------------------------------------------

        print_section("5. DUPLICATE KEY CHECK")

        raw_conflict_groups = conflicting_keys.count()

        curated_duplicates = (
            rail
            .groupBy(*KEYS)
            .count()
            .filter(F.col("count") > 1)
            .count()
        )

        quarantine_key_groups = (
            quarantine
            .groupBy(*KEYS)
            .count()
            .count()
        )

        print(
            "RAW conflicting key groups:",
            raw_conflict_groups
        )

        print(
            "CURATED duplicate keys:",
            curated_duplicates
        )

        print(
            "QUARANTINE key groups:",
            quarantine_key_groups
        )

        uniqueness_ok = curated_duplicates == 0

        # --------------------------------------------------
        # 9. NULL VALUE CHECK
        # --------------------------------------------------

        print_section("6. NULL VALUE CHECK")

        rail.select([
            F.count(
                F.when(F.col(c).isNull(), 1)
            ).alias(c)
            for c in rail.columns
        ]).show(truncate=False)

        null_counts = (
            rail.select([
                F.count(
                    F.when(F.col(c).isNull(), 1)
                ).alias(c)
                for c in rail.columns
            ]).first().asDict()
        )

        null_ok = all(value == 0 for value in null_counts.values())

        print("Null validation:", "PASS" if null_ok else "FAIL")

        # --------------------------------------------------
        # 10. QUARANTINE SUMMARY
        # --------------------------------------------------

        print_section("7. QUARANTINE SUMMARY")

        quarantine.groupBy("year", "month") \
            .count() \
            .orderBy("year", "month") \
            .show(50, truncate=False)

        # --------------------------------------------------
        # 11. DATE RANGE
        # --------------------------------------------------

        print_section("8. DATE COVERAGE")

        rail.select(
            F.min("service_date").alias("first_date"),
            F.max("service_date").alias("last_date")
        ).show(truncate=False)

        # --------------------------------------------------
        # 12. PARTITION CHECK
        # --------------------------------------------------

        print_section("9. PARTITION CHECK")

        rail.select("year", "month") \
            .distinct() \
            .orderBy("year", "month") \
            .show(50, truncate=False)

        partition_mismatch = rail.filter(
            (F.col("year") != F.year("service_date"))
            | (F.col("month") != F.month("service_date"))
        ).count()

        partition_ok = partition_mismatch == 0

        print("Partition mismatches:", partition_mismatch)

        # --------------------------------------------------
        # 13. FINAL STATUS
        # --------------------------------------------------

        print_section("FINAL RAIL VERIFICATION RESULT")

        checks = {
            "Record count balance": count_ok,
            "Curated schema": curated_schema_ok,
            "Quarantine schema": quarantine_schema_ok,
            "Record preservation": preservation_ok,
            "Curated uniqueness": uniqueness_ok,
            "Null validation": null_ok,
            "Partition consistency": partition_ok
        }

        for name, passed in checks.items():

            print(
                f"{name}:",
                "PASS" if passed else "FAIL"
            )

        overall_status = all(checks.values())

        print("\n" + "=" * 70)

        if overall_status:

            print(
                "SUCCESS: RAIL DATA QUALITY "
                "AND PRESERVATION VERIFICATION PASSED."
            )

        else:

            print(
                "WARNING: RAIL VERIFICATION "
                "REQUIRES FURTHER INVESTIGATION."
            )

        print("=" * 70)

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
