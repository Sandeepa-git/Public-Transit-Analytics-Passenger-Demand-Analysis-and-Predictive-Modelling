
from pyspark.sql import functions as F
from pyspark.sql import Window

from src.common.spark_session import get_spark_session


# ============================================================
# CONFIGURATION
# ============================================================

DATASETS = {
    "RAIL": "/transit/features/rail",
    "BUS": "/transit/features/bus"
}

REQUIRED_COLUMNS = [
    "service_date",
    "rides",
    "is_holiday",
    "day_type",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "quarter",
    "is_weekend",
    "month_sin",
    "month_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "rides_lag_1",
    "rides_lag_7",
    "rides_lag_14",
    "rides_lag_30",
    "rides_rolling_mean_7",
    "rides_rolling_mean_14",
    "rides_rolling_mean_30",
    "split"
]

OPTIONAL_NULL_COLUMNS = [
    "holiday_name",
    "holiday_type"
]

TIME_SERIES_FEATURES = [
    "rides_lag_1",
    "rides_lag_7",
    "rides_lag_14",
    "rides_lag_30",
    "rides_rolling_mean_7",
    "rides_rolling_mean_14",
    "rides_rolling_mean_30"
]

NUMERIC_COLUMNS = [
    "rides",
    "rides_lag_1",
    "rides_lag_7",
    "rides_lag_14",
    "rides_lag_30",
    "rides_rolling_mean_7",
    "rides_rolling_mean_14",
    "rides_rolling_mean_30"
]

FEATURE_COLUMNS = NUMERIC_COLUMNS.copy()

CYCLICAL_COLUMNS = [
    "month_sin",
    "month_cos",
    "day_of_week_sin",
    "day_of_week_cos"
]

VALID_SPLITS = ["train", "test"]


# ============================================================
# VALIDATION HELPERS
# ============================================================

def print_result(name, passed, details=""):

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if details:
        print(f"      {details}")

    return passed


def count_invalid_numeric_values(df, column):

    data_type = df.schema[column].dataType

    invalid_condition = F.col(column).isNull()

    if data_type.typeName() in [
        "float",
        "double"
    ]:
        invalid_condition = (
            invalid_condition |
            F.isnan(F.col(column))
        )

    return df.filter(invalid_condition).count()


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset(spark, dataset_name, path):

    print("\n" + "=" * 70)
    print(f"{dataset_name} FEATURE DATA QUALITY VALIDATION")
    print("=" * 70)

    results = []

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    try:

        df = spark.read.parquet(path)

        print(f"\nHDFS Path: {path}")

        total_records = df.count()

        print(f"Total Records: {total_records}")

        results.append(
            print_result(
                "Dataset loading",
                total_records > 0
            )
        )

        if total_records == 0:
            return results, None

    except Exception as e:

        print_result(
            "Dataset loading",
            False,
            str(e)
        )

        return [False], None

    # --------------------------------------------------------
    # 2. SCHEMA VALIDATION
    # --------------------------------------------------------

    actual_columns = df.columns

    missing_columns = [
        c for c in REQUIRED_COLUMNS
        if c not in actual_columns
    ]

    schema_valid = len(missing_columns) == 0

    results.append(
        print_result(
            "Required schema validation",
            schema_valid,
            f"Missing columns: {missing_columns}"
            if missing_columns else
            f"All {len(REQUIRED_COLUMNS)} required columns exist"
        )
    )

    if not schema_valid:
        return results, None

    # --------------------------------------------------------
    # 3. NULL AND NaN VALUE VALIDATION
    # --------------------------------------------------------

    print("\nNULL VALUE ANALYSIS:")

    null_expressions = [
        F.sum(
            F.when(F.col(c).isNull(), 1).otherwise(0)
        ).alias(c)
        for c in actual_columns
    ]

    null_counts = df.agg(
        *null_expressions
    ).first().asDict()

    for column, count in null_counts.items():

        count = count or 0

        print(f"{column}: {count}")

    # 3A. Required non-time-series columns.

    required_null_columns = [
        c for c in REQUIRED_COLUMNS
        if c not in TIME_SERIES_FEATURES
    ]

    invalid_required_nulls = {
        c: null_counts.get(c, 0) or 0
        for c in required_null_columns
        if (null_counts.get(c, 0) or 0) > 0
    }

    results.append(
        print_result(
            "Required column null validation",
            len(invalid_required_nulls) == 0,
            f"Unexpected nulls: {invalid_required_nulls}"
            if invalid_required_nulls else
            "No null values in required non-time-series columns"
        )
    )

    # 3B. Time-series feature null validation.

    invalid_time_series_nulls = {
        c: null_counts.get(c, 0) or 0
        for c in TIME_SERIES_FEATURES
        if (null_counts.get(c, 0) or 0) > 0
    }

    results.append(
        print_result(
            "Time-series feature null validation",
            len(invalid_time_series_nulls) == 0,
            f"Unexpected time-series nulls: {invalid_time_series_nulls}"
            if invalid_time_series_nulls else
            "All lag and rolling features contain valid values"
        )
    )

    # 3C. Optional holiday metadata.

    print("\nOPTIONAL HOLIDAY METADATA:")

    for column in OPTIONAL_NULL_COLUMNS:

        if column in actual_columns:

            print(
                f"{column}: "
                f"{null_counts.get(column, 0) or 0} "
                "null values (allowed)"
            )

    # 3D. Floating-point NaN validation.

    invalid_nan_values = {}

    for column in NUMERIC_COLUMNS:

        data_type = df.schema[column].dataType

        if data_type.typeName() in [
            "float",
            "double"
        ]:

            nan_count = df.filter(
                F.isnan(F.col(column))
            ).count()

            invalid_nan_values[column] = nan_count

            print(
                f"{column}: {nan_count} NaN values"
            )

    invalid_nan_values = {
        c: count
        for c, count in invalid_nan_values.items()
        if count > 0
    }

    results.append(
        print_result(
            "Numeric NaN validation",
            len(invalid_nan_values) == 0,
            f"NaN values: {invalid_nan_values}"
            if invalid_nan_values else
            "No numeric NaN values detected"
        )
    )

    # --------------------------------------------------------
    # 4. DUPLICATE DATE VALIDATION
    # --------------------------------------------------------

    duplicate_dates = (
        df.groupBy("service_date")
        .count()
        .filter(F.col("count") > 1)
    )

    duplicate_count = duplicate_dates.count()

    results.append(
        print_result(
            "Duplicate service date validation",
            duplicate_count == 0,
            f"Duplicate dates: {duplicate_count}"
        )
    )

    if duplicate_count > 0:
        duplicate_dates.show(10, truncate=False)

    # --------------------------------------------------------
    # 5. NEGATIVE PASSENGER COUNT VALIDATION
    # --------------------------------------------------------

    negative_counts = df.filter(
        F.col("rides") < 0
    ).count()

    results.append(
        print_result(
            "Negative passenger count validation",
            negative_counts == 0,
            f"Negative ride records: {negative_counts}"
        )
    )

    # --------------------------------------------------------
    # 6. FEATURE VALUE VALIDATION
    # --------------------------------------------------------

    print("\nFEATURE VALUE VALIDATION:")

    negative_features = {}

    for column in FEATURE_COLUMNS:

        count = df.filter(
            F.col(column) < 0
        ).count()

        negative_features[column] = count

        print(
            f"{column}: {count} negative values"
        )

    invalid_features = {
        c: count
        for c, count in negative_features.items()
        if count > 0
    }

    results.append(
        print_result(
            "Non-negative feature validation",
            len(invalid_features) == 0,
            f"Invalid features: {invalid_features}"
            if invalid_features else
            "All passenger and lag features are non-negative"
        )
    )

    # --------------------------------------------------------
    # 7. DATE VALIDATION
    # --------------------------------------------------------

    invalid_dates = df.filter(
        F.col("service_date").isNull()
    ).count()

    results.append(
        print_result(
            "Service date validation",
            invalid_dates == 0,
            f"Invalid dates: {invalid_dates}"
        )
    )

    # --------------------------------------------------------
    # 8. CALENDAR FEATURE VALIDATION
    # --------------------------------------------------------

    invalid_calendar = df.filter(
        (F.col("year") != F.year("service_date")) |
        (F.col("month") != F.month("service_date")) |
        (F.col("day") != F.dayofmonth("service_date")) |
        (F.col("day_of_year") != F.dayofyear("service_date")) |
        (F.col("quarter") != F.quarter("service_date")) |
        (~F.col("month").between(1, 12)) |
        (~F.col("day_of_week").between(1, 7)) |
        (~F.col("is_weekend").isin(0, 1)) |
        (~F.col("is_holiday").isin(0, 1))
    ).count()

    results.append(
        print_result(
            "Calendar feature validation",
            invalid_calendar == 0,
            f"Invalid calendar records: {invalid_calendar}"
        )
    )

    # --------------------------------------------------------
    # 9. CYCLICAL FEATURE VALIDATION
    # --------------------------------------------------------

    invalid_cycles = df.filter(
        (F.abs(F.col("month_sin")) > 1.000001) |
        (F.abs(F.col("month_cos")) > 1.000001) |
        (F.abs(F.col("day_of_week_sin")) > 1.000001) |
        (F.abs(F.col("day_of_week_cos")) > 1.000001)
    ).count()

    results.append(
        print_result(
            "Cyclical feature validation",
            invalid_cycles == 0,
            f"Invalid cyclical records: {invalid_cycles}"
        )
    )

    # --------------------------------------------------------
    # 10. TRAIN / TEST SPLIT VALIDATION
    # --------------------------------------------------------

    print("\nTRAIN / TEST DISTRIBUTION:")

    df.groupBy("split").agg(
        F.count("*").alias("records"),
        F.min("service_date").alias("start_date"),
        F.max("service_date").alias("end_date")
    ).orderBy("split").show(truncate=False)

    invalid_splits = df.filter(
        F.col("split").isNull() |
        (~F.col("split").isin(VALID_SPLITS))
    ).count()

    train = df.filter(
        F.col("split") == "train"
    )

    test = df.filter(
        F.col("split") == "test"
    )

    train_count = train.count()
    test_count = test.count()

    train_end = train.agg(
        F.max("service_date")
    ).first()[0]

    test_start = test.agg(
        F.min("service_date")
    ).first()[0]

    chronological = (
        train_count > 0
        and test_count > 0
        and train_end is not None
        and test_start is not None
        and train_end < test_start
    )

    results.append(
        print_result(
            "Train/test label validation",
            invalid_splits == 0,
            f"Invalid split labels: {invalid_splits}"
        )
    )

    results.append(
        print_result(
            "Chronological split validation",
            chronological,
            f"Train ends: {train_end}, Test starts: {test_start}"
        )
    )

    # --------------------------------------------------------
    # 11. MISSING DATE INVESTIGATION
    # --------------------------------------------------------

    print("\nDATE COVERAGE ANALYSIS:")

    ordered_window = Window.orderBy("service_date")

    date_gaps = (
        df.select("service_date")
        .distinct()
        .withColumn(
            "previous_date",
            F.lag("service_date").over(ordered_window)
        )
        .withColumn(
            "gap_days",
            F.datediff(
                "service_date",
                "previous_date"
            )
        )
        .filter(F.col("gap_days") > 1)
    )

    gap_count = date_gaps.count()

    print(
        f"Date gaps detected: {gap_count}"
    )

    if gap_count > 0:

        print("Sample date gaps:")

        date_gaps.show(
            10,
            truncate=False
        )

    print(
        "NOTE: Date gaps are reported for investigation. "
        "They are not automatically treated as errors."
    )

    # --------------------------------------------------------
    # 12. FINAL DATASET SUMMARY
    # --------------------------------------------------------

    print("\nDATASET SUMMARY:")

    df.select(
        F.min("service_date").alias("first_date"),
        F.max("service_date").alias("last_date"),
        F.countDistinct("service_date").alias("unique_dates"),
        F.count("*").alias("total_records"),
        F.avg("rides").alias("average_rides"),
        F.min("rides").alias("minimum_rides"),
        F.max("rides").alias("maximum_rides")
    ).show(truncate=False)

    # --------------------------------------------------------
    # 13. DATASET VALIDATION SUMMARY
    # --------------------------------------------------------

    passed = sum(results)
    failed = len(results) - passed

    print("\n" + "-" * 70)

    print(
        f"{dataset_name} VALIDATION RESULTS"
    )

    print("-" * 70)

    print(f"Checks Passed: {passed}")
    print(f"Checks Failed: {failed}")

    print_result(
        f"{dataset_name} overall validation",
        failed == 0
    )

    return results, df.select("service_date")


# ============================================================
# MAIN
# ============================================================

def main():

    spark = get_spark_session(
        "FeatureDataQualityValidation"
    )

    all_results = []
    date_sets = {}

    try:

        print("\n")

        print("=" * 70)

        print("PUBLIC TRANSIT ANALYTICS")
        print("FEATURE DATA QUALITY VALIDATION")

        print("=" * 70)

        for name, path in DATASETS.items():

            results, dates = validate_dataset(
                spark,
                name,
                path
            )

            all_results.extend(results)

            if dates is not None:
                date_sets[name] = dates

        # ----------------------------------------------------
        # RAIL AND BUS DATE CONSISTENCY
        # ----------------------------------------------------

        if (
            "RAIL" in date_sets
            and "BUS" in date_sets
        ):

            print("\n" + "=" * 70)

            print("RAIL / BUS DATE CONSISTENCY")

            print("=" * 70)

            rail_dates = (
                date_sets["RAIL"].distinct()
            )

            bus_dates = (
                date_sets["BUS"].distinct()
            )

            rail_only = rail_dates.join(
                bus_dates,
                "service_date",
                "left_anti"
            ).count()

            bus_only = bus_dates.join(
                rail_dates,
                "service_date",
                "left_anti"
            ).count()

            consistent = (
                rail_only == 0
                and bus_only == 0
            )

            all_results.append(
                print_result(
                    "Rail and Bus date consistency",
                    consistent,
                    f"Rail-only dates: {rail_only}, "
                    f"Bus-only dates: {bus_only}"
                )
            )

        # ----------------------------------------------------
        # FINAL REPORT
        # ----------------------------------------------------

        total_passed = sum(all_results)

        total_failed = (
            len(all_results) - total_passed
        )

        print("\n" + "=" * 70)

        print("FINAL DATA QUALITY REPORT")

        print("=" * 70)

        print(f"Total Checks: {len(all_results)}")
        print(f"Passed: {total_passed}")
        print(f"Failed: {total_failed}")

        if total_failed == 0:

            print(
                "\nALL DATA QUALITY CHECKS PASSED"
            )

        else:

            print(
                "\nDATA QUALITY VALIDATION FAILED"
            )

            print(
                "Please investigate the failed checks."
            )

            raise RuntimeError(
                f"Data quality validation failed: "
                f"{total_failed} checks."
            )

    finally:

        spark.stop()

        print("\nSpark session stopped.")


if __name__ == "__main__":
    main()
