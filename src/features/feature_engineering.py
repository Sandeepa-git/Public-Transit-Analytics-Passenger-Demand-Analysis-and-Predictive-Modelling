
import math

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.common.spark_session import get_spark_session


# ==================================================
# CONFIGURATION
# ==================================================

RAIL_PATH = "/transit/integrated/rail"
BUS_PATH = "/transit/integrated/bus"

RAIL_OUTPUT = "/transit/features/rail"
BUS_OUTPUT = "/transit/features/bus"

TRAIN_RATIO = 0.80

REQUIRED_COLUMNS = [
    "service_date",
    "rides",
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "precipitation",
    "snowfall",
    "is_holiday",
    "holiday_name",
    "holiday_type",
    "day_type"
]


# ==================================================
# LOAD DATA
# ==================================================

def load_dataset(spark, path):

    print(f"\nLoading: {path}")

    df = spark.read.parquet(path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns in {path}: {missing}"
        )

    return df


# ==================================================
# DAILY AGGREGATION
# ==================================================

def aggregate_daily_demand(df, mode):

    print(f"\nAggregating daily {mode} demand...")

    daily = (
        df.groupBy("service_date")
        .agg(
            F.sum("rides").alias("rides"),

            F.avg("temperature_mean").alias(
                "temperature_mean"
            ),

            F.avg("temperature_max").alias(
                "temperature_max"
            ),

            F.avg("temperature_min").alias(
                "temperature_min"
            ),

            F.avg("precipitation").alias(
                "precipitation"
            ),

            F.avg("snowfall").alias(
                "snowfall"
            ),

            F.max(
                F.col("is_holiday").cast("integer")
            ).alias("is_holiday"),

            F.first(
                "holiday_name",
                ignorenulls=True
            ).alias("holiday_name"),

            F.first(
                "holiday_type",
                ignorenulls=True
            ).alias("holiday_type"),

            F.first(
                "day_type",
                ignorenulls=True
            ).alias("day_type")
        )
        .withColumn(
            "is_holiday",
            F.col("is_holiday").cast("integer")
        )
        .orderBy("service_date")
    )

    return daily


# ==================================================
# DATE VALIDATION
# ==================================================

def validate_daily_data(df, mode):

    print(f"\nValidating {mode} daily data...")

    result = df.agg(
        F.min("service_date").alias("start_date"),
        F.max("service_date").alias("end_date"),
        F.count("*").alias("records"),
        F.countDistinct("service_date").alias(
            "unique_dates"
        )
    ).first()

    expected_days = (
        (result["end_date"] - result["start_date"]).days + 1
    )

    print(f"Start date: {result['start_date']}")
    print(f"End date: {result['end_date']}")
    print(f"Daily records: {result['records']}")
    print(f"Unique dates: {result['unique_dates']}")
    print(f"Expected calendar days: {expected_days}")

    if result["records"] != result["unique_dates"]:
        raise ValueError(
            f"{mode}: Duplicate service dates detected."
        )

    if result["records"] != expected_days:
        raise ValueError(
            f"{mode}: Missing calendar dates detected. "
            "Resolve date gaps before creating daily lag features."
        )

    print(f"{mode.upper()} DATE VALIDATION PASSED")


# ==================================================
# CALENDAR FEATURES
# ==================================================

def create_calendar_features(df):

    print("\nCreating calendar features...")

    df = (
        df
        .withColumn(
            "year",
            F.year("service_date")
        )
        .withColumn(
            "month",
            F.month("service_date")
        )
        .withColumn(
            "day",
            F.dayofmonth("service_date")
        )
        .withColumn(
            "day_of_week",
            F.dayofweek("service_date")
        )
        .withColumn(
            "day_of_year",
            F.dayofyear("service_date")
        )
        .withColumn(
            "week_of_year",
            F.weekofyear("service_date")
        )
        .withColumn(
            "quarter",
            F.quarter("service_date")
        )
        .withColumn(
            "is_weekend",
            F.when(
                F.col("day_of_week").isin(1, 7),
                1
            ).otherwise(0)
        )
        .withColumn(
            "month_sin",
            F.sin(
                2 * math.pi * F.col("month") / 12
            )
        )
        .withColumn(
            "month_cos",
            F.cos(
                2 * math.pi * F.col("month") / 12
            )
        )
        .withColumn(
            "day_of_week_sin",
            F.sin(
                2 * math.pi * F.col("day_of_week") / 7
            )
        )
        .withColumn(
            "day_of_week_cos",
            F.cos(
                2 * math.pi * F.col("day_of_week") / 7
            )
        )
    )

    return df


# ==================================================
# LAG FEATURES
# ==================================================

def create_lag_features(df):

    print("\nCreating passenger demand lag features...")

    window = Window.orderBy("service_date")

    lag_periods = [1, 7, 14, 30]

    for period in lag_periods:

        df = df.withColumn(
            f"rides_lag_{period}",
            F.lag("rides", period).over(window)
        )

    return df


# ==================================================
# ROLLING AVERAGE FEATURES
# ==================================================

def create_rolling_features(df):

    print("\nCreating rolling average features...")

    window = Window.orderBy("service_date")

    rolling_periods = [7, 14, 30]

    for period in rolling_periods:

        rolling_window = window.rowsBetween(
            -period,
            -1
        )

        df = df.withColumn(
            f"rides_rolling_mean_{period}",
            F.avg("rides").over(rolling_window)
        )

    return df


# ==================================================
# TRAIN / TEST SPLIT
# ==================================================

def create_train_test_split(df):

    print("\nCreating chronological train/test split...")

    ordering = Window.orderBy("service_date")

    total_window = Window.partitionBy()

    df = (
        df
        .withColumn(
            "_row_number",
            F.row_number().over(ordering)
        )
        .withColumn(
            "_total_rows",
            F.count("*").over(total_window)
        )
        .withColumn(
            "split",
            F.when(
                F.col("_row_number")
                <= F.floor(
                    F.col("_total_rows") * TRAIN_RATIO
                ),
                "train"
            ).otherwise("test")
        )
        .drop(
            "_row_number",
            "_total_rows"
        )
    )

    return df


# ==================================================
# COMPLETE FEATURE ENGINEERING PIPELINE
# ==================================================

def engineer_features(df, mode):

    print("\n" + "=" * 60)
    print(f"FEATURE ENGINEERING: {mode.upper()}")
    print("=" * 60)

    # 1. Daily demand aggregation
    df = aggregate_daily_demand(df, mode)

    # 2. Validate continuous daily dates
    validate_daily_data(df, mode)

    # 3. Calendar features
    df = create_calendar_features(df)

    # 4. Lag features
    df = create_lag_features(df)

    # 5. Rolling averages
    df = create_rolling_features(df)

    # 6. Remove initial 30 days without
    #    sufficient historical demand
    df = df.filter(
        F.col("rides_lag_30").isNotNull()
    )

    # 7. Chronological train/test split
    df = create_train_test_split(df)

    return df


# ==================================================
# FEATURE OUTPUT VERIFICATION
# ==================================================

def verify_output(df, mode):

    print(f"\n{mode.upper()} FEATURE SUMMARY")

    df.groupBy("split").agg(
        F.count("*").alias("records"),
        F.min("service_date").alias("start_date"),
        F.max("service_date").alias("end_date")
    ).orderBy("split").show(truncate=False)

    print("\nFeature columns:")

    print(df.columns)

    print("\nSample engineered records:")

    df.orderBy("service_date").show(
        5,
        truncate=False
    )


# ==================================================
# SAVE FEATURES
# ==================================================

def save_features(df, path, mode):

    print(f"\nSaving {mode} features to {path}...")

    (
        df.write
        .mode("overwrite")
        .partitionBy("split")
        .parquet(path)
    )

    print(f"{mode.upper()} FEATURES SAVED SUCCESSFULLY")


# ==================================================
# MAIN PIPELINE
# ==================================================

def main():

    spark = get_spark_session(
        "TransitFeatureEngineering"
    )

    try:

        print("\n" + "=" * 60)
        print("PASSENGER DEMAND FEATURE ENGINEERING")
        print("=" * 60)

        # ------------------------------------------
        # LOAD INTEGRATED DATASETS
        # ------------------------------------------

        rail = load_dataset(
            spark,
            RAIL_PATH
        )

        bus = load_dataset(
            spark,
            BUS_PATH
        )

        print("\nIntegrated datasets loaded successfully.")

        # ------------------------------------------
        # RAIL FEATURE ENGINEERING
        # ------------------------------------------

        rail_features = engineer_features(
            rail,
            "rail"
        )

        verify_output(
            rail_features,
            "rail"
        )

        save_features(
            rail_features,
            RAIL_OUTPUT,
            "rail"
        )

        # ------------------------------------------
        # BUS FEATURE ENGINEERING
        # ------------------------------------------

        bus_features = engineer_features(
            bus,
            "bus"
        )

        verify_output(
            bus_features,
            "bus"
        )

        save_features(
            bus_features,
            BUS_OUTPUT,
            "bus"
        )

        # ------------------------------------------
        # COMPLETION
        # ------------------------------------------

        print("\n" + "=" * 60)

        print(
            "FEATURE ENGINEERING COMPLETED SUCCESSFULLY"
        )

        print("=" * 60)

        print(f"Rail output: {RAIL_OUTPUT}")
        print(f"Bus output: {BUS_OUTPUT}")

    finally:

        spark.stop()


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
