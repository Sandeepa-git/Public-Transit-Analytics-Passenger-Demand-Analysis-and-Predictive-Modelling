
import re

from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.common.spark_session import get_spark_session


# ============================================================
# 1. CONFIGURATION
# ============================================================

APP_NAME = "ChicagoWeatherDataCleaning"

RAW_PATH = (
    "/transit/raw/weather/"
    "chicago_historical_weather.csv"
)

CURATED_PATH = "/transit/curated/weather"

INVALID_PATH = "/transit/quality/invalid/weather"

DUPLICATE_PATH = "/transit/quality/duplicates/weather"


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

spark = get_spark_session(APP_NAME)

try:

    # ========================================================
    # 3. READ RAW CSV AND SKIP METADATA
    # ========================================================

    print("\nReading Chicago historical weather dataset...")

    raw_lines = spark.sparkContext.textFile(RAW_PATH)

    # Skip:
    # Line 1: Metadata column names
    # Line 2: Metadata values
    # Line 3: Empty line
    # Line 4: Actual weather header is retained

    weather_lines = (
        raw_lines
        .zipWithIndex()
        .filter(lambda row: row[1] >= 3)
        .map(lambda row: row[0])
    )

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .option("mode", "PERMISSIVE")
        .csv(weather_lines)
    )

    print("\nWeather columns detected:")
    print(df.columns)

    raw_count = df.count()

    print("\nRaw weather records:", raw_count)

    if raw_count == 0:
        raise ValueError("No weather records found.")


    # ========================================================
    # 4. STANDARDIZE COLUMN NAMES
    # ========================================================

    for column in df.columns:

        clean_name = re.sub(
            r"\s*\([^)]*\)",
            "",
            column
        )

        clean_name = (
            clean_name.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        df = df.withColumnRenamed(
            column,
            clean_name
        )

    print("\nStandardized columns:")
    print(df.columns)


    # ========================================================
    # 5. RENAME WEATHER COLUMNS
    # ========================================================

    COLUMN_MAPPING = {

        "time": "service_date",

        "temperature_2m_mean": "temperature_mean",

        "temperature_2m_max": "temperature_max",

        "temperature_2m_min": "temperature_min",

        "precipitation_sum": "precipitation",

        "snowfall_sum": "snowfall"
    }

    for old_name, new_name in COLUMN_MAPPING.items():

        if old_name not in df.columns:

            raise ValueError(
                f"Required weather column missing: {old_name}. "
                f"Available columns: {df.columns}"
            )

        df = df.withColumnRenamed(
            old_name,
            new_name
        )

    print("\nWeather columns successfully mapped.")


    # ========================================================
    # 6. CONVERT DATA TYPES
    # ========================================================

    print("\nConverting data types...")

    df = df.withColumn(
        "service_date",
        F.to_date(
            F.trim(F.col("service_date")),
            "yyyy-MM-dd"
        )
    )

    weather_columns = [
        "temperature_mean",
        "temperature_max",
        "temperature_min",
        "precipitation",
        "snowfall"
    ]

    for column in weather_columns:

        df = df.withColumn(
            column,
            F.when(
                F.trim(F.col(column)).isin(
                    "", "NA", "N/A", "null", "NULL", "-"
                ),
                None
            ).otherwise(
                F.col(column).cast(T.DoubleType())
            )
        )


    # ========================================================
    # 7. SELECT REQUIRED COLUMNS
    # ========================================================

    df = df.select(
        "service_date",
        "temperature_mean",
        "temperature_max",
        "temperature_min",
        "precipitation",
        "snowfall"
    )


    # ========================================================
    # 8. REMOVE EXACT DUPLICATES
    # ========================================================

    print("\nRemoving exact duplicate records...")

    before_deduplication = df.count()

    deduplicated_df = df.dropDuplicates()

    duplicate_count = (
        before_deduplication - deduplicated_df.count()
    )

    if duplicate_count > 0:

        duplicates_df = df.exceptAll(deduplicated_df)

        (
            duplicates_df.write
            .mode("overwrite")
            .parquet(DUPLICATE_PATH)
        )

    df = deduplicated_df

    print("Duplicate records removed:", duplicate_count)


    # ========================================================
    # 9. DATA QUALITY VALIDATION
    # ========================================================

    print("\nValidating weather records...")

    invalid_condition = (

        F.col("service_date").isNull()

        | (
            F.col("temperature_max").isNotNull()
            & F.col("temperature_min").isNotNull()
            & (
                F.col("temperature_max")
                < F.col("temperature_min")
            )
        )

        | (
            F.col("precipitation").isNotNull()
            & (F.col("precipitation") < 0)
        )

        | (
            F.col("snowfall").isNotNull()
            & (F.col("snowfall") < 0)
        )
    )

    invalid_df = df.filter(invalid_condition)

    valid_df = df.filter(~invalid_condition)

    invalid_count = invalid_df.count()

    print("Invalid records:", invalid_count)

    if invalid_count > 0:

        (
            invalid_df.write
            .mode("overwrite")
            .parquet(INVALID_PATH)
        )

        print("Invalid records saved to:", INVALID_PATH)


    # ========================================================
    # 10. CHECK DUPLICATE DATES
    # ========================================================

    print("\nChecking duplicate weather dates...")

    duplicate_dates = (
        valid_df
        .groupBy("service_date")
        .count()
        .filter(F.col("count") > 1)
    )

    duplicate_date_count = duplicate_dates.count()

    if duplicate_date_count > 0:

        print(
            "WARNING: Multiple weather records found "
            "for the same date."
        )

        conflicting_records = (
            valid_df
            .join(
                duplicate_dates.select("service_date"),
                on="service_date",
                how="inner"
            )
        )

        conflicting_records.show(20, truncate=False)

        raise ValueError(
            "Duplicate weather dates detected. "
            "Resolve them before creating the curated dataset."
        )


    # ========================================================
    # 11. ADD YEAR AND MONTH PARTITIONS
    # ========================================================

    print("\nCreating year and month partitions...")

    valid_df = (
        valid_df
        .withColumn(
            "year",
            F.year("service_date")
        )
        .withColumn(
            "month",
            F.month("service_date")
        )
    )


    # ========================================================
    # 12. FINAL DATASET
    # ========================================================

    final_df = valid_df.select(
        "service_date",
        "temperature_mean",
        "temperature_max",
        "temperature_min",
        "precipitation",
        "snowfall",
        "year",
        "month"
    )


    # ========================================================
    # 13. SAVE CLEANED DATA TO HDFS
    # ========================================================

    print("\nWriting cleaned weather data to HDFS...")

    (
        final_df.write
        .mode("overwrite")
        .partitionBy("year", "month")
        .parquet(CURATED_PATH)
    )


    # ========================================================
    # 14. FINAL DATA QUALITY REPORT
    # ========================================================

    final_count = final_df.count()

    print("\n")
    print("=" * 55)
    print("       CHICAGO WEATHER PREPROCESSING REPORT")
    print("=" * 55)

    print(f"Raw records:              {raw_count}")
    print(f"Exact duplicates:         {duplicate_count}")
    print(f"Invalid records:          {invalid_count}")
    print(f"Duplicate dates:          {duplicate_date_count}")
    print(f"Final cleaned records:    {final_count}")

    print("\nHDFS Output:")
    print(CURATED_PATH)

    print("\nFinal Schema:")

    final_df.printSchema()

    print("\nCleaned Weather Sample:")

    final_df.show(10, truncate=False)

    print("\nWeather preprocessing completed successfully!")

    print("=" * 55)


finally:

    spark.stop()
