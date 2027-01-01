
from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session


# ============================================================
# 1. CONFIGURATION
# ============================================================

APP_NAME = "ChicagoTransitHolidayDataCleaning"

RAW_PATH = (
    "/transit/raw/holidays/"
    "us_holidays.csv"
)

CURATED_PATH = (
    "/transit/curated/holidays"
)

INVALID_PATH = (
    "/transit/quality/invalid/holidays"
)


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

spark = get_spark_session(APP_NAME)

print("\nStarting Chicago holiday data cleaning...")


try:

    # ========================================================
    # 3. READ RAW HOLIDAY DATA FROM HDFS
    # ========================================================

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .csv(RAW_PATH)
    )

    raw_count = df.count()

    print("\nRaw holiday records:", raw_count)

    print("\nRaw dataset sample:")

    df.show(10, truncate=False)


    # ========================================================
    # 4. VALIDATE REQUIRED COLUMNS
    # ========================================================

    required_columns = [
        "holiday_date",
        "holiday_name",
        "holiday_type"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


    # ========================================================
    # 5. STANDARDIZE COLUMN NAMES
    # ========================================================

    for column in df.columns:

        df = df.withColumnRenamed(
            column,
            column.strip().lower()
        )


    # ========================================================
    # 6. STANDARDIZE DATA VALUES
    # ========================================================

    df = (
        df
        .withColumn(
            "holiday_date",
            F.trim(F.col("holiday_date"))
        )
        .withColumn(
            "holiday_name",
            F.trim(F.col("holiday_name"))
        )
        .withColumn(
            "holiday_type",
            F.lower(F.trim(F.col("holiday_type")))
        )
    )


    # ========================================================
    # 7. PARSE HOLIDAY DATE
    # ========================================================

    df = df.withColumn(
        "parsed_date",
        F.to_date(
            F.col("holiday_date"),
            "yyyy-MM-dd"
        )
    )


    # ========================================================
    # 8. DATA QUALITY VALIDATION
    # ========================================================

    df = df.withColumn(
        "rejection_reason",

        F.concat_ws(
            ", ",

            F.when(
                F.col("holiday_date").isNull()
                | (F.col("holiday_date") == ""),
                F.lit("Missing holiday date")
            ),

            F.when(
                F.col("parsed_date").isNull(),
                F.lit("Invalid holiday date")
            ),

            F.when(
                F.col("holiday_name").isNull()
                | (F.col("holiday_name") == ""),
                F.lit("Missing holiday name")
            ),

            F.when(
                F.col("holiday_type").isNull()
                | ~F.col("holiday_type").isin(
                    "federal",
                    "state"
                ),
                F.lit("Invalid holiday type")
            )
        )
    )


    # ========================================================
    # 9. SEPARATE VALID AND INVALID RECORDS
    # ========================================================

    invalid_df = df.filter(
        F.col("rejection_reason") != ""
    )

    valid_df = df.filter(
        F.col("rejection_reason") == ""
    )

    invalid_count = invalid_df.count()

    valid_before_dedup = valid_df.count()

    print("\nValid records before deduplication:",
          valid_before_dedup)

    print("Invalid records:", invalid_count)


    # ========================================================
    # 10. REMOVE EXACT DUPLICATE RECORDS
    # ========================================================

    valid_df = valid_df.dropDuplicates([
        "parsed_date",
        "holiday_name",
        "holiday_type"
    ])

    valid_count = valid_df.count()

    duplicate_count = (
        valid_before_dedup - valid_count
    )

    print("Duplicate records removed:", duplicate_count)


    # ========================================================
    # 11. GROUP HOLIDAYS BY DATE
    # ========================================================

    # Preserve multiple holiday names and classifications
    # when they occur on the same date.

    curated_df = (
        valid_df
        .groupBy("parsed_date")
        .agg(

            F.concat_ws(
                "; ",
                F.array_sort(
                    F.collect_set("holiday_name")
                )
            ).alias("holiday_name"),

            F.concat_ws(
                ", ",
                F.array_sort(
                    F.collect_set("holiday_type")
                )
            ).alias("holiday_type")
        )
    )


    # ========================================================
    # 12. GENERATE FINAL FEATURES
    # ========================================================

    curated_df = (
        curated_df

        .withColumnRenamed(
            "parsed_date",
            "holiday_date"
        )

        .withColumn(
            "is_holiday",
            F.lit(True)
        )

        .withColumn(
            "year",
            F.year("holiday_date")
        )

        .withColumn(
            "month",
            F.month("holiday_date")
        )

        .select(
            "holiday_date",
            "holiday_name",
            "holiday_type",
            "is_holiday",
            "year",
            "month"
        )
    )


    # ========================================================
    # 13. SAVE INVALID RECORDS TO HDFS
    # ========================================================

    invalid_output = invalid_df.select(
        "holiday_date",
        "holiday_name",
        "holiday_type",
        "rejection_reason"
    )

    (
        invalid_output
        .write
        .mode("overwrite")
        .parquet(INVALID_PATH)
    )

    print("\nInvalid records saved:", INVALID_PATH)


    # ========================================================
    # 14. SAVE CURATED HOLIDAY DATA TO HDFS
    # ========================================================

    (
        curated_df
        .write
        .mode("overwrite")
        .partitionBy("year", "month")
        .parquet(CURATED_PATH)
    )

    print("Curated records saved:", CURATED_PATH)


    # ========================================================
    # 15. DATA QUALITY SUMMARY
    # ========================================================

    final_count = curated_df.count()

    combined_count = valid_count - final_count

    print("\n========================================")
    print("HOLIDAY DATA CLEANING SUMMARY")
    print("========================================")

    print("Raw records:", raw_count)

    print("Valid records before deduplication:",
          valid_before_dedup)

    print("Duplicate records removed:",
          duplicate_count)

    print("Invalid records:", invalid_count)

    print("Final unique-date records:", final_count)

    print("Multiple records combined by date:",
          combined_count)

    print("========================================")


    # ========================================================
    # 16. FINAL SCHEMA
    # ========================================================

    print("\nFinal curated schema:")

    curated_df.printSchema()


    # ========================================================
    # 17. DISPLAY SAMPLE CURATED RECORDS
    # ========================================================

    print("\nSample curated holiday records:")

    curated_df.orderBy(
        "holiday_date"
    ).show(
        20,
        truncate=False
    )


    # ========================================================
    # 18. HOLIDAY TYPE DISTRIBUTION
    # ========================================================

    print("\nHoliday type distribution:")

    curated_df.groupBy(
        "holiday_type"
    ).count().show(
        truncate=False
    )


    # ========================================================
    # 19. YEAR DISTRIBUTION
    # ========================================================

    print("\nHoliday year distribution:")

    curated_df.groupBy(
        "year"
    ).count().orderBy(
        "year"
    ).show(40)


    # ========================================================
    # 20. COMPLETION
    # ========================================================

    print("\nHoliday data cleaning completed successfully!")

finally:

    # ========================================================
    # 21. STOP SPARK SESSION
    # ========================================================

    spark.stop()
