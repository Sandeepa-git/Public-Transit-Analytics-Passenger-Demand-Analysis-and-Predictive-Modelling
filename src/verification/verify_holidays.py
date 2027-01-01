from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "VerifyHolidayData"
PATH = "/transit/curated/holidays"


# ============================================================
# START SPARK
# ============================================================

spark = get_spark_session(APP_NAME)


try:

    df = spark.read.parquet(PATH)

    print("\n========== HOLIDAY DATA SCHEMA ==========")
    df.printSchema()

    print("\n========== SAMPLE HOLIDAY RECORDS ==========")
    df.show(20, truncate=False)

    # --------------------------------------------------------
    # TOTAL RECORDS
    # --------------------------------------------------------

    print("\n========== TOTAL RECORDS ==========")

    total_records = df.count()
    print(f"Total records: {total_records}")

    # --------------------------------------------------------
    # NULL VALIDATION
    # --------------------------------------------------------

    print("\n========== NULL VALIDATION ==========")

    df.select([
        F.count(
            F.when(F.col(c).isNull(), c)
        ).alias(c)
        for c in df.columns
    ]).show(truncate=False)

    # --------------------------------------------------------
    # DUPLICATE VALIDATION
    # --------------------------------------------------------

    print("\n========== DUPLICATE VALIDATION ==========")

    duplicate_count = (
        df.groupBy("holiday_date", "holiday_name")
          .count()
          .filter(F.col("count") > 1)
          .count()
    )

    print(f"Duplicate records: {duplicate_count}")

    # --------------------------------------------------------
    # YEAR DISTRIBUTION
    # --------------------------------------------------------

    print("\n========== YEAR DISTRIBUTION ==========")

    df.groupBy("year") \
      .count() \
      .orderBy("year") \
      .show(50, truncate=False)

    # --------------------------------------------------------
    # DATE CONSISTENCY VALIDATION
    # --------------------------------------------------------

    print("\n========== DATE CONSISTENCY ==========")

    inconsistent_dates = df.filter(
        (F.year("holiday_date") != F.col("year")) |
        (F.month("holiday_date") != F.col("month"))
    ).count()

    print(f"Inconsistent year/month records: {inconsistent_dates}")

    # --------------------------------------------------------
    # HOLIDAY TYPE DISTRIBUTION
    # --------------------------------------------------------

    print("\n========== HOLIDAY TYPE DISTRIBUTION ==========")

    df.groupBy("holiday_type") \
      .count() \
      .orderBy("holiday_type") \
      .show(truncate=False)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== FINAL VERIFICATION SUMMARY ==========")

    print(f"Total records: {total_records}")
    print(f"Duplicate records: {duplicate_count}")
    print(f"Inconsistent dates: {inconsistent_dates}")

    if duplicate_count == 0 and inconsistent_dates == 0:
        print("HOLIDAY DATA VERIFICATION PASSED")
    else:
        print("HOLIDAY DATA REQUIRES FURTHER REVIEW")

finally:
    spark.stop()
