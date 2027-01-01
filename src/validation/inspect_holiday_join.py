
from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session

BASE = "hdfs://localhost:8020/transit"

HOLIDAY_PATH = f"{BASE}/curated/holidays"


def inspect_dataset(spark, name, path, holidays):

    print("\n" + "=" * 65)
    print(f"HOLIDAY JOIN ANALYSIS: {name}")
    print("=" * 65)

    df = spark.read.parquet(path)

    total = df.count()

    print(f"Total records: {total:,}")

    if "service_date" not in df.columns:
        print("WARNING: service_date column not found.")
        print("Available columns:", df.columns)
        return

    print("\nSchema:")
    df.printSchema()

    print("\nHoliday column analysis:")

    for column in ["holiday_name", "holiday_type"]:
        if column in df.columns:

            df.agg(
                F.count(F.col(column)).alias("matched"),
                F.count(
                    F.when(F.col(column).isNull(), 1)
                ).alias("nulls")
            ).show()

    if "is_holiday" in df.columns:
        print("\nHoliday flag distribution:")
        df.groupBy("is_holiday").count().show()

    dates = df.select("service_date").distinct()

    matched_dates = (
        dates.join(
            holidays.select("holiday_date").distinct(),
            dates.service_date == holidays.holiday_date,
            "left_semi"
        )
    )

    unmatched_dates = (
        dates.join(
            holidays.select("holiday_date").distinct(),
            dates.service_date == holidays.holiday_date,
            "left_anti"
        )
    )

    print("\nDate matching analysis:")

    print(f"Distinct service dates: {dates.count():,}")
    print(f"Dates matching holidays: {matched_dates.count():,}")
    print(f"Dates without holidays: {unmatched_dates.count():,}")

    print("\nSample matched holiday records:")

    (
        df.filter(F.col("holiday_name").isNotNull())
        .select(
            "service_date",
            "holiday_name",
            "holiday_type"
        )
        .distinct()
        .show(15, truncate=False)
    )


def main():

    spark = get_spark_session("HolidayJoinInspection")

    try:

        holidays = spark.read.parquet(HOLIDAY_PATH)

        print("\nCURATED HOLIDAY DATASET")

        holidays.printSchema()

        print("Total holiday records:", holidays.count())

        holidays.select(
            F.min("holiday_date").alias("start_date"),
            F.max("holiday_date").alias("end_date")
        ).show()

        for name, path in [
            ("INTEGRATED BUS", f"{BASE}/integrated/bus"),
            ("INTEGRATED RAIL", f"{BASE}/integrated/rail"),
        ]:

            inspect_dataset(
                spark,
                name,
                path,
                holidays
            )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
