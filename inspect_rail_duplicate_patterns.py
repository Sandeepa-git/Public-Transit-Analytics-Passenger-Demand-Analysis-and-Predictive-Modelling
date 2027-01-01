from pyspark.sql import functions as F
from src.common.spark_session import get_spark_session

spark = get_spark_session("RailDuplicatePatterns")
BASE = "hdfs://localhost:8020/transit"

try:
    raw = (
        spark.read
        .option("header", "true")
        .option("sep", ";")
        .option("inferSchema", "false")
        .csv(BASE + "/raw/rail")
    )

    raw = (
        raw
        .withColumn("station_id", F.col("station_id").cast("integer"))
        .withColumn("date", F.to_date("date", "MM/dd/yyyy"))
        .withColumn(
            "rides",
            F.regexp_replace("rides", ",", "").cast("long")
        )
    )

    keys = ["station_id", "date"]

    print("\n========== RAW DATA SUMMARY ==========")
    print("Total RAW records:", raw.count())

    duplicates = (
        raw.groupBy(*keys)
        .count()
        .filter(F.col("count") > 1)
    )

    print("Duplicate groups:", duplicates.count())

    print("\n========== DUPLICATE GROUP DISTRIBUTION ==========")
    duplicates.groupBy("count").count().show()

    print("\n========== DUPLICATE RECORD ANALYSIS ==========")

    duplicate_records = raw.join(
        duplicates.select(*keys),
        keys,
        "inner"
    )

    duplicate_records.agg(
        F.count("*").alias("total_duplicate_records"),
        F.countDistinct(
            F.struct("station_id", "date", "stationname",
                     "daytype", "rides")
        ).alias("distinct_full_records")
    ).show(truncate=False)

    print("\n========== DUPLICATE VARIATIONS ==========")

    duplicate_records.groupBy(*keys).agg(
        F.count("*").alias("records"),
        F.countDistinct("stationname").alias("station_names"),
        F.countDistinct("daytype").alias("day_types"),
        F.countDistinct("rides").alias("ride_values")
    ).orderBy(F.desc("records")).show(30, truncate=False)

    print("\n========== DATES WITH MOST DUPLICATES ==========")

    duplicates.groupBy("date").agg(
        F.count("*").alias("duplicate_station_groups")
    ).orderBy(
        F.desc("duplicate_station_groups")
    ).show(20, truncate=False)

    print("\n========== CURATED DUPLICATE CHECK ==========")

    curated = spark.read.parquet(BASE + "/curated/rail")

    curated_duplicates = (
        curated.groupBy("station_id", "service_date")
        .count()
        .filter(F.col("count") > 1)
    )

    print(
        "CURATED duplicate business keys:",
        curated_duplicates.count()
    )

    print("\n========== COMPLETED ==========")

finally:
    spark.stop()