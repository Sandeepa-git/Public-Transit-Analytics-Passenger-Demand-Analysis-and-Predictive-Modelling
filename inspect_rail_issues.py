from pyspark.sql import functions as F
from src.common.spark_session import get_spark_session

spark = get_spark_session("RailIssuesInspection")
BASE = "hdfs://localhost:8020/transit"

try:
    print("\n" + "=" * 65)
    print("RAW RAIL DUPLICATE INVESTIGATION")
    print("=" * 65)

    raw = (
        spark.read
        .option("header", "true")
        .option("sep", ";")
        .option("quote", '"')
        .option("escape", '"')
        .option("inferSchema", "false")
        .option("mode", "FAILFAST")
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

    duplicates = (
        raw.groupBy("station_id", "date")
        .count()
        .filter(F.col("count") > 1)
    )

    print("\nDuplicate business-key groups:")
    print(duplicates.count())

    print("\nSample duplicate keys:")
    duplicates.orderBy(F.desc("count")).show(20, truncate=False)

    print("\nFull RAW duplicate records:")
    raw.join(
        duplicates.select("station_id", "date"),
        ["station_id", "date"],
        "inner"
    ).orderBy("station_id", "date").show(30, truncate=False)

    print("\n" + "=" * 65)
    print("CURATED RAIL SCHEMA INVESTIGATION")
    print("=" * 65)

    curated = spark.read.parquet(BASE + "/curated/rail")

    print("\nCURATED RAIL SCHEMA:")
    curated.printSchema()

    print("\nCURATED RAIL COLUMNS:")
    print(curated.columns)

    print("\nSAMPLE CURATED RECORDS:")
    curated.show(10, truncate=False)

    print("\nCURATED RAIL RECORD COUNT:")
    print(curated.count())

finally:
    spark.stop()