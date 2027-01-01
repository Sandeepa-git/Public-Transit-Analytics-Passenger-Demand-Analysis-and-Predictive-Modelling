from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session


BASE = "hdfs://localhost:8020/transit"


def inspect_nulls(spark, name, path):
    print("\n" + "=" * 65)
    print(f"NULL ANALYSIS: {name}")
    print("=" * 65)

    df = spark.read.parquet(path)

    total = df.count()

    expressions = [
        F.sum(
            F.when(F.col(c).isNull(), 1).otherwise(0)
        ).alias(c)
        for c in df.columns
    ]

    result = df.agg(*expressions).first()

    for column, count in zip(df.columns, result):
        count = int(count or 0)

        if count > 0:
            percentage = (
                count / total * 100 if total else 0
            )

            print(
                f"{column}: {count:,} "
                f"({percentage:.2f}%)"
            )


def inspect_weather(spark):
    print("\n" + "=" * 65)
    print("RAW WEATHER CSV INSPECTION")
    print("=" * 65)

    path = f"{BASE}/raw/weather"

    raw = spark.read.text(path)

    print("\nFirst 15 raw lines:")

    raw.show(15, truncate=False)

    print("\nParsed CSV schema:")

    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("sep", ",")
        .csv(path)
    )

    df.printSchema()

    print("\nAvailable columns:")
    print(df.columns)

    print("\nFirst 5 parsed records:")
    df.show(5, truncate=False)


def main():
    spark = get_spark_session(
        "DataQualityIssueInspection"
    )

    try:
        for name, path in [
            (
                "INTEGRATED BUS",
                f"{BASE}/integrated/bus"
            ),
            (
                "INTEGRATED RAIL",
                f"{BASE}/integrated/rail"
            ),
            (
                "FEATURES BUS",
                f"{BASE}/features/bus"
            ),
            (
                "FEATURES RAIL",
                f"{BASE}/features/rail"
            ),
        ]:
            inspect_nulls(spark, name, path)

        inspect_weather(spark)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()