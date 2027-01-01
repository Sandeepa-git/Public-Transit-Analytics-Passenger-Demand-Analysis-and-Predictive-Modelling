
from pyspark.sql import functions as F
from src.common.spark_session import get_spark_session

RAW_PATH = (
    "hdfs://localhost:8020/transit/raw/weather/"
    "chicago_historical_weather.csv"
)

CURATED_PATH = "hdfs://localhost:8020/transit/curated/weather"


def main():
    spark = get_spark_session("WeatherDatasetVerification")

    try:
        print("\n" + "=" * 65)
        print("RAW WEATHER HEADER VERIFICATION")
        print("=" * 65)

        raw_lines = spark.sparkContext.textFile(RAW_PATH)

        weather_lines = (
            raw_lines.zipWithIndex()
            .filter(lambda row: row[1] >= 3)
            .map(lambda row: row[0])
        )

        raw = (
            spark.read
            .option("header", True)
            .option("inferSchema", False)
            .csv(weather_lines)
        )

        print("Raw weather columns:", raw.columns)

        print("\n" + "=" * 65)
        print("CURATED WEATHER VERIFICATION")
        print("=" * 65)

        weather = spark.read.parquet(CURATED_PATH)

        print("\nSchema:")
        weather.printSchema()

        total = weather.count()

        print(f"\nTotal curated records: {total:,}")

        print("\nDate coverage:")
        weather.select(
            F.min("service_date").alias("start_date"),
            F.max("service_date").alias("end_date")
        ).show(truncate=False)

        print("\nNull values:")

        weather.select([
            F.sum(
                F.when(F.col(c).isNull(), 1).otherwise(0)
            ).alias(c)
            for c in weather.columns
        ]).show(truncate=False)

        print("\nYear coverage:")
        weather.groupBy("year").count().orderBy("year").show()

        print("\nSample records:")
        weather.orderBy("service_date").show(10, truncate=False)

        print("\nWeather verification completed.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
