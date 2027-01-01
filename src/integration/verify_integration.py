from pyspark.sql import functions as F
from src.common.spark_session import get_spark_session

DATASETS = {
    "rail": {
        "source": "/transit/curated/rail",
        "integrated": "/transit/integrated/rail",
        "expected": 1345403
    },
    "bus": {
        "source": "/transit/curated/bus",
        "integrated": "/transit/integrated/bus",
        "expected": 1131237
    }
}


def verify_dataset(spark, name, paths):
    print("\n" + "=" * 60)
    print(f"VERIFYING {name.upper()}")
    print("=" * 60)

    source = spark.read.parquet(paths["source"])
    data = spark.read.parquet(paths["integrated"])

    source_count = source.count()
    integrated_count = data.count()

    missing_weather = data.filter(
        F.col("temperature_mean").isNull()
    ).count()

    missing_weather_fields = data.filter(
        F.col("temperature_max").isNull() |
        F.col("temperature_min").isNull() |
        F.col("precipitation").isNull() |
        F.col("snowfall").isNull()
    ).count()

    print(f"Source records:             {source_count:,}")
    print(f"Integrated records:         {integrated_count:,}")
    print(f"Expected records:           {paths['expected']:,}")
    print(f"Missing mean temperature:   {missing_weather:,}")
    print(f"Missing other weather data: {missing_weather_fields:,}")

    print("\nHoliday distribution:")
    data.groupBy("is_holiday").count().show()

    print("Date range:")
    data.select(
        F.min("service_date").alias("first_date"),
        F.max("service_date").alias("last_date")
    ).show()

    print("Schema:")
    data.printSchema()

    print("Sample records:")
    data.show(5, truncate=False)

    if source_count != integrated_count:
        raise ValueError(f"{name}: Source and integrated counts differ.")

    if integrated_count != paths["expected"]:
        raise ValueError(f"{name}: Unexpected record count.")

    if missing_weather > 0 or missing_weather_fields > 0:
        raise ValueError(f"{name}: Missing weather values detected.")

    print(f"{name.upper()} VERIFICATION PASSED")


def main():
    spark = get_spark_session("TransitIntegrationVerification")

    try:
        for name, paths in DATASETS.items():
            verify_dataset(spark, name, paths)

        print("\n" + "=" * 60)
        print("ALL INTEGRATION VERIFICATIONS PASSED")
        print("=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
