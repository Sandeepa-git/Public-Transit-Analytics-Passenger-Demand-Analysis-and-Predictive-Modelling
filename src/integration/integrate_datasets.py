from pyspark.sql import functions as F
from src.common.spark_session import get_spark_session


INPUTS = {
    "rail": "/transit/curated/rail",
    "bus": "/transit/curated/bus",
    "weather": "/transit/curated/weather",
    "holidays": "/transit/curated/holidays",
}

OUTPUTS = {
    "rail": "/transit/integrated/rail",
    "bus": "/transit/integrated/bus",
}


def integrate_ridership(ridership, weather, holidays, name):
    print(f"\nIntegrating {name.upper()} data...")

    original_count = ridership.count()

    r = ridership.alias("r")
    w = weather.alias("w")
    h = holidays.alias("h")

    result = (
        r.join(
            w,
            F.col("r.service_date") == F.col("w.service_date"),
            "left"
        )
        .join(
            h,
            F.col("r.service_date") == F.col("h.holiday_date"),
            "left"
        )
        .select(
            "r.*",
            F.col("w.temperature_mean"),
            F.col("w.temperature_max"),
            F.col("w.temperature_min"),
            F.col("w.precipitation"),
            F.col("w.snowfall"),
            F.coalesce(
                F.col("h.is_holiday"),
                F.lit(False)
            ).alias("is_holiday"),
            F.col("h.holiday_name"),
            F.col("h.holiday_type")
        )
    )

    integrated_count = result.count()

    print(f"Original records:   {original_count:,}")
    print(f"Integrated records: {integrated_count:,}")

    if original_count != integrated_count:
        raise ValueError(
            f"{name.upper()} record count changed during integration. "
            "Output will not be written."
        )

    missing_weather = result.filter(
        F.col("temperature_mean").isNull()
    ).count()

    if missing_weather > 0:
        raise ValueError(
            f"{name.upper()} has {missing_weather} records without weather."
        )

    output_path = OUTPUTS[name]

    (
        result.write
        .mode("overwrite")
        .partitionBy("year", "month")
        .parquet(output_path)
    )

    print(f"Saved successfully: {output_path}")

    return result


def main():
    spark = get_spark_session("TransitDatasetIntegration")

    try:
        print("Loading curated datasets...")

        rail = spark.read.parquet(INPUTS["rail"])
        bus = spark.read.parquet(INPUTS["bus"])
        weather = spark.read.parquet(INPUTS["weather"])
        holidays = spark.read.parquet(INPUTS["holidays"])

        # Keep only required weather columns.
        weather = weather.select(
            "service_date",
            "temperature_mean",
            "temperature_max",
            "temperature_min",
            "precipitation",
            "snowfall"
        )

        # Keep only required holiday columns.
        holidays = holidays.select(
            F.col("holiday_date"),
            F.col("holiday_name"),
            F.col("holiday_type"),
            F.col("is_holiday")
        )

        integrate_ridership(
            rail, weather, holidays, "rail"
        )

        integrate_ridership(
            bus, weather, holidays, "bus"
        )

        print("\n" + "=" * 60)
        print("DATASET INTEGRATION COMPLETED SUCCESSFULLY")
        print("=" * 60)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
