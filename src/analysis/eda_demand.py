
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RAIL_PATH = "/transit/integrated/rail"
BUS_PATH = "/transit/integrated/bus"

OUTPUT_DIR = "outputs/eda"

CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
STATS_DIR = os.path.join(OUTPUT_DIR, "statistics")


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

def load_dataset(spark, path):
    return spark.read.parquet(path)


# --------------------------------------------------
# DAILY PASSENGER DEMAND
# --------------------------------------------------

def daily_demand(df, mode):
    """
    Aggregate station-level or route-level records
    into total passenger demand per service date.

    Weather and holiday information is aggregated
    once per service date.
    """

    return (
        df.groupBy("service_date")
        .agg(
            F.sum("rides").alias(f"{mode}_rides"),

            F.max(
                F.col("is_holiday").cast("integer")
            ).alias("is_holiday"),

            F.avg("temperature_mean").alias("temperature_mean"),
            F.avg("temperature_max").alias("temperature_max"),
            F.avg("temperature_min").alias("temperature_min"),
            F.avg("precipitation").alias("precipitation"),
            F.avg("snowfall").alias("snowfall")
        )
    )


# --------------------------------------------------
# DESCRIPTIVE STATISTICS
# --------------------------------------------------

def save_descriptive_statistics(df, mode):

    stats = (
        df.select("rides")
        .summary(
            "count",
            "mean",
            "stddev",
            "min",
            "25%",
            "50%",
            "75%",
            "max"
        )
        .toPandas()
    )

    stats.to_csv(
        os.path.join(
            STATS_DIR,
            f"{mode}_descriptive_statistics.csv"
        ),
        index=False
    )

    print(f"\n{mode.upper()} DESCRIPTIVE STATISTICS")
    print(stats.to_string(index=False))


# --------------------------------------------------
# DATA COVERAGE
# --------------------------------------------------

def save_date_range(df, mode):

    result = df.agg(
        F.min("service_date").alias("start_date"),
        F.max("service_date").alias("end_date"),
        F.count("*").alias("records")
    ).first()

    print(f"\n{mode.upper()} DATA COVERAGE")
    print(f"Start date: {result['start_date']}")
    print(f"End date:   {result['end_date']}")
    print(f"Records:    {result['records']:,}")


# --------------------------------------------------
# YEARLY DEMAND
# --------------------------------------------------

def yearly_demand(daily_df, mode):

    return (
        daily_df
        .withColumn(
            "year",
            F.year("service_date")
        )
        .groupBy("year")
        .agg(
            F.sum(
                f"{mode}_rides"
            ).alias("total_rides")
        )
        .orderBy("year")
        .toPandas()
    )


# --------------------------------------------------
# MONTHLY SEASONALITY
# --------------------------------------------------

def monthly_seasonality(daily_df, mode):

    return (
        daily_df
        .withColumn(
            "month",
            F.month("service_date")
        )
        .groupBy("month")
        .agg(
            F.avg(
                f"{mode}_rides"
            ).alias("average_daily_rides")
        )
        .orderBy("month")
        .toPandas()
    )


# --------------------------------------------------
# YEARLY DEMAND CHART
# --------------------------------------------------

def plot_yearly_demand(rail_yearly, bus_yearly):

    plt.figure(figsize=(12, 6))

    plt.plot(
        rail_yearly["year"],
        rail_yearly["total_rides"],
        marker="o",
        label="Rail"
    )

    plt.plot(
        bus_yearly["year"],
        bus_yearly["total_rides"],
        marker="o",
        label="Bus"
    )

    plt.title(
        "Yearly Passenger Demand: Rail vs Bus"
    )

    plt.xlabel("Year")
    plt.ylabel("Total Passenger Rides")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "yearly_demand_comparison.png"
        ),
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# MONTHLY SEASONALITY CHART
# --------------------------------------------------

def plot_monthly_seasonality(
    rail_monthly,
    bus_monthly
):

    plt.figure(figsize=(12, 6))

    plt.plot(
        rail_monthly["month"],
        rail_monthly["average_daily_rides"],
        marker="o",
        label="Rail"
    )

    plt.plot(
        bus_monthly["month"],
        bus_monthly["average_daily_rides"],
        marker="o",
        label="Bus"
    )

    plt.title(
        "Average Daily Passenger Demand by Month"
    )

    plt.xlabel("Month")
    plt.ylabel("Average Daily Rides")

    plt.xticks(range(1, 13))

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "monthly_seasonality.png"
        ),
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# HOLIDAY COMPARISON
# --------------------------------------------------

def plot_holiday_comparison(daily):

    # Ensure the holiday column is one-dimensional
    daily = daily.copy()

    daily["is_holiday"] = (
        daily["is_holiday"].astype(int)
    )

    holiday_stats = (
        daily.groupby("is_holiday")[
            ["rail_rides", "bus_rides"]
        ]
        .mean()
    )

    holiday_stats.index = [
        "Non-holiday" if value == 0 else "Holiday"
        for value in holiday_stats.index
    ]

    holiday_stats.to_csv(
        os.path.join(
            STATS_DIR,
            "holiday_demand_comparison.csv"
        )
    )

    ax = holiday_stats.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        "Average Daily Passenger Demand: Holiday vs Non-holiday"
    )

    ax.set_xlabel("Day Category")
    ax.set_ylabel("Average Daily Rides")

    ax.tick_params(
        axis="x",
        rotation=0
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "holiday_demand_comparison.png"
        ),
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    os.makedirs(CHART_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    spark = get_spark_session(
        "TransitDemandEDA"
    )

    try:

        print("\nLoading integrated datasets...")

        rail = load_dataset(
            spark,
            RAIL_PATH
        )

        bus = load_dataset(
            spark,
            BUS_PATH
        )

        print("Datasets loaded successfully.")

        # ------------------------------------------
        # DESCRIPTIVE STATISTICS
        # ------------------------------------------

        save_descriptive_statistics(
            rail,
            "rail"
        )

        save_descriptive_statistics(
            bus,
            "bus"
        )

        # ------------------------------------------
        # DATA COVERAGE
        # ------------------------------------------

        save_date_range(
            rail,
            "rail"
        )

        save_date_range(
            bus,
            "bus"
        )

        # ------------------------------------------
        # DAILY DEMAND AGGREGATION
        # ------------------------------------------

        print(
            "\nCalculating daily passenger demand..."
        )

        rail_daily = daily_demand(
            rail,
            "rail"
        )

        bus_daily = daily_demand(
            bus,
            "bus"
        )

        # ------------------------------------------
        # YEARLY DEMAND
        # ------------------------------------------

        print("\nCalculating yearly demand...")

        rail_yearly = yearly_demand(
            rail_daily,
            "rail"
        )

        bus_yearly = yearly_demand(
            bus_daily,
            "bus"
        )

        rail_yearly.to_csv(
            os.path.join(
                STATS_DIR,
                "rail_yearly_demand.csv"
            ),
            index=False
        )

        bus_yearly.to_csv(
            os.path.join(
                STATS_DIR,
                "bus_yearly_demand.csv"
            ),
            index=False
        )

        # ------------------------------------------
        # MONTHLY SEASONALITY
        # ------------------------------------------

        print("\nCalculating monthly seasonality...")

        rail_monthly = monthly_seasonality(
            rail_daily,
            "rail"
        )

        bus_monthly = monthly_seasonality(
            bus_daily,
            "bus"
        )

        rail_monthly.to_csv(
            os.path.join(
                STATS_DIR,
                "rail_monthly_seasonality.csv"
            ),
            index=False
        )

        bus_monthly.to_csv(
            os.path.join(
                STATS_DIR,
                "bus_monthly_seasonality.csv"
            ),
            index=False
        )

        # ------------------------------------------
        # COMBINE DAILY DEMAND
        # ------------------------------------------

        print(
            "\nCombining daily rail and bus demand..."
        )

        # Select only the required columns.
        # This prevents duplicate is_holiday columns.

        combined = (
            rail_daily.select(
                "service_date",
                "rail_rides",
                "is_holiday"
            )
            .join(
                bus_daily.select(
                    "service_date",
                    "bus_rides"
                ),
                on="service_date",
                how="inner"
            )
        )

        daily_pd = (
            combined
            .orderBy("service_date")
            .toPandas()
        )

        daily_pd.to_csv(
            os.path.join(
                STATS_DIR,
                "combined_daily_demand.csv"
            ),
            index=False
        )

        # ------------------------------------------
        # GENERATE CHARTS
        # ------------------------------------------

        print("\nGenerating EDA charts...")

        plot_yearly_demand(
            rail_yearly,
            bus_yearly
        )

        plot_monthly_seasonality(
            rail_monthly,
            bus_monthly
        )

        plot_holiday_comparison(
            daily_pd
        )

        # ------------------------------------------
        # COMPLETION
        # ------------------------------------------

        print("\n" + "=" * 60)

        print(
            "PASSENGER DEMAND EDA COMPLETED SUCCESSFULLY"
        )

        print("=" * 60)

        print(f"Charts: {CHART_DIR}")
        print(f"Statistics: {STATS_DIR}")

    finally:

        spark.stop()


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
