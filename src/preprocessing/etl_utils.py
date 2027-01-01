
from pyspark.sql import functions as F


def parse_service_date(column):
    """Parse common CSV date formats."""

    return F.coalesce(
        F.to_date(column, "yyyy-MM-dd"),
        F.to_date(column, "MM/dd/yyyy"),
        F.to_date(column, "M/d/yyyy"),
        F.to_date(column, "dd/MM/yyyy"),
        F.to_date(column, "yyyy/MM/dd")
    )


def normalize_text(column):
    return F.when(
        F.trim(column) == "",
        None
    ).otherwise(F.trim(column))


def numeric_value(column):
    return F.regexp_replace(
        F.trim(column),
        ",",
        ""
    )


def add_partitions(df):
    return (
        df
        .withColumn("year", F.year("service_date"))
        .withColumn("month", F.month("service_date"))
    )


def save_partitioned_parquet(df, path):
    (
        add_partitions(df)
        .write
        .mode("overwrite")
        .partitionBy("year", "month")
        .parquet(path)
    )


def save_parquet(df, path):
    (
        df.write
        .mode("overwrite")
        .parquet(path)
    )


def show_quality(df, name):

    print("\n" + "=" * 60)
    print(f"QUALITY REPORT: {name}")
    print("=" * 60)

    print("Total records:", df.count())

    print("Columns:", df.columns)

    print("\nSchema:")
    df.printSchema()

    print("\nSample:")
    df.show(10, truncate=False)

    print("\nMissing values:")

    df.select([
        F.count(
            F.when(F.col(c).isNull(), 1)
        ).alias(c)
        for c in df.columns
    ]).show(truncate=False)
