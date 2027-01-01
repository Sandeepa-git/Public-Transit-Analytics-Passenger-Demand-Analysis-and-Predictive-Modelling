from src.common.spark_session import get_spark_session

DATASETS = {
    "rail": "/transit/integrated/rail",
    "bus": "/transit/integrated/bus",
}


def main():
    spark = get_spark_session("IntegratedEDAInspection")

    try:
        fs = spark.sparkContext._jvm.org.apache.hadoop.fs.FileSystem.get(
            spark.sparkContext._jsc.hadoopConfiguration()
        )

        for name, path in DATASETS.items():

            print("\n" + "=" * 70)
            print(f"INTEGRATED DATASET: {name.upper()}")
            print("=" * 70)

            hdfs_path = spark.sparkContext._jvm.org.apache.hadoop.fs.Path(path)

            if not fs.exists(hdfs_path):
                print(f"Dataset not found: {path}")
                continue

            df = (
                spark.read
                .option("basePath", path)
                .parquet(path)
            )

            print("\nColumns:")
            print(df.columns)

            print("\nSchema:")
            df.printSchema()

            print("\nTotal records:")
            print(f"{df.count():,}")

            print("\nSample records:")
            df.show(5, truncate=False)

            print("\nMissing values:")
            from pyspark.sql import functions as F

            null_counts = df.select([
                F.count(
                    F.when(F.col(c).isNull(), c)
                ).alias(c)
                for c in df.columns
            ])

            null_counts.show(truncate=False)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()