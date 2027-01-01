from src.common.spark_session import get_spark_session

def main():
    spark = get_spark_session("TransitEDAInspection")

    try:
        fs = spark.sparkContext._jvm.org.apache.hadoop.fs.FileSystem.get(
            spark.sparkContext._jsc.hadoopConfiguration()
        )

        root = spark.sparkContext._jvm.org.apache.hadoop.fs.Path("/transit")

        print("\n========== HDFS DATASETS ==========")

        for status in fs.listStatus(root):
            print(status.getPath())

        datasets = {
            "rail": "/transit/curated/rail",
            "bus": "/transit/curated/bus",
        }

        for name, path in datasets.items():
            print("\n" + "=" * 60)
            print(f"DATASET: {name.upper()}")
            print("=" * 60)

            df = spark.read.parquet(path)

            print("\nSchema:")
            df.printSchema()

            print("\nTotal records:", df.count())

            print("\nSample records:")
            df.show(5, truncate=False)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()