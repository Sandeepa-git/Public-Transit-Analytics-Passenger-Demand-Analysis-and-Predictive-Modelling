from pyspark.sql import SparkSession


def get_spark_session(app_name="ChicagoTransitAnalytics"):

    spark = (
        SparkSession.builder
        .appName(app_name)

        # Spark SQL configuration
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config(
            "spark.sql.sources.partitionOverwriteMode",
            "dynamic"
        )

        # HDFS configuration
        .config(
            "spark.hadoop.fs.defaultFS",
            "hdfs://localhost:8020"
        )
        .config(
            "spark.hadoop.dfs.client.use.datanode.hostname",
            "true"
        )

        # Java / Spark compatibility
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")

        .getOrCreate()
    )

    # Reduce Spark console logging
    spark.sparkContext.setLogLevel("WARN")

    print("=" * 55)
    print("SPARK SESSION CREATED SUCCESSFULLY")
    print("=" * 55)
    print(f"Application Name: {app_name}")
    print("HDFS NameNode: hdfs://localhost:8020")
    print("DataNode Hostname Resolution: Enabled")
    print("Shuffle Partitions: 8")
    print("Session Timezone: UTC")
    print("=" * 55)

    return spark