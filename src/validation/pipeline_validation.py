
"""
PUBLIC TRANSIT ANALYTICS
END-TO-END HDFS PIPELINE VALIDATION

Validates:
    1. Raw data availability
    2. Curated data availability
    3. Integrated data availability
    4. Feature data availability
    5. Record counts
    6. Schema availability
    7. Empty dataset detection
    8. Rail and Bus feature date consistency

Read-only validation. Does not modify HDFS datasets.
"""

import os
import csv

from pyspark.sql import functions as F
from src.common.spark_session import get_spark_session


# ============================================================
# CONFIGURATION
# ============================================================

HDFS_BASE = "/transit"

HDFS_URI = "hdfs://localhost:8020"

STAGES = {
    "RAW": f"{HDFS_BASE}/raw",
    "CURATED": f"{HDFS_BASE}/curated",
    "INTEGRATED": f"{HDFS_BASE}/integrated",
    "FEATURES": f"{HDFS_BASE}/features",
}

FEATURE_DATASETS = {
    "RAIL": f"{HDFS_BASE}/features/rail",
    "BUS": f"{HDFS_BASE}/features/bus",
}

REPORT_DIR = "reports/validation"

REPORT_FILE = os.path.join(
    REPORT_DIR,
    "pipeline_validation_report.csv"
)


# ============================================================
# GLOBAL RESULTS
# ============================================================

results = []


def record_result(stage, dataset, check, status, details):

    results.append({
        "stage": stage,
        "dataset": dataset,
        "check": check,
        "status": status,
        "details": str(details)
    })

    symbol = "[PASS]" if status == "PASS" else "[FAIL]"

    print(f"{symbol} {stage} | {dataset} | {check}")
    print(f"       {details}")


# ============================================================
# HDFS UTILITIES
# ============================================================

def get_hadoop_path(spark, path):

    return spark._jvm.org.apache.hadoop.fs.Path(path)


def get_hdfs_filesystem(spark):

    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()

    uri = jvm.java.net.URI(HDFS_URI)

    return jvm.org.apache.hadoop.fs.FileSystem.get(
        uri,
        conf
    )


def path_exists(spark, fs, path):

    return fs.exists(
        get_hadoop_path(spark, path)
    )


def discover_data_directories(spark, fs, root):

    """
    Recursively discover directories containing data files.

    RAW:
        CSV / JSON

    CURATED / INTEGRATED / FEATURES:
        Parquet
    """

    discovered = []

    def walk(path):

        try:

            statuses = fs.listStatus(path)

            has_data = False
            children = []

            for status in statuses:

                name = status.getPath().getName()

                if name.startswith("_") or name.startswith("."):
                    continue

                if status.isDirectory():

                    children.append(status.getPath())

                else:

                    if (
                        name.lower().endswith(
                            (".csv", ".parquet", ".json")
                        )
                        or name.startswith("part-")
                    ):

                        has_data = True

            if has_data:

                discovered.append(path.toString())

            for child in children:

                walk(child)

        except Exception as exc:

            print(
                f"[WARNING] Cannot inspect {path}: {exc}"
            )

    root_path = get_hadoop_path(spark, root)

    walk(root_path)

    return discovered


# ============================================================
# DATASET READING
# ============================================================

def read_dataset(spark, path, stage):

    if stage == "RAW":

        return (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(path)
        )

    return spark.read.parquet(path)


# ============================================================
# STAGE VALIDATION
# ============================================================

def validate_stage(spark, fs, stage, root):

    print("\n" + "=" * 75)
    print(f"{stage} STAGE VALIDATION")
    print("=" * 75)

    # --------------------------------------------------------
    # CHECK HDFS DIRECTORY
    # --------------------------------------------------------

    if not path_exists(spark, fs, root):

        record_result(
            stage,
            "ALL",
            "HDFS directory availability",
            "FAIL",
            f"Missing HDFS path: {root}"
        )

        return

    record_result(
        stage,
        "ALL",
        "HDFS directory availability",
        "PASS",
        root
    )

    # --------------------------------------------------------
    # DISCOVER DATA DIRECTORIES
    # --------------------------------------------------------

    directories = discover_data_directories(
        spark,
        fs,
        root
    )

    if not directories:

        record_result(
            stage,
            "ALL",
            "Dataset discovery",
            "FAIL",
            "No supported data files found"
        )

        return

    record_result(
        stage,
        "ALL",
        "Dataset discovery",
        "PASS",
        f"{len(directories)} data directories discovered"
    )

    # --------------------------------------------------------
    # VALIDATE EACH DATASET
    # --------------------------------------------------------

    for path in directories:

        dataset_name = path.replace(
            root,
            "",
            1
        ).strip("/")

        if not dataset_name:
            dataset_name = "ROOT"

        try:

            df = read_dataset(
                spark,
                path,
                stage
            )

            # Record count
            record_count = df.count()

            if record_count > 0:

                record_result(
                    stage,
                    dataset_name,
                    "Record count",
                    "PASS",
                    f"{record_count:,} records"
                )

            else:

                record_result(
                    stage,
                    dataset_name,
                    "Record count",
                    "FAIL",
                    "Dataset contains zero records"
                )

            # Schema validation
            column_count = len(df.columns)

            if column_count > 0:

                record_result(
                    stage,
                    dataset_name,
                    "Schema validation",
                    "PASS",
                    f"{column_count} columns"
                )

            else:

                record_result(
                    stage,
                    dataset_name,
                    "Schema validation",
                    "FAIL",
                    "No columns detected"
                )

        except Exception as exc:

            record_result(
                stage,
                dataset_name,
                "Dataset reading",
                "FAIL",
                str(exc)[:500]
            )


# ============================================================
# FEATURE DATE CONSISTENCY
# ============================================================

def validate_feature_consistency(spark):

    print("\n" + "=" * 75)
    print("RAIL / BUS FEATURE CONSISTENCY")
    print("=" * 75)

    try:

        rail = spark.read.parquet(
            FEATURE_DATASETS["RAIL"]
        )

        bus = spark.read.parquet(
            FEATURE_DATASETS["BUS"]
        )

        # Check required column
        if (
            "service_date" not in rail.columns
            or "service_date" not in bus.columns
        ):

            raise ValueError(
                "service_date column missing from Rail or Bus features"
            )

        # Extract distinct dates
        rail_dates = (
            rail
            .select("service_date")
            .where(F.col("service_date").isNotNull())
            .distinct()
        )

        bus_dates = (
            bus
            .select("service_date")
            .where(F.col("service_date").isNotNull())
            .distinct()
        )

        # Rail dates missing from Bus
        rail_only = rail_dates.join(
            bus_dates,
            "service_date",
            "left_anti"
        ).count()

        # Bus dates missing from Rail
        bus_only = bus_dates.join(
            rail_dates,
            "service_date",
            "left_anti"
        ).count()

        if rail_only == 0 and bus_only == 0:

            record_result(
                "FEATURES",
                "RAIL/BUS",
                "Date consistency",
                "PASS",
                "Both datasets have identical service dates"
            )

        else:

            record_result(
                "FEATURES",
                "RAIL/BUS",
                "Date consistency",
                "FAIL",
                (
                    f"Rail-only dates: {rail_only}; "
                    f"Bus-only dates: {bus_only}"
                )
            )

    except Exception as exc:

        record_result(
            "FEATURES",
            "RAIL/BUS",
            "Date consistency",
            "FAIL",
            str(exc)[:500]
        )


# ============================================================
# CSV REPORT
# ============================================================

def generate_report():

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    fieldnames = [
        "stage",
        "dataset",
        "check",
        "status",
        "details"
    ]

    with open(
        REPORT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nReport saved:")
    print(REPORT_FILE)


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_summary():

    passed = sum(
        1 for item in results
        if item["status"] == "PASS"
    )

    failed = sum(
        1 for item in results
        if item["status"] == "FAIL"
    )

    print("\n" + "=" * 75)
    print("FINAL PIPELINE VALIDATION REPORT")
    print("=" * 75)

    print(f"Total checks : {len(results)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")

    print("=" * 75)

    if failed == 0:

        print("\nALL PIPELINE VALIDATION CHECKS PASSED")

    else:

        print("\nPIPELINE VALIDATION COMPLETED WITH FAILURES")


# ============================================================
# MAIN
# ============================================================

def main():

    global results

    results = []

    print("=" * 75)
    print("PUBLIC TRANSIT ANALYTICS")
    print("END-TO-END PIPELINE VALIDATION")
    print("=" * 75)

    spark = None

    try:

        spark = get_spark_session()

        fs = get_hdfs_filesystem(spark)

        # Validate all pipeline stages
        for stage, root in STAGES.items():

            validate_stage(
                spark,
                fs,
                stage,
                root
            )

        # Validate Rail / Bus feature dates
        validate_feature_consistency(spark)

        # Generate final report
        print_summary()

        generate_report()

    except Exception as exc:

        print("\nFATAL PIPELINE VALIDATION ERROR")
        print(str(exc))

        raise

    finally:

        if spark is not None:

            spark.stop()

            print("\nSpark session stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
