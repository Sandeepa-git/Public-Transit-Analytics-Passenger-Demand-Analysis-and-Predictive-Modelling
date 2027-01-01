
"""
PUBLIC TRANSIT ANALYTICS
FINAL HDFS VALIDATION

Validates:
    1. RAW datasets
    2. CURATED datasets
    3. INTEGRATED datasets
    4. FEATURES datasets

Checks:
    - HDFS path availability
    - File format
    - Record counts
    - Schema availability
    - Null values
    - Expected holiday-related nulls
    - Business-key duplicates
    - Full-row duplicates
    - RAW RAIL quarantine verification
    - CURATED RAIL uniqueness
    - Holiday consistency
    - Validation status

Output:
    reports/validation/hdfs_validation_report.csv
"""

import os
import csv

from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from src.common.spark_session import get_spark_session


# ============================================================
# CONFIGURATION
# ============================================================

REPORT_DIR = "reports/validation"

REPORT_FILE = os.path.join(
    REPORT_DIR,
    "hdfs_validation_report.csv"
)

HDFS_PREFIX = "hdfs://localhost:8020"

RAIL_QUARANTINE_PATH = (
    HDFS_PREFIX + "/transit/quality/rail_duplicates"
)

RAIL_COLUMNS = [
    "station_id",
    "stationname",
    "service_date",
    "day_type",
    "rides",
]


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASETS = [

    # RAW
    {
        "category": "RAW",
        "dataset": "BUS",
        "path": "/transit/raw/bus",
        "format": "csv",
    },
    {
        "category": "RAW",
        "dataset": "RAIL",
        "path": "/transit/raw/rail",
        "format": "csv",
        "business_keys": ["station_id", "date"],
        "expected_duplicate_audit": "RAIL_QUARANTINE",
    },
    {
        "category": "RAW",
        "dataset": "WEATHER",
        "path": "/transit/raw/weather",
        "format": "csv",
    },
    {
        "category": "RAW",
        "dataset": "HOLIDAYS",
        "path": "/transit/raw/holidays",
        "format": "csv",
    },

    # CURATED
    {
        "category": "CURATED",
        "dataset": "BUS",
        "path": "/transit/curated/bus",
        "format": "parquet",
    },
    {
        "category": "CURATED",
        "dataset": "RAIL",
        "path": "/transit/curated/rail",
        "format": "parquet",
        "business_keys": ["station_id", "service_date"],
    },
    {
        "category": "CURATED",
        "dataset": "WEATHER",
        "path": "/transit/curated/weather",
        "format": "parquet",
    },
    {
        "category": "CURATED",
        "dataset": "HOLIDAYS",
        "path": "/transit/curated/holidays",
        "format": "parquet",
    },

    # INTEGRATED
    {
        "category": "INTEGRATED",
        "dataset": "BUS",
        "path": "/transit/integrated/bus",
        "format": "parquet",
    },
    {
        "category": "INTEGRATED",
        "dataset": "RAIL",
        "path": "/transit/integrated/rail",
        "format": "parquet",
    },

    # FEATURES
    {
        "category": "FEATURES",
        "dataset": "BUS",
        "path": "/transit/features/bus",
        "format": "parquet",
    },
    {
        "category": "FEATURES",
        "dataset": "RAIL",
        "path": "/transit/features/rail",
        "format": "parquet",
    },
]


# ============================================================
# RESULT STRUCTURE
# ============================================================

def create_result(dataset):

    return {
        "category": dataset["category"],
        "dataset": dataset["dataset"],
        "format": dataset["format"],
        "records": 0,
        "columns": 0,
        "null_values": 0,
        "expected_null_values": 0,
        "unexpected_null_values": 0,
        "duplicate_records": 0,
        "duplicate_check_type": "",
        "duplicate_key_columns": "",
        "duplicate_audit_status": "NOT_REQUIRED",
        "duplicate_audit_details": "",
        "holiday_consistency_issues": 0,
        "status": "FAIL",
        "error": "",
    }


# ============================================================
# RAW RAIL CSV READER
# ============================================================

def read_raw_rail(spark, path):

    """
    RAW RAIL CSV:

    station_id;stationname;date;daytype;rides

    Example:
    "40760";"Granville";"01/01/2001";"U";"1,059"
    """

    raw = (
        spark.read
        .option("header", "true")
        .option("sep", ";")
        .option("quote", '"')
        .option("escape", '"')
        .option("inferSchema", "false")
        .option("mode", "FAILFAST")
        .csv(path)
    )

    required_columns = {
        "station_id",
        "stationname",
        "date",
        "daytype",
        "rides",
    }

    missing = required_columns - set(raw.columns)

    if missing:
        raise ValueError(
            f"RAW RAIL missing columns: {sorted(missing)}"
        )

    return (
        raw
        .withColumn(
            "station_id",
            F.trim(F.col("station_id")).cast("integer")
        )
        .withColumn(
            "stationname",
            F.trim(F.col("stationname"))
        )
        .withColumn(
            "date",
            F.to_date(
                F.trim(F.col("date")),
                "MM/dd/yyyy"
            )
        )
        .withColumn(
            "daytype",
            F.trim(F.col("daytype"))
        )
        .withColumn(
            "rides",
            F.regexp_replace(
                F.trim(F.col("rides")),
                ",",
                ""
            ).cast("long")
        )
    )


# ============================================================
# GENERAL DATASET READING
# ============================================================

def read_dataset(spark, dataset):

    path = HDFS_PREFIX + dataset["path"]

    file_format = dataset["format"]

    if file_format == "csv":

        if (
            dataset["category"] == "RAW"
            and dataset["dataset"] == "RAIL"
        ):
            return read_raw_rail(spark, path)

        return (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .option("mode", "FAILFAST")
            .csv(path)
        )

    if file_format == "parquet":

        return spark.read.parquet(path)

    raise ValueError(
        f"Unsupported file format: {file_format}"
    )


# ============================================================
# GENERAL NULL VALIDATION
# ============================================================

def validate_nulls(df):

    columns = df.columns

    if not columns:
        return 0

    expressions = [
        F.sum(
            F.when(
                F.col(column).isNull(),
                1
            ).otherwise(0)
        ).alias(f"null_{index}")
        for index, column in enumerate(columns)
    ]

    audit = df.agg(*expressions).first()

    return sum(
        int(value or 0)
        for value in audit
    )


# ============================================================
# HOLIDAY NULL VALIDATION
# ============================================================

def validate_holiday_nulls(df, dataset):

    result = {
        "expected_null_values": 0,
        "holiday_consistency_issues": 0,
    }

    if dataset["category"] not in [
        "INTEGRATED",
        "FEATURES",
    ]:
        return result

    required_columns = {
        "is_holiday",
        "holiday_name",
        "holiday_type",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            "Missing required holiday columns: "
            + ", ".join(sorted(missing))
        )

    flag = F.col("is_holiday").cast("int")

    holiday_name = F.col("holiday_name")
    holiday_type = F.col("holiday_type")

    expected_expression = (
        F.sum(
            F.when(
                (flag == 0) & holiday_name.isNull(),
                1
            ).otherwise(0)
        )
        +
        F.sum(
            F.when(
                (flag == 0) & holiday_type.isNull(),
                1
            ).otherwise(0)
        )
    )

    inconsistent_condition = (
        flag.isNull()
        | (~flag.isin(0, 1))
        | (
            (flag == 1)
            & (
                holiday_name.isNull()
                | holiday_type.isNull()
            )
        )
        | (
            (flag == 0)
            & (
                holiday_name.isNotNull()
                | holiday_type.isNotNull()
            )
        )
    )

    audit = df.agg(
        expected_expression.alias("expected_nulls"),

        F.count(
            F.when(inconsistent_condition, 1)
        ).alias("consistency_issues"),
    ).first()

    result["expected_null_values"] = int(
        audit["expected_nulls"] or 0
    )

    result["holiday_consistency_issues"] = int(
        audit["consistency_issues"] or 0
    )

    return result


# ============================================================
# DUPLICATE VALIDATION
# ============================================================

def validate_duplicates(df, dataset):

    business_keys = dataset.get("business_keys", [])

    if business_keys:

        missing = set(business_keys) - set(df.columns)

        if missing:
            raise ValueError(
                "Missing business key columns: "
                + ", ".join(sorted(missing))
            )

        duplicate_count = (
            df.groupBy(*business_keys)
            .count()
            .filter(F.col("count") > 1)
            .agg(
                F.sum(
                    F.col("count") - 1
                ).alias("duplicates")
            )
            .first()["duplicates"]
        )

        return (
            int(duplicate_count or 0),
            "BUSINESS_KEY",
            ",".join(business_keys),
        )

    total_records = df.count()

    distinct_records = df.dropDuplicates().count()

    return (
        total_records - distinct_records,
        "FULL_ROW",
        "",
    )


# ============================================================
# NORMALIZE RAIL RECORDS
# ============================================================

def normalize_rail_records(df, source):

    """
    Normalize RAW RAIL and quarantine columns
    into a common structure.
    """

    columns = set(df.columns)

    date_column = (
        "service_date"
        if "service_date" in columns
        else "date"
    )

    day_type_column = (
        "day_type"
        if "day_type" in columns
        else "daytype"
    )

    required = {
        "station_id",
        "stationname",
        date_column,
        day_type_column,
        "rides",
    }

    missing = required - columns

    if missing:
        raise ValueError(
            f"{source} missing columns: {sorted(missing)}"
        )

    date_expression = F.col(date_column).cast("date")

    rides_expression = F.regexp_replace(
        F.trim(F.col("rides").cast("string")),
        ",",
        ""
    ).cast("long")

    return df.select(
        F.col("station_id").cast("integer").alias("station_id"),

        F.trim(
            F.col("stationname").cast("string")
        ).alias("stationname"),

        date_expression.alias("service_date"),

        F.trim(
            F.col(day_type_column).cast("string")
        ).alias("day_type"),

        rides_expression.alias("rides"),
    )


# ============================================================
# RAW RAIL QUARANTINE VALIDATION
# ============================================================

def validate_rail_quarantine(
    spark,
    raw_df,
    duplicate_records
):

    """
    Verify that all conflicting RAW RAIL records
    are correctly stored in the quarantine dataset.

    Conflict definition:
        Same station_id + date
        More than one row
        More than one distinct rides value

    Full row multiplicities are compared.
    """

    result = {
        "status": "FAIL",
        "details": "",
    }

    try:

        # Find conflicting business keys.
        conflicting_keys = (
            raw_df
            .groupBy("station_id", "date")
            .agg(
                F.count("*").alias("row_count"),

                F.countDistinct("rides").alias(
                    "distinct_rides"
                ),
            )
            .filter(
                (F.col("row_count") > 1)
                & (F.col("distinct_rides") > 1)
            )
            .select(
                "station_id",
                "date"
            )
        )

        conflict_group_count = conflicting_keys.count()

        # Retrieve every RAW record belonging to conflict keys.
        raw_conflict_rows = (
            raw_df
            .join(
                conflicting_keys,
                on=["station_id", "date"],
                how="inner"
            )
        )

        raw_conflict_count = raw_conflict_rows.count()

        # Load quarantine dataset.
        quarantine_raw = spark.read.parquet(
            RAIL_QUARANTINE_PATH
        )

        quarantine = normalize_rail_records(
            quarantine_raw,
            "RAIL QUARANTINE"
        )

        raw_normalized = normalize_rail_records(
            raw_conflict_rows,
            "RAW RAIL"
        )

        quarantine_count = quarantine.count()

        # Group identical records and preserve their multiplicity.
        raw_grouped = (
            raw_normalized
            .groupBy(*RAIL_COLUMNS)
            .count()
        )

        quarantine_grouped = (
            quarantine
            .groupBy(*RAIL_COLUMNS)
            .count()
        )

        # Compare missing and unexpected records.
        missing_from_quarantine = (
            raw_grouped
            .exceptAll(quarantine_grouped)
            .count()
        )

        unexpected_in_quarantine = (
            quarantine_grouped
            .exceptAll(raw_grouped)
            .count()
        )

        # Verify the duplicate count calculation.
        expected_duplicate_count = (
            raw_df
            .groupBy("station_id", "date")
            .count()
            .filter(F.col("count") > 1)
            .agg(
                F.sum(
                    F.col("count") - 1
                ).alias("duplicates")
            )
            .first()["duplicates"]
        )

        expected_duplicate_count = int(
            expected_duplicate_count or 0
        )

        checks_pass = (
            conflict_group_count > 0
            and raw_conflict_count == quarantine_count
            and missing_from_quarantine == 0
            and unexpected_in_quarantine == 0
            and duplicate_records == expected_duplicate_count
        )

        result["status"] = (
            "PASS" if checks_pass else "FAIL"
        )

        result["details"] = (
            f"conflict_groups={conflict_group_count}; "
            f"raw_conflict_rows={raw_conflict_count}; "
            f"quarantine_rows={quarantine_count}; "
            f"missing_quarantine_rows={missing_from_quarantine}; "
            f"unexpected_quarantine_rows={unexpected_in_quarantine}; "
            f"raw_duplicate_excess={duplicate_records}; "
            f"expected_duplicate_excess={expected_duplicate_count}"
        )

    except Exception as error:

        result["status"] = "FAIL"

        result["details"] = (
            "Quarantine audit error: "
            + str(error).replace("\n", " ")
        )

    return result


# ============================================================
# SINGLE DATASET VALIDATION
# ============================================================

def validate_dataset(spark, dataset):

    result = create_result(dataset)

    print("\n" + "=" * 70)

    print(
        f"Validating {dataset['category']} "
        f"{dataset['dataset']}..."
    )

    df = None

    try:

        # Read dataset.
        df = read_dataset(spark, dataset)

        # Persist dataset.
        df = df.persist(
            StorageLevel.MEMORY_AND_DISK
        )

        # Schema validation.
        if not df.columns:
            raise ValueError(
                "Dataset contains no columns."
            )

        records = df.count()

        column_count = len(df.columns)

        # Null validation.
        null_values = validate_nulls(df)

        # Duplicate validation.
        (
            duplicate_records,
            duplicate_check_type,
            duplicate_key_columns,
        ) = validate_duplicates(df, dataset)

        # Holiday validation.
        holiday_result = validate_holiday_nulls(
            df,
            dataset
        )

        expected_null_values = (
            holiday_result["expected_null_values"]
        )

        holiday_issues = (
            holiday_result["holiday_consistency_issues"]
        )

        unexpected_null_values = max(
            0,
            null_values - expected_null_values
        )

        # RAW RAIL quarantine audit.
        duplicate_audit_pass = True

        if (
            dataset.get("expected_duplicate_audit")
            == "RAIL_QUARANTINE"
        ):

            audit = validate_rail_quarantine(
                spark,
                df,
                duplicate_records
            )

            result["duplicate_audit_status"] = (
                audit["status"]
            )

            result["duplicate_audit_details"] = (
                audit["details"]
            )

            duplicate_audit_pass = (
                audit["status"] == "PASS"
            )

        # Populate results.
        result.update({

            "records": records,

            "columns": column_count,

            "null_values": null_values,

            "expected_null_values": expected_null_values,

            "unexpected_null_values": unexpected_null_values,

            "duplicate_records": duplicate_records,

            "duplicate_check_type": duplicate_check_type,

            "duplicate_key_columns": duplicate_key_columns,

            "holiday_consistency_issues": holiday_issues,

        })

        # Determine whether duplicates are acceptable.
        duplicates_acceptable = (
            duplicate_records == 0
            or (
                dataset.get("expected_duplicate_audit")
                == "RAIL_QUARANTINE"
                and duplicate_audit_pass
            )
        )

        # Final status.
        if (
            records > 0
            and column_count > 0
            and duplicates_acceptable
            and unexpected_null_values == 0
            and holiday_issues == 0
            and duplicate_audit_pass
        ):

            result["status"] = "PASS"

        else:

            result["status"] = "FAIL"

        # Display results.
        print(f"Records                 : {records:,}")

        print(f"Columns                 : {column_count:,}")

        print(f"Null values             : {null_values:,}")

        print(
            f"Expected null values    : "
            f"{expected_null_values:,}"
        )

        print(
            f"Unexpected null values  : "
            f"{unexpected_null_values:,}"
        )

        print(
            f"Duplicate records       : "
            f"{duplicate_records:,}"
        )

        print(
            f"Duplicate check type    : "
            f"{duplicate_check_type}"
        )

        print(
            f"Duplicate audit status  : "
            f"{result['duplicate_audit_status']}"
        )

        if result["duplicate_audit_details"]:

            print(
                f"Duplicate audit details : "
                f"{result['duplicate_audit_details']}"
            )

        print(
            f"Holiday consistency     : "
            f"{holiday_issues:,}"
        )

        print(f"Status                  : {result['status']}")

    except Exception as error:

        result["status"] = "FAIL"

        result["error"] = str(error).replace(
            "\n",
            " "
        )

        print(f"VALIDATION ERROR: {error}")

    finally:

        if df is not None:
            df.unpersist()

    return result


# ============================================================
# SAVE VALIDATION REPORT
# ============================================================

def save_report(results):

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    fieldnames = [
        "category",
        "dataset",
        "format",
        "records",
        "columns",
        "null_values",
        "expected_null_values",
        "unexpected_null_values",
        "duplicate_records",
        "duplicate_check_type",
        "duplicate_key_columns",
        "duplicate_audit_status",
        "duplicate_audit_details",
        "holiday_consistency_issues",
        "status",
        "error",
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

    print(
        f"\nValidation report saved: {REPORT_FILE}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_summary(results):

    total = len(results)

    passed = sum(
        1
        for result in results
        if result["status"] == "PASS"
    )

    failed = total - passed

    print("\n")

    print("=" * 75)

    print("PUBLIC TRANSIT ANALYTICS")

    print("FINAL HDFS VALIDATION SUMMARY")

    print("=" * 75)

    print(f"Total datasets : {total}")

    print(f"Passed         : {passed}")

    print(f"Failed         : {failed}")

    print("-" * 75)

    for category in [
        "RAW",
        "CURATED",
        "INTEGRATED",
        "FEATURES",
    ]:

        category_results = [
            result
            for result in results
            if result["category"] == category
        ]

        category_passed = sum(
            1
            for result in category_results
            if result["status"] == "PASS"
        )

        print(
            f"{category:<15}: "
            f"{category_passed}/"
            f"{len(category_results)} PASS"
        )

    print("-" * 75)

    print(
        "OVERALL STATUS:",
        "PASS" if failed == 0 else "FAIL"
    )

    print("=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("PUBLIC TRANSIT ANALYTICS")

    print("FINAL HDFS VALIDATION")

    print("=" * 75)

    spark = get_spark_session(
        "PublicTransitFinalHDFSValidation"
    )

    results = []

    try:

        for dataset in DATASETS:

            result = validate_dataset(
                spark,
                dataset
            )

            results.append(result)

        save_report(results)

        print_summary(results)

    finally:

        spark.stop()


if __name__ == "__main__":

    main()
