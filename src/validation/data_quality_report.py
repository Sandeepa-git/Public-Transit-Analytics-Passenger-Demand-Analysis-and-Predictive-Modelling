import csv
from pathlib import Path
from datetime import datetime

from src.common.spark_session import get_spark_session

from src.validation.final_hdfs_validation import (
    discover_datasets,
    validate_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "data_quality"
)


def save_csv_report(results, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "category",
        "dataset",
        "format",
        "path",
        "records",
        "columns",
        "null_values",
        "duplicate_records",
        "date_column",
        "min_date",
        "max_date",
        "status",
        "errors",
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(results)


def save_text_report(results, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    passed = sum(
        r["status"] == "PASS" for r in results
    )

    warnings = sum(
        r["status"] == "WARNING" for r in results
    )

    failed = sum(
        r["status"] == "FAILED" for r in results
    )

    total_records = sum(r["records"] for r in results)
    total_nulls = sum(r["null_values"] for r in results)
    total_duplicates = sum(
        r["duplicate_records"] for r in results
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "PUBLIC TRANSIT ANALYTICS\n"
            "CONSOLIDATED DATA QUALITY REPORT\n"
        )

        file.write("=" * 75 + "\n")
        file.write(
            f"Generated: {datetime.now().isoformat()}\n\n"
        )

        file.write("OVERALL SUMMARY\n")
        file.write("-" * 75 + "\n")

        file.write(
            f"Datasets: {len(results)}\n"
        )
        file.write(f"Passed: {passed}\n")
        file.write(f"Warnings: {warnings}\n")
        file.write(f"Failed: {failed}\n")
        file.write(
            f"Total records: {total_records:,}\n"
        )
        file.write(
            f"Total null values: {total_nulls:,}\n"
        )
        file.write(
            f"Total duplicates: {total_duplicates:,}\n\n"
        )

        file.write("DATASET DETAILS\n")
        file.write("=" * 75 + "\n")

        for r in results:
            file.write(
                f"\n{r['category']} / {r['dataset']}\n"
            )

            file.write("-" * 75 + "\n")
            file.write(f"Path: {r['path']}\n")
            file.write(f"Format: {r['format']}\n")
            file.write(f"Records: {r['records']:,}\n")
            file.write(f"Columns: {r['columns']}\n")
            file.write(
                f"Null values: {r['null_values']:,}\n"
            )
            file.write(
                f"Duplicates: {r['duplicate_records']:,}\n"
            )
            file.write(
                f"Date column: {r['date_column'] or 'Not detected'}\n"
            )
            file.write(
                f"Minimum date: {r['min_date'] or 'N/A'}\n"
            )
            file.write(
                f"Maximum date: {r['max_date'] or 'N/A'}\n"
            )
            file.write(f"Status: {r['status']}\n")

            if r["errors"]:
                file.write(f"Error: {r['errors']}\n")


def main():
    print("=" * 75)
    print("PUBLIC TRANSIT ANALYTICS")
    print("CONSOLIDATED DATA QUALITY REPORT")
    print("=" * 75)

    spark = get_spark_session("DataQualityReport")

    try:
        print("\nDiscovering HDFS datasets...")

        datasets = discover_datasets(spark)

        print(f"Configured datasets: {len(datasets)}")

        results = []

        for dataset in datasets:
            print(
                f"\nChecking {dataset['category']} / "
                f"{dataset['dataset']}..."
            )

            result = validate_dataset(
                spark,
                dataset
            )

            results.append(result)

            print(
                f"Records: {result['records']:,} | "
                f"Nulls: {result['null_values']:,} | "
                f"Duplicates: {result['duplicate_records']:,} | "
                f"Status: {result['status']}"
            )

            if result["errors"]:
                print(f"Error: {result['errors']}")

        csv_path = (
            REPORT_DIR / "data_quality_report.csv"
        )

        txt_path = (
            REPORT_DIR / "data_quality_report.txt"
        )

        save_csv_report(results, csv_path)
        save_text_report(results, txt_path)

        passed = sum(
            r["status"] == "PASS" for r in results
        )

        warnings = sum(
            r["status"] == "WARNING" for r in results
        )

        failed = sum(
            r["status"] == "FAILED" for r in results
        )

        print("\n" + "=" * 75)
        print("DATA QUALITY REPORT SUMMARY")
        print("=" * 75)

        print(f"Datasets: {len(results)}")
        print(f"Passed: {passed}")
        print(f"Warnings: {warnings}")
        print(f"Failed: {failed}")

        print(
            "Total records: "
            f"{sum(r['records'] for r in results):,}"
        )

        print(
            "Total null values: "
            f"{sum(r['null_values'] for r in results):,}"
        )

        print(
            "Total duplicates: "
            f"{sum(r['duplicate_records'] for r in results):,}"
        )

        print("\nGenerated reports:")
        print(f"CSV: {csv_path}")
        print(f"TXT: {txt_path}")

    finally:
        spark.stop()

    print("\nDATA QUALITY REPORT COMPLETED")


if __name__ == "__main__":
    main()