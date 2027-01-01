
import csv
from pathlib import Path

import holidays


# ============================================================
# 1. CONFIGURATION
# ============================================================

START_YEAR = 2000
END_YEAR = 2030

OUTPUT_PATH = Path(
    "dataset/raw/holidays/us_holidays.csv"
)


# ============================================================
# 2. GENERATE US FEDERAL HOLIDAYS
# ============================================================

years = range(START_YEAR, END_YEAR + 1)

federal_holidays = holidays.US(
    years=years,
    observed=True
)


# ============================================================
# 3. GENERATE ILLINOIS STATE HOLIDAYS
# ============================================================

illinois_holidays = holidays.US(
    subdiv="IL",
    years=years,
    observed=True
)


# ============================================================
# 4. COMBINE HOLIDAY RECORDS
# ============================================================

holiday_records = {}

# Add federal holidays
for holiday_date, holiday_name in federal_holidays.items():

    holiday_records[holiday_date] = {
        "holiday_date": holiday_date.isoformat(),
        "holiday_name": holiday_name,
        "holiday_type": "federal"
    }


# Add Illinois holidays
for holiday_date, holiday_name in illinois_holidays.items():

    if holiday_date not in holiday_records:

        holiday_records[holiday_date] = {
            "holiday_date": holiday_date.isoformat(),
            "holiday_name": holiday_name,
            "holiday_type": "state"
        }


# ============================================================
# 5. SORT HOLIDAY RECORDS
# ============================================================

sorted_records = sorted(
    holiday_records.values(),
    key=lambda record: record["holiday_date"]
)


# ============================================================
# 6. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 7. SAVE RAW HOLIDAY CSV
# ============================================================

with open(
    OUTPUT_PATH,
    mode="w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "holiday_date",
            "holiday_name",
            "holiday_type"
        ]
    )

    writer.writeheader()

    writer.writerows(sorted_records)


# ============================================================
# 8. DISPLAY GENERATION SUMMARY
# ============================================================

print("\n==========================================")
print("US HOLIDAY DATA GENERATION")
print("==========================================")

print("Country: United States")
print("State: Illinois")
print("Start year:", START_YEAR)
print("End year:", END_YEAR)

print("Total holiday records:", len(sorted_records))

print("Output file:", OUTPUT_PATH)

print("\nSample holiday records:")

for record in sorted_records[:15]:

    print(
        record["holiday_date"],
        "|",
        record["holiday_name"],
        "|",
        record["holiday_type"]
    )

print("\nHoliday CSV generated successfully!")

print("==========================================")
