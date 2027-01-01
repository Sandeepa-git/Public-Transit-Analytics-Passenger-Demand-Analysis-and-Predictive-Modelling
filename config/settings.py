
# ============================================================
# PROJECT CONFIGURATION
# ============================================================

HDFS_RAW = "/transit/raw"

HDFS_CURATED = "/transit/curated"

HDFS_QUALITY = "/transit/quality"


# ============================================================
# RAIL DATASET
# ============================================================

RAIL_COLUMNS = {
    "station_id": "station_id",
    "station_name": "stationname",
    "date": "date",
    "day_type": "daytype",
    "rides": "rides"
}


# ============================================================
# BUS DATASET
# ============================================================

BUS_COLUMNS = {
    "route": "route",
    "date": "date",
    "day_type": "daytype",
    "rides": "rides"
}


# ============================================================
# WEATHER DATASET
# ============================================================

WEATHER_COLUMNS = {
    "date": "date",
    "temperature_mean": "temperature_2m_mean",
    "temperature_max": "temperature_2m_max",
    "temperature_min": "temperature_2m_min",
    "precipitation": "precipitation_sum",
    "snowfall": "snowfall_sum"
}


# ============================================================
# HOLIDAY DATASET
# ============================================================

HOLIDAY_COLUMNS = {
    "date": "date",
    "holiday_name": "holiday_name"
}


# ============================================================
# STATION DATASET
# ============================================================

STATION_COLUMNS = {
    "station_id": "MAP_ID",
    "station_name": "STATION_NAME",
    "location": "LOCATION",
    "latitude": "LATITUDE",
    "longitude": "LONGITUDE"
}
