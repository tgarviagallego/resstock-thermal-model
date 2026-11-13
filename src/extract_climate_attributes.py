"""Climate descriptors of the weather file of every building.

The weather file (a station of the Texas weather data) is an input of EnergyPlus, so
its summary statistics can be used as model inputs. They replace the city and the
coordinates of the weather file: they have the same meaning anywhere, so they do not
tie the model to the Texas places it was trained on.

For every building, the weather station is read from its HPXML file
(in/hpxml/bldg<id:07d>-up00/home.xml, element WeatherStation/Name). Buildings of the
same station share the weather, so the statistics are computed once per station from
the weather columns of the consumption file of one of its buildings
(out/consumption_files/<id>-0.parquet, calendar year 2018, 15-minute data): dry-bulb
temperature, relative humidity, wind speed, direct normal and diffuse horizontal
radiation. No simulated load or indoor temperature is used.

Columns (prefix "climate."):
    hdd_c, cdd_c              heating / cooling degree-days, base 18.33 C (65 F), daily mean
    t_mean_c                  annual mean temperature
    t_winter_c, t_summer_c    mean temperature in Dec-Feb / Jun-Aug
    t_p1_c, t_p99_c           1st and 99th percentile of the temperature
    diurnal_range_c           mean daily temperature range
    rh_mean                   mean relative humidity [%]
    wind_mean                 mean wind speed [m/s]
    dni_mean, dhi_mean        mean direct normal / diffuse horizontal irradiance [W/m2]
    dni_summer                mean direct normal irradiance in Jun-Aug [W/m2]

compute_descriptors can be used with any weather time series (for example the data of
an EPW file) to describe a new location.

Output: out/features/climate_attributes.csv (index bldg_id).

Usage (from src/):
    python extract_climate_attributes.py
"""
import re
from pathlib import Path

import pandas as pd

root_dir = Path(__file__).resolve().parents[1]
hpxml_dir = root_dir / "in" / "hpxml"
consumption_dir = root_dir / "out" / "consumption_files"
output_file = root_dir / "out" / "features" / "climate_attributes.csv"

DEGREE_DAY_BASE_C = 18.33  # 65 F

# Weather columns of the consumption files
TEMP_COL = "out.outdoor_air_drybulb_temp..c"
HUMIDITY_COL = "out.outdoor_air_relative_humidity..percentage"
WIND_COL = "out.weather.wind_speed..meter_per_second"
DNI_COL = "out.weather.direct_normal_solar_radiation..watt_per_m2"
DHI_COL = "out.weather.diffuse_solar_radiation..watt_per_m2"


def compute_descriptors(timestamp, temp_c, humidity, wind, dni, dhi):
    """Climate descriptors of one year of weather data.

    Args:
        timestamp: Series of datetimes of the samples (one calendar year).
        temp_c: Dry-bulb temperature [C].
        humidity: Relative humidity [%].
        wind: Wind speed [m/s].
        dni: Direct normal irradiance [W/m2].
        dhi: Diffuse horizontal irradiance [W/m2].

    Returns:
        Dict descriptor name (without prefix) -> value. All the inputs are Series with
        the same index.
    """
    day = timestamp.dt.floor("D")
    by_day = temp_c.groupby(day)
    daily_mean = by_day.mean()
    month = timestamp.dt.month
    winter, summer = month.isin([12, 1, 2]), month.isin([6, 7, 8])
    return {
        "hdd_c": float((DEGREE_DAY_BASE_C - daily_mean).clip(lower=0).sum()),
        "cdd_c": float((daily_mean - DEGREE_DAY_BASE_C).clip(lower=0).sum()),
        "t_mean_c": float(temp_c.mean()),
        "t_winter_c": float(temp_c[winter].mean()),
        "t_summer_c": float(temp_c[summer].mean()),
        "t_p1_c": float(temp_c.quantile(0.01)),
        "t_p99_c": float(temp_c.quantile(0.99)),
        "diurnal_range_c": float((by_day.max() - by_day.min()).mean()),
        "rh_mean": float(humidity.mean()),
        "wind_mean": float(wind.mean()),
        "dni_mean": float(dni.mean()),
        "dhi_mean": float(dhi.mean()),
        "dni_summer": float(dni[summer].mean()),
    }


def weather_station(bldg_id):
    """Name of the weather station of a building, read from its HPXML file."""
    text = (hpxml_dir / f"bldg{bldg_id:07d}-up00" / "home.xml").read_text(encoding="utf-8")
    match = re.search(r"<WeatherStation>.*?<Name>(.*?)</Name>", text, re.S)
    if match is None:
        raise ValueError(f"No WeatherStation name in the HPXML of building {bldg_id}")
    return match.group(1)


def station_descriptors(bldg_id):
    """Descriptors of the weather of a building, from its consumption file."""
    columns = ["timestamp", TEMP_COL, HUMIDITY_COL, WIND_COL, DNI_COL, DHI_COL]
    data = pd.read_parquet(consumption_dir / f"{bldg_id}-0.parquet", engine="fastparquet", columns=columns)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    # The last sample is 2019-01-01 00:00 (end of 2018): keep the calendar year only
    data = data[data["timestamp"].dt.year == 2018]
    return compute_descriptors(data["timestamp"], data[TEMP_COL], data[HUMIDITY_COL],
                               data[WIND_COL], data[DNI_COL], data[DHI_COL])


def main():
    """Computes the descriptors of every building and saves them in climate_attributes.csv."""
    bldg_ids = sorted(int(p.name[len("bldg"):len("bldg") + 7]) for p in hpxml_dir.glob("bldg*-up00"))
    stations = pd.Series({b: weather_station(b) for b in bldg_ids})
    representative = stations.groupby(stations).apply(lambda s: s.index[0])
    print(f"{len(bldg_ids)} buildings, {len(representative)} weather stations")

    per_station = pd.DataFrame({s: station_descriptors(b) for s, b in representative.items()}).T
    table = per_station.loc[stations.values].add_prefix("climate.")
    table.index = stations.index
    table.index.name = "bldg_id"

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file)
    print(f"Saved {table.shape[0]} buildings x {table.shape[1]} columns to {output_file}")


if __name__ == "__main__":
    main()
