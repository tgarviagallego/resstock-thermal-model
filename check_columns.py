from pathlib import Path
import pandas as pd

# Directorio con los archivos
DATA_DIR = Path("out/consumption_files")

# Columnas a comprobar
COLUMNS = {
    "SOLAR": "out.weather.direct_normal_solar_radiation..watt_per_m2",
    "WIND": "out.weather.wind_speed..meter_per_second",
    "HUMIDITY": "out.outdoor_air_relative_humidity..percentage",
    "OUTDOOR_TEMP": "out.outdoor_air_drybulb_temp..c",
    "LIGHTING": "out.electricity.lighting_interior.energy_consumption..kwh",
    "EQUIPMENT": "out.electricity.plug_loads.energy_consumption..kwh",
    "DHW": "out.load.hot_water.energy_delivered..kbtu",
    "PEOPLE": "out.people.total_heating_rate..watt",
}

for file in sorted(DATA_DIR.glob("*.parquet")):
    building_id = file.stem.split("-")[0]
    df = pd.read_parquet(file)

    print(f"\n===== Building {building_id} =====")

    for name, col in COLUMNS.items():
        if col not in df.columns:
            print(f"{name:15} -> COLUMNA NO EXISTE")
            continue

        if (df[col] != 0).any():
            pass
            # print(f"{name:15} -> TIENE VALORES DISTINTOS DE 0")
        else:
            print(f"{name:15} -> TODOS LOS VALORES SON 0")

        # non_zero = (df[col] != 0).sum()
        # if non_zero != len(df):
        #     print(f"{name:15} -> {non_zero}/{len(df)} valores != 0")

        # print(
        #     f"{name:15} -> min={df[col].min():.4f}, "
        #     f"max={df[col].max():.4f}, "
        #     f"no_ceros={(df[col] != 0).sum()}"
        # )