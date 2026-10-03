import time
import os
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import json
from scipy.optimize import lsq_linear
from scipy import stats as scipy_stats
import pvlib
import xml.etree.ElementTree as ET
import math

# ============================================================
# Helper: Newey-West HAC standard errors
# ============================================================
def newey_west_cov(X, residuals, n_lags=None):
    """Computes the Newey-West HAC covariance matrix for OLS coefficients.

    Returns the full heteroskedasticity- and autocorrelation-consistent
    (HAC) covariance matrix, not just the diagonal standard errors, so
    callers can build joint/group Wald tests from off-diagonal terms as
    well as per-coefficient standard errors.

    Args:
        X: Design matrix of shape (T, k), where T is the number of
            observations and k is the number of regressors.
        residuals: 1-D array of length T with the model residuals
            (y - y_pred) used to weight the outer-product terms.
        n_lags: Number of lags to include in the HAC correction. If None,
            it is set automatically via the Newey & West (1994) rule:
            int(4 * (T / 100) ** (2 / 9)).

    Returns:
        A (k, k) numpy array: the estimated asymptotic covariance matrix
        of the OLS coefficient vector, HAC-corrected for heteroskedasticity
        and autocorrelation up to n_lags.
    """
    T, k = X.shape
    if n_lags is None:
        n_lags = int(4 * (T / 100) ** (2 / 9))

    Xe = X * residuals[:, np.newaxis]
    S  = Xe.T @ Xe / T
    for lag in range(1, n_lags + 1):
        w     = 1 - lag / (n_lags + 1)
        gamma = (Xe[lag:].T @ Xe[:-lag]) / T
        S    += w * (gamma + gamma.T)

    XtX = X.T @ X / T
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)

    V = XtX_inv @ S @ XtX_inv / T
    return V

# ============================================================
# Helper: Compute sun position
# ============================================================
def calculate_sun_position(df, lat, lon):
    t = (
        pd.DatetimeIndex(df["datetime"]).tz_localize("Etc/GMT+5")
        - pd.Timedelta(minutes=7.5)
    )
    solar_pos = pvlib.solarposition.get_solarposition(
        time=t,
        latitude=lat,
        longitude=lon
    )

    elevation = np.radians(
        solar_pos["apparent_elevation"].clip(lower=0)
    )

    azimuth = np.radians(
        solar_pos["azimuth"]
    )
    azimuth[elevation == 0] = 0

    return elevation.values, azimuth.values

def load_hpxml_geometry(input_dir, bldg_id):
    hpxml_path = input_dir / "hpxml" / f"bldg{bldg_id:07d}-up00"
    hpxml_file = hpxml_path / "home.xml"
    ns = {"h": "http://hpxmlonline.com/2023/09"}
    tree = ET.parse(hpxml_file)
    root = tree.getroot()

    bdg = {"roofs": [], "walls": [], "windows": []}

    # -------------------------
    # Roof (0 orientation = flat; 2 = gable; 4 = hip)
    # -------------------------
    for roof in root.findall(".//h:Roof", ns):
        orient_el  = roof.find("h:Orientation", ns)
        azimuth_el = roof.find("h:Azimuth", ns)
        pitch_el   = roof.find("h:Pitch", ns)   # may be absent on flat roofs

        orientation = orient_el.text.lower() if orient_el is not None else None
        azimuth     = int(azimuth_el.text) if azimuth_el is not None else None
        pitch       = float(pitch_el.text) if pitch_el is not None else 0.0  # "x/12" convention
        tilt        = math.atan(pitch / 12.0)  # 0 = flat/horizontal

        area = float(roof.find("h:Area", ns).text)
        solar_absorptance = float(roof.find("h:SolarAbsorptance", ns).text)
        r_value = float(roof.find("h:Insulation/h:AssemblyEffectiveRValue", ns).text)

        bdg["roofs"].append({
            "orientation": orientation,   # None for flat roof
            "azimuth": azimuth,           # None for flat roof
            "tilt": tilt,                 # 0 if no pitch info
            "area": area,
            "solar_absorptance": solar_absorptance,
            "u_value": 1 / r_value,
        })

    # -------------------------
    # Walls
    # -------------------------
    for wall in root.findall(".//h:Wall", ns):
        exterior = wall.find("h:ExteriorAdjacentTo", ns)
        interior = wall.find("h:InteriorAdjacentTo", ns)
        if exterior is None or exterior.text.lower() != "outside" or \
           interior is None or interior.text.lower() != "conditioned space":
            continue

        orientation = wall.find("h:Orientation", ns).text.lower()
        azimuth = int(wall.find("h:Azimuth", ns).text)
        area = float(wall.find("h:Area", ns).text)
        solar_absorptance = float(wall.find("h:SolarAbsorptance", ns).text)
        r_value = float(wall.find("h:Insulation/h:AssemblyEffectiveRValue", ns).text)

        bdg["walls"].append({
            "orientation": orientation,
            "azimuth": azimuth,
            "area": area,
            "solar_absorptance": solar_absorptance,
            "u_value": 1 / r_value,
        })

    # -------------------------
    # Windows
    # -------------------------
    for window in root.findall(".//h:Window", ns):
        orientation = window.find("h:Orientation", ns).text.lower()
        azimuth = int(window.find("h:Azimuth", ns).text)
        area = float(window.find("h:Area", ns).text)
        u_factor = float(window.find("h:UFactor", ns).text)
        shgc = float(window.find("h:SHGC", ns).text)

        bdg["windows"].append({
            "orientation": orientation,
            "azimuth": azimuth,
            "area": area,
            "u_factor": u_factor,
            "shgc": shgc,
        })

    return bdg

# ============================================================
# Helper: Compute solar radiation
# ============================================================

def _tilted_surface_irradiance(dni, dhi, elevation, azimuth, surface_azimuth_deg, tilt):
    """Generic tilted-surface irradiance (isotropic diffuse sky model)."""
    theta_rad = np.radians(surface_azimuth_deg)
    cos_incidence = (
        np.cos(elevation) * np.sin(tilt) * np.cos(azimuth - theta_rad)
        + np.sin(elevation) * np.cos(tilt)
    )
    # Direct beam only when the sun is above the horizon. Without this mask,
    # rows where elevation is clipped to 0 (azimuth forced to 0 = north) but the
    # weather file still has DNI > 0 (sunrise/sunset timing mismatch) would hand
    # the full DNI to north-facing surfaces.
    sun_up = np.asarray(elevation) > 0
    return dni * np.maximum(cos_incidence, 0) * sun_up + dhi * (1 + np.cos(tilt)) / 2

def wall_irradiance(dni, dhi, elevation, azimuth, wall_azimuth_deg):
    """Vertical surface (tilt = 90°) — used for walls and windows."""
    return _tilted_surface_irradiance(
        dni, dhi, elevation, azimuth, wall_azimuth_deg, tilt=math.pi / 2
    )

def roof_irradiance(dni, dhi, elevation, azimuth, roof_azimuth_deg, tilt):
    """Roof face at arbitrary tilt: 0 = flat, pitch angle = gable/hip face."""
    if tilt == 0:
        # azimuth is irrelevant for a flat roof (sin(tilt)=0 kills that term),
        # but pass 0 explicitly for clarity rather than relying on it.
        return _tilted_surface_irradiance(dni, dhi, elevation, azimuth, 0, tilt=0.0)
    return _tilted_surface_irradiance(dni, dhi, elevation, azimuth, roof_azimuth_deg, tilt)

ROOF_ORIENTATIONS = ["north", "northeast", "east", "southeast",
                     "south", "southwest", "west", "northwest"]

def calculate_solar_radiation(bdg, dni, dhi, elevation, azimuth):
    """

    """
    irradiances = {
        "I_east": 0,       # 90
        "I_west": 0,       # 270
        "I_northeast": 0,  # 45
        "I_southwest": 0,  # 225
        "I_north": 0,      # 0
        "I_south": 0,      # 180
        "I_northwest": 0,  # 315
        "I_southeast": 0,  # 135
        "I_roof": 0
    }
    irradiances.update({f"I_roof_{d}": 0 for d in ROOF_ORIENTATIONS})

    # Walls irradiance
    for wall in bdg["walls"]:
        irradiances[f"I_{wall['orientation'].lower()}"] += wall_irradiance(
            dni, dhi, elevation, azimuth, wall["azimuth"]
        )

    # Windows irradiance
    for window in bdg["windows"]:
        irradiances[f"I_{window['orientation'].lower()}"] += window["shgc"] * wall_irradiance(
            dni, dhi, elevation, azimuth, window["azimuth"]
        )

    # Roof irradiance — flat faces accumulate into I_roof; pitched faces
    # (gable/hip) accumulate into their own orientation-specific slot
    for roof in bdg["roofs"]:
        if roof["tilt"] == 0 or roof["orientation"] is None:
            irradiances["I_roof"] += roof_irradiance(dni, dhi, elevation, azimuth, 0, tilt=0.0)
        else:
            key = f"I_roof_{roof['orientation'].lower()}"
            irradiances[key] += roof_irradiance(dni, dhi, elevation, azimuth, roof["azimuth"], roof["tilt"])

    return irradiances

# ============================================================
# Function 1: Create building timeseries from a list of bldg_ids
# ============================================================
def create_building_timeseries(
    bldg_ids, input_dir, output_dir, ts_config,
    save_outputs=False,
    skip_missing_weather=False,
):
    bldg_consumption_dir = output_dir / "consumption_files"

    WIND_COL         = "out.weather.wind_speed..meter_per_second"
    HUMIDITY_COL     = "out.outdoor_air_relative_humidity..percentage"
    OUTDOOR_TEMP_COL = "out.outdoor_air_drybulb_temp..c"

    LIGHTING_COL  = "out.electricity.lighting_interior.energy_consumption..kwh"
    EQUIPMENT_COL = "out.electricity.plug_loads.energy_consumption..kwh"
    DHW_COL       = "out.load.hot_water.energy_delivered..kbtu"
    PEOPLE_COL    = "out.people.total_heating_rate..watt"

    # Diffuse Horizontal Solar Radiation and Direct Normal Radiation
    DHI_COL = "out.weather.diffuse_solar_radiation..watt_per_m2"
    DNI_COL = "out.weather.direct_normal_solar_radiation..watt_per_m2"

    LIGHTING_FRACTION  = 1.0
    EQUIPMENT_FRACTION = 0.9
    DHW_FRACTION       = 0

    ORIENTATION_TO_DEG = { # measured clockwise from north
        "East": 90,
        "West": 270,
        "Northeast": 45,
        "Southwest": 225,
        "North": 0,
        "South": 180,
        "Northwest": 315,
        "Southeast": 135
    }

    RECS_TO_GEOMETRY_UNIT_ASPECT_RATIO = { # Aspect ratio: The ratio of front/back wall length to left/right wall length for the unit, excluding any protruding garage wall area.
        "Mobile Home": 1.8,
        "Multifamily with 2–4 Units": 0.5556,
        "Multifamily with 5+ Units": 0.5556,
        "Single-Family Attached": 0.5556,
        "Single-Family Detached": 1.8
    }

    all_ts_dict = {}

    resstock_file = input_dir / "TX_upgrade0.parquet"
    if not resstock_file.exists():
        raise FileNotFoundError(f"Missing ResStock parquet file: {resstock_file}")

    resstock_df = pd.read_parquet(resstock_file, engine="fastparquet")
    if "in.sqft..ft2" not in resstock_df.columns:
        raise KeyError("Missing 'in.sqft..ft2' column in ResStock data")
    if "in.weather_file_latitude" not in resstock_df.columns:
        raise KeyError("Missing 'in.weather_file_latitude' column in ResStock data")
    if "in.weather_file_longitude" not in resstock_df.columns:
        raise KeyError("Missing 'in.weather_file_longitude' column in ResStock data")

    resstock_df = resstock_df[["bldg_id", "in.sqft..ft2", "in.county", "in.weather_file_latitude", "in.weather_file_longitude",
                               "in.orientation", "in.geometry_building_type_recs", "out.params.roof_area..ft2", 
                               "out.params.wall_area_above_grade_exterior..ft2",
                               "out.params.window_area..ft2"]].copy()
    resstock_df = resstock_df.rename(columns={"in.sqft..ft2": "sqft", "in.county": "county_code", "in.weather_file_latitude": "latitude",
                                              "in.weather_file_longitude": "longitude"})
    resstock_df["bldg_id"] = pd.to_numeric(resstock_df["bldg_id"], errors="coerce").astype("Int64")
    resstock_df["geometry_unit_orientation"] = resstock_df["in.orientation"].map(ORIENTATION_TO_DEG)
    resstock_df["geometry_unit_aspect_ratio"] = resstock_df["in.geometry_building_type_recs"].map(RECS_TO_GEOMETRY_UNIT_ASPECT_RATIO)
    resstock_df["sqm"] = resstock_df["sqft"] * 0.092903
    resstock_df["roof_area_sqm"] = resstock_df["out.params.roof_area..ft2"] * 0.092903
    resstock_df["wall_area_above_grade_exterior_sqm"] = resstock_df["out.params.wall_area_above_grade_exterior..ft2"] * 0.092903
    resstock_df["window_area_sqm"] = resstock_df["out.params.window_area..ft2"] * 0.092903
    resstock_df = resstock_df[["bldg_id", "sqft", "county_code", "latitude", "longitude",
                               "geometry_unit_orientation", "geometry_unit_aspect_ratio",
                               "sqm", "roof_area_sqm", "wall_area_above_grade_exterior_sqm", "window_area_sqm"]].copy()

    bldg_df = pd.DataFrame({"bldg_id": pd.array(list(bldg_ids), dtype="Int64")})
    merged_bldg_df = pd.merge(bldg_df, resstock_df, on="bldg_id", how="left", validate="m:1")

    for _, row in merged_bldg_df.iterrows():
        bldg_id = row["bldg_id"]
        sqm     = row["sqm"]

        if pd.isna(bldg_id):
            continue
        if pd.isna(sqm):
            print(f"    Warning: Missing square footage for building {bldg_id}")
            continue

        bldg_path = bldg_consumption_dir / f"{bldg_id}-0.parquet"
        if not bldg_path.exists():
            print(f"    Warning: Missing consumption file for {bldg_id}")
            continue

        try:
            df_bldg = pd.read_parquet(bldg_path, engine="fastparquet")
            if "timestamp" in df_bldg.columns:
                df_bldg["datetime"] = pd.to_datetime(df_bldg["timestamp"])
            else:
                print(f"    Error: {bldg_path.name} missing 'timestamp'")
                continue

            # Include weather data (DNI) to the building data
            missing_weather = [c for c in (DNI_COL, DHI_COL) if c not in df_bldg.columns]
            if missing_weather:
                print(f"    Warning: Missing {missing_weather} in consumption file for {bldg_id}")
                continue

            df_bldg["dni_wm2"] = df_bldg[DNI_COL].fillna(0)
            df_bldg["dhi_wm2"] = df_bldg[DHI_COL].fillna(0)

            # -------------------------------------------------------------
            # Orientation-aware solar gain (replaces flat DNI * sqm)
            # -------------------------------------------------------------
            try:
                bdg_geom = load_hpxml_geometry(input_dir, int(bldg_id))
                sun_elevation, sun_azimuth = calculate_sun_position(
                    df_bldg, row["latitude"], row["longitude"]
                )
                irradiances = calculate_solar_radiation(
                    bdg_geom,
                    df_bldg["dni_wm2"],
                    df_bldg["dhi_wm2"],
                    sun_elevation,
                    sun_azimuth,
                )

                for name, values in irradiances.items():
                    df_bldg[name] = values

            except (FileNotFoundError, ET.ParseError, AttributeError, KeyError) as e:
                print(f"    Error: HPXML geometry failed for {bldg_id} ({e})")
                continue

            df_cols = df_bldg.columns
            if ts_config["indoor_temp_key"] not in df_cols:
                print(f"    Error: Missing indoor temp for {bldg_id}")
                continue

            if OUTDOOR_TEMP_COL not in df_cols:
                print(f"    Warning: Missing outdoor temp for {bldg_id}, skipping")
                continue

            if (
                ts_config["cooling_load_key"] not in df_cols or
                df_bldg[ts_config["cooling_load_key"]].isna().all()
            ):
                df_bldg[ts_config["cooling_load_key"]] = 0

            if (
                ts_config["heating_load_key"] not in df_cols or
                df_bldg[ts_config["heating_load_key"]].isna().all()
            ):
                df_bldg[ts_config["heating_load_key"]] = 0

            has_solar        = DHI_COL in df_cols and DNI_COL in df_cols
            has_wind         = WIND_COL     in df_cols
            has_humidity     = HUMIDITY_COL in df_cols

            if not has_solar and not skip_missing_weather:
                continue

            has_lighting  = LIGHTING_COL  in df_cols
            has_equipment = EQUIPMENT_COL in df_cols
            has_dhw       = DHW_COL       in df_cols
            has_people    = PEOPLE_COL    in df_cols

            base_cols = [
                "datetime",
                OUTDOOR_TEMP_COL,
                ts_config["indoor_temp_key"],
                ts_config["cooling_load_key"],
                ts_config["heating_load_key"],
            ]
            weather_src_cols  = [c for c, f in [(DHI_COL, has_solar), (DNI_COL, has_solar) ,(WIND_COL, has_wind), (HUMIDITY_COL, has_humidity)] if f]
            internal_src_cols = [c for c, f in [(LIGHTING_COL, has_lighting), (EQUIPMENT_COL, has_equipment), (DHW_COL, has_dhw), (PEOPLE_COL, has_people)] if f]
            irradiance_cols = [
                "I_east",
                "I_west",
                "I_northeast",
                "I_southwest",
                "I_north",
                "I_south",
                "I_northwest",
                "I_southeast",
                "I_roof",
                "I_roof_north",
                "I_roof_northeast",
                "I_roof_east",
                "I_roof_southeast",
                "I_roof_south",
                "I_roof_southwest",
                "I_roof_west",
                "I_roof_northwest"
            ]

            df_bldg = df_bldg[base_cols + weather_src_cols + internal_src_cols + irradiance_cols].copy()

            df_bldg.rename(columns={
                OUTDOOR_TEMP_COL:                  "outdoor_temp_c",
                ts_config["indoor_temp_key"]:      "indoor_temp_c",
                ts_config["cooling_load_key"]:     "cooling_load_kbtu",
                ts_config["heating_load_key"]:     "heating_load_kbtu",
            }, inplace=True)

            df_bldg["cooling_load_w"] = df_bldg["cooling_load_kbtu"] * 1172.284
            df_bldg["heating_load_w"] = df_bldg["heating_load_kbtu"] * 1172.284

            if has_wind:
                df_bldg.rename(columns={WIND_COL: "wind_speed"}, inplace=True)
            if has_humidity:
                df_bldg.rename(columns={HUMIDITY_COL: "outdoor_humidity"}, inplace=True)

            df_bldg["lighting_gain_w"]  = (df_bldg[LIGHTING_COL]  * 4000 * LIGHTING_FRACTION)  if has_lighting  else 0.0
            df_bldg["equipment_gain_w"] = (df_bldg[EQUIPMENT_COL] * 4000 * EQUIPMENT_FRACTION) if has_equipment else 0.0
            df_bldg["dhw_gain_w"]       = (df_bldg[DHW_COL]       * 1172.284 * DHW_FRACTION)   if has_dhw       else 0.0

            if has_lighting:  df_bldg.drop(columns=[LIGHTING_COL],  inplace=True)
            if has_equipment: df_bldg.drop(columns=[EQUIPMENT_COL], inplace=True)
            if has_dhw:       df_bldg.drop(columns=[DHW_COL],       inplace=True)

            if has_people:
                df_bldg.rename(columns={PEOPLE_COL: "people_gain_w"}, inplace=True)
            else:
                df_bldg["people_gain_w"] = 0.0

        except Exception as e:
            print(f"    Error reading {bldg_id}-0.parquet: {e}")
            continue

        all_ts_dict[int(bldg_id)] = df_bldg.copy()

        if save_outputs:
            save_dir = output_dir / "thermal_model" / "timeseries"
            save_dir.mkdir(parents=True, exist_ok=True)
            df_bldg.to_csv(save_dir / f"{bldg_id}_in_ts.csv", index=False)

    return all_ts_dict

# ============================================================
# Function 2: Regression coefficients
# ============================================================
def compute_regression_coefficients(
    all_ts_dict,
    output_dir,
    feature_set="baseline",
    required_columns=None,
):
    """Fits the constrained thermal regression and verifies it per building.

    For each building, fits T_in(t) - T_in(t-1) = k1*[T_out(t-1)-T_in(t-1)]
    + sum_o k2_o * I_o(t) + k3 * Q_net(t-1) via constrained least squares
    (all k >= 0, unchanged from the original implementation), then adds
    verification diagnostics on top of that same fit: Newey-West HAC
    standard errors (as before), plus per-coefficient t-stats/p-values,
    a joint HAC Wald test over all coefficients (as before, now named
    f_stat_all/f_pval_all), group-level Wald tests for the wall/window
    and roof orientation blocks, active-constraint flags for coefficients
    pinned at the k>=0 boundary (whose se/t/p are not meaningful under
    standard OLS asymptotics), and the design matrix's condition number
    (a multicollinearity diagnostic -- ratio of largest to smallest
    singular value of X; high values mean individual orientation
    coefficients can be unstable even when the overall fit is good).

    Structurally-absent orientations (columns identically zero for a
    building, e.g. no north-facing roof) are excluded from the fit as
    before, but are now reported as NaN rather than 0 for the
    coefficient and its se/t/p, so they don't get silently averaged into
    cross-building orientation statistics as "measured effect of zero".

    Args:
        all_ts_dict: Mapping of bldg_id -> per-building timeseries
            DataFrame, as produced by create_building_timeseries.
        output_dir: Base output directory (kept for interface
            compatibility with the calling pipeline; not written to by
            this function).
        feature_set: Name of the feature set being fit (kept for
            interface compatibility / logging; not used in the
            computation itself).
        required_columns: Mapping describing how to build each
            regression feature from timeseries columns (see
            create_building_timeseries / FEATURE_SETS for the expected
            shape). Defaults to the 3-feature baseline if None.

    Returns:
        A list of dicts, one per successfully-fit building, with the
        original columns (bldg_id, k1, k2_<orientation>, k3, mse,
        r_squared, nw_lags, se_k1, se_k2_<orientation>, se_k3, f_stat,
        f_pval) unchanged in meaning, plus: f_stat_all/f_pval_all (same
        quantity as the original f_stat/f_pval, kept for backward
        compatibility), f_stat_<group>/f_pval_<group>/q_<group> for the
        wall/window and roof orientation groups, t_<name>/p_<name>/
        active_constraint_<name> per coefficient, cond_number, and
        dropped_features (comma-separated orientations excluded from
        the fit for that building). Buildings with fewer than 2 valid
        observations, a missing required column, or zero kept features
        are skipped, exactly as before.
    """
    results = []

    if required_columns is None:
        required_columns = {
            "temp_diff_lag":     ["outdoor_temp_c", "indoor_temp_c"],
            "radiation":         "solar_radiation_w",
            "heat_minus_cool_w": ["heating_load_w", "cooling_load_w"],
        }

    for bldg_id, df in all_ts_dict.items():
        if df.shape[0] < 2:
            continue

        df["cooling_load_w"] = df["cooling_load_w"].fillna(0)
        df["heating_load_w"] = df["heating_load_w"].fillna(0)
        # df["indoor_temp_c"]  = (df["indoor_temp_c"] * 2).round() / 2

        df_lag = df.shift(1)

        X_dict = {}
        skip_building = False

        for feature_name, col_spec in required_columns.items():
            if isinstance(col_spec, list):
                if feature_name == "heat_minus_cool_w":
                    X_dict[feature_name] = df_lag[col_spec[0]] - df_lag[col_spec[1]]
                elif feature_name == "internal_gains_minus_cool_w":
                    net = df_lag[col_spec[0]].copy()
                    for extra_col in col_spec[1:-1]:
                        net = net + df_lag[extra_col].fillna(0)
                    net = net - df_lag[col_spec[-1]]
                    X_dict[feature_name] = net
                elif feature_name == "temp_diff_lag":
                    if col_spec[0] not in df_lag.columns or col_spec[1] not in df_lag.columns:
                        skip_building = True
                        break
                    X_dict[feature_name] = df_lag[col_spec[0]] - df_lag[col_spec[1]]
            elif "lag" in feature_name:
                col = col_spec
                if col not in df_lag.columns:
                    skip_building = True
                    break
                X_dict[feature_name] = df_lag[col]
            else:
                col = col_spec
                if col not in df.columns:
                    skip_building = True
                    break
                X_dict[feature_name] = df[col]

        if skip_building or not X_dict:
            continue

        X = pd.DataFrame(X_dict)
        y = df["indoor_temp_c"] - df_lag["indoor_temp_c"]

        valid_idx = X.dropna().index
        X = X.loc[valid_idx]
        y = y.loc[valid_idx]

        if X.shape[0] < 2:
            continue

        X_vals = X.values.astype(np.float64)
        y_vals = y.values.astype(np.float64)

        # -------------------------------------------
        # Constrained least squares: all k >= 0
        # -------------------------------------------
        original_columns = list(X.columns)
        keep_mask = (X != 0).any(axis=0)

        X = X.loc[:, keep_mask]
        X_vals = X.values.astype(np.float64)
        y_vals = y.values.astype(np.float64)

        n_features = X_vals.shape[1]

        result_lsq = lsq_linear(
            X_vals, y_vals,
            bounds=(np.zeros(n_features), np.inf * np.ones(n_features))
        )
        coef_kept = result_lsq.x
        # Solver-reported active set: -1 means the lower bound (k >= 0) is active.
        # 'trf' leaves ~1e-13..1e-44 residue at the bound, so snap those to an exact 0.0
        # before coef_kept is used for anything else (coefficients, predictions, residuals, HAC, Wald tests).
        active_kept = (result_lsq.active_mask == -1)
        coef_kept = np.where(active_kept, 0.0, coef_kept)

        # NaN (not 0) for structurally-absent orientations: a building with
        # no north-facing roof should be excluded from cross-building
        # averages of k2_roof_north, not silently counted as "measured
        # effect of zero" -- that would bias the average toward zero in
        # proportion to how often the orientation is missing.
        coefficients = np.full(len(original_columns), np.nan)
        kept_idx = np.where(keep_mask)[0]
        coefficients[kept_idx] = coef_kept

        # -------------------------------------------
        # Fit quality
        # -------------------------------------------
        y_pred_delta = X_vals @ coef_kept

        T_in_actual = df.loc[valid_idx, "indoor_temp_c"].astype(np.float64)
        T_in_lag    = df_lag.loc[valid_idx, "indoor_temp_c"].astype(np.float64)
        T_in_pred   = T_in_lag + y_pred_delta

        # r_squared: ORIGINAL definition, computed on the temperature level T_in(t).
        ss_res    = np.sum((T_in_actual.values - T_in_pred.values) ** 2)
        ss_tot    = np.sum((T_in_actual.values - T_in_actual.mean()) ** 2)
        r_squared = (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

        # Additional (does not replace r_squared): R^2 on the temperature change
        # dT(t) = T_in(t) - T_in(t-1). The residuals are the same as above; only
        # the denominator differs (variance of dT instead of variance of T_in).
        #   r_squared_dT          centered: skill vs. predicting the mean change
        #   r_squared_persistence uncentered (the regression has no intercept):
        #                         skill vs. the naive forecast T_in(t) = T_in(t-1)
        ss_tot_dT_centered = np.sum((y_vals - y_vals.mean()) ** 2)
        ss_tot_dT_zero     = np.sum(y_vals ** 2)
        r_squared_dT          = (1 - ss_res / ss_tot_dT_centered) if ss_tot_dT_centered > 0 else np.nan
        r_squared_persistence = (1 - ss_res / ss_tot_dT_zero) if ss_tot_dT_zero > 0 else np.nan

        mse = mean_squared_error(T_in_actual.values, T_in_pred.values)

        # -------------------------------------------
        # Newey-West HAC covariance and SE
        # -------------------------------------------
        T_obs     = X_vals.shape[0]
        n_lags    = int(4 * (T_obs / 100) ** (2 / 9))

        residuals = y_vals - y_pred_delta
        V_hac     = newey_west_cov(X_vals, residuals, n_lags=n_lags)
        se        = np.sqrt(np.diag(V_hac).clip(0))

        se_full = np.full(len(original_columns), np.nan)
        se_full[kept_idx] = se

        # -------------------------------------------
        # Joint HAC F-test: H0: k1 = k2 = k3 = 0
        # -------------------------------------------
        q = n_features
        try:
            V_hac_inv = np.linalg.inv(V_hac)
            f_stat = (coef_kept @ V_hac_inv @ coef_kept) / q
        except np.linalg.LinAlgError:
            V_hac_inv = np.linalg.pinv(V_hac)
            f_stat = (coef_kept @ V_hac_inv @ coef_kept) / q

        f_pval = scipy_stats.chi2.sf(f_stat * q, df=q)

        # -------------------------------------------
        # Verification additions (do not touch the fit above): per-
        # coefficient t/p-values, group-level Wald tests for the wall/
        # window and roof orientation blocks, active-constraint flags,
        # and a multicollinearity diagnostic. Indices below match the
        # fixed column layout already used for `coefficients`/`se_full`
        # (0=k1, 1..8=wall/window orientations, 9..17=roof orientations,
        # 18=k3), so nothing about how the fit itself is computed changes.
        # -------------------------------------------
        FEATURE_NAME_BY_INDEX = [
            "k1",
            "k2_east", "k2_west", "k2_northeast", "k2_southwest",
            "k2_north", "k2_south", "k2_northwest", "k2_southeast",
            "k2_roof",
            "k2_roof_north", "k2_roof_northeast", "k2_roof_east",
            "k2_roof_southeast", "k2_roof_south", "k2_roof_southwest",
            "k2_roof_west", "k2_roof_northwest",
            "k3",
        ]
        WALL_IDX = list(range(1, 9))
        ROOF_IDX = list(range(9, 18))

        # original-column-index -> position within coef_kept/V_hac
        pos_in_kept = {orig_idx: i for i, orig_idx in enumerate(kept_idx)}

        def _group_wald(idx_group):
            """Wald chi2 test that a subset of kept coefficients is zero."""
            sub_pos = [pos_in_kept[i] for i in idx_group if i in pos_in_kept]
            qg = len(sub_pos)
            if qg == 0:
                return np.nan, np.nan, 0
            b = coef_kept[sub_pos]
            Vg = V_hac[np.ix_(sub_pos, sub_pos)]
            try:
                Vg_inv = np.linalg.inv(Vg)
            except np.linalg.LinAlgError:
                Vg_inv = np.linalg.pinv(Vg)
            stat = float(b @ Vg_inv @ b) / qg
            pval = scipy_stats.chi2.sf(stat * qg, df=qg)
            return stat, pval, qg

        f_stat_walls, f_pval_walls, q_walls = _group_wald(WALL_IDX)
        f_stat_roof,  f_pval_roof,  q_roof  = _group_wald(ROOF_IDX)

        # Per-coefficient t-stat / p-value, full-length (NaN where dropped).
        t_full = np.full(len(original_columns), np.nan)
        p_full = np.full(len(original_columns), np.nan)
        active_constraint_full = np.zeros(len(original_columns), dtype=bool)

        with np.errstate(divide="ignore", invalid="ignore"):
            t_kept = np.where(se > 0, coef_kept / se, np.nan)
        p_kept = 2 * scipy_stats.norm.sf(np.abs(t_kept))

        p_kept = np.where(active_kept, np.nan, p_kept)
        t_kept = np.where(active_kept, np.nan, t_kept)

        t_full[kept_idx] = t_kept
        p_full[kept_idx] = p_kept
        active_constraint_full[kept_idx] = active_kept

        # cond_number = sigma_max / sigma_min of the design matrix. On the raw X
        # it mostly measures unit differences (degC vs W vs W/m2), not
        # collinearity. So we report it on column-scaled X (each column divided
        # by its L2 norm), which is the standard Belsley-Kuh-Welsch form.
        # Rough reading: < 30 fine, 30-100 moderate, > 100 severe collinearity.
        try:
            col_norm = np.linalg.norm(X_vals, axis=0)
            col_norm[col_norm == 0] = 1.0
            cond_number     = float(np.linalg.cond(X_vals / col_norm))
            cond_number_raw = float(np.linalg.cond(X_vals))
        except np.linalg.LinAlgError:
            cond_number     = np.nan
            cond_number_raw = np.nan

        dropped_idx = [i for i in range(len(original_columns)) if i not in pos_in_kept]
        dropped_features = ",".join(FEATURE_NAME_BY_INDEX[i] for i in dropped_idx)

        row = {
            "bldg_id":   bldg_id,
            "k1":        coefficients[0],
            "k2_east": coefficients[1],
            "k2_west": coefficients[2],
            "k2_northeast": coefficients[3],
            "k2_southwest": coefficients[4],
            "k2_north": coefficients[5],
            "k2_south": coefficients[6],
            "k2_northwest": coefficients[7],
            "k2_southeast": coefficients[8],
            "k2_roof": coefficients[9],
            "k2_roof_north": coefficients[10],
            "k2_roof_northeast": coefficients[11],
            "k2_roof_east": coefficients[12],
            "k2_roof_southeast": coefficients[13],
            "k2_roof_south": coefficients[14],
            "k2_roof_southwest": coefficients[15],
            "k2_roof_west": coefficients[16],
            "k2_roof_northwest": coefficients[17],
            "k3":        coefficients[18],
            "mse":       mse,
            "r_squared": r_squared,                          # original (level of T_in)
            "r_squared_dT": r_squared_dT,                    # on dT, centered
            "r_squared_persistence": r_squared_persistence,  # on dT, uncentered
            "nw_lags":   n_lags,
            "se_k1":     se_full[0],
            "se_k2_east": se_full[1],
            "se_k2_west": se_full[2],
            "se_k2_northeast": se_full[3],
            "se_k2_southwest": se_full[4],
            "se_k2_north": se_full[5],
            "se_k2_south": se_full[6],
            "se_k2_northwest": se_full[7],
            "se_k2_southeast": se_full[8],
            "se_k2_roof": se_full[9],
            "se_k2_roof_north": se_full[10],
            "se_k2_roof_northeast": se_full[11],
            "se_k2_roof_east": se_full[12],
            "se_k2_roof_southeast": se_full[13],
            "se_k2_roof_south": se_full[14],
            "se_k2_roof_southwest": se_full[15],
            "se_k2_roof_west": se_full[16],
            "se_k2_roof_northwest": se_full[17],
            "se_k3":     se_full[18],
            "f_stat":    f_stat,
            "f_pval":    f_pval,
            # ---- verification additions ----
            "cond_number": cond_number,            # on column-scaled X
            "cond_number_raw": cond_number_raw,    # old value (unscaled X)
            "f_stat_all": f_stat,
            "f_pval_all": f_pval,
            "f_stat_k2_walls_windows": f_stat_walls,
            "f_pval_k2_walls_windows": f_pval_walls,
            "q_k2_walls_windows": q_walls,
            "f_stat_k2_roof": f_stat_roof,
            "f_pval_k2_roof": f_pval_roof,
            "q_k2_roof": q_roof,
            "dropped_features": dropped_features,
        }
        for i, name in enumerate(FEATURE_NAME_BY_INDEX):
            row[f"t_{name}"] = t_full[i]
            row[f"p_{name}"] = p_full[i]
            row[f"active_constraint_{name}"] = bool(active_constraint_full[i])

        results.append(row)

    return results


# ============================================================
# Helper: Save regression results as JSON
# ============================================================
def _save_results_json(results_df, out_dir, feature_name):
    """
    Save regression coefficients DataFrame as a JSON file.

    Structure:  { "<bldg_id>": { "k1": ..., "k2_<orientation>": ..., "k3": ...,
                                  "f_pval_all": ..., "f_pval_k2_walls_windows": ...,
                                  "f_pval_k2_roof": ..., "r_squared": ..., "mse": ...,
                                  "cond_number": ... }, ... }

    Note: the previous "k2" entry in keep_cols never matched an actual
    column (there was never a single "k2" -- only k2_<orientation>), so it
    was silently skipped by the `if col not in row.index: continue` guard
    below. Replaced with the real orientation columns plus the new
    verification fields; f_pval_all is the same quantity the old f_pval
    referred to.
    """
    out_json = out_dir / f"regression_coeff_{feature_name}.json"
    keep_cols = [
        "k1",
        "k2_east", "k2_west", "k2_northeast", "k2_southwest",
        "k2_north", "k2_south", "k2_northwest", "k2_southeast",
        "k2_roof", "k2_roof_north", "k2_roof_northeast", "k2_roof_east",
        "k2_roof_southeast", "k2_roof_south", "k2_roof_southwest",
        "k2_roof_west", "k2_roof_northwest",
        "k3",
        "r_squared", "r_squared_dT", "r_squared_persistence", "mse",
        "cond_number", "cond_number_raw",
        "f_pval_all", "f_pval_k2_walls_windows", "f_pval_k2_roof",
    ]

    buildings_dict = {}
    for _, row in results_df.iterrows():
        bldg_key = str(int(row["bldg_id"]))
        bldg_record = {}
        for col in keep_cols:
            if col not in row.index:
                continue
            val = row[col]
            if isinstance(val, (np.floating,)):
                bldg_record[col] = None if np.isnan(val) else float(val)
            elif isinstance(val, (np.integer,)):
                bldg_record[col] = int(val)
            else:
                bldg_record[col] = val
        buildings_dict[bldg_key] = bldg_record

    with open(out_json, "w") as f:
        json.dump(buildings_dict, f, indent=2)

    return out_json


# ============================================================
# Worker function
# ============================================================
def _worker(args):
    (batch_idx, batch_ids, input_dir, output_dir,
     ts_config, feature_sets, save_outputs, skip_missing_weather, tmp_dir) = args

    try:
        ts_dict = create_building_timeseries(
            bldg_ids=batch_ids,
            input_dir=input_dir,
            output_dir=output_dir,
            ts_config=ts_config,
            save_outputs=save_outputs,
            skip_missing_weather=skip_missing_weather,
        )

        counts = {}
        for feature_name, feature_cols in feature_sets.items():
            results = compute_regression_coefficients(
                all_ts_dict=ts_dict,
                output_dir=output_dir,
                feature_set=feature_name,
                required_columns=feature_cols,
            )
            if results:
                tmp_file = tmp_dir / f"{feature_name}_batch_{batch_idx:06d}.parquet"
                pd.DataFrame(results).to_parquet(tmp_file, index=False)
            counts[feature_name] = len(results)

        return counts

    except Exception as e:
        return f"ERROR in batch {batch_idx}: {e}"


# ============================================================
# Function 3: Run pipeline
# ============================================================
def run_pipeline(
    bldg_ids, input_dir, output_dir, ts_config, feature_sets,
    save_outputs=False,
    skip_missing_weather=False,
    batch=False,
    batch_size=100,
    n_workers=24,
):
    import concurrent.futures

    bldg_ids_list = list(bldg_ids)
    total = len(bldg_ids_list)

    for feature_name, feature_cols in feature_sets.items():
        out_dir = output_dir / "thermal_model" / feature_name
        out_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            "feature_set": feature_name,
            "features": list(feature_cols.keys()),
            "constraints": "All coefficients (k1, k2, k3) constrained to be non-negative (>= 0)",
            "indoor_temp_rounding": "none (the 0.5 C rounding line is commented out in the code)",
            "r_squared": "original definition, on the level of T_in(t); r_squared_dT and r_squared_persistence are the same residuals measured against the variance of dT = T_in(t) - T_in(t-1) (centered / uncentered)",
            "cond_number": "condition number of the column-scaled design matrix (raw value in cond_number_raw)",
            "model_form": "T_in(t) = T_in(t-1) + k1*[T_out(t-1)-T_in(t-1)] + k2*Q_rad(t) + k3*[Q_net(t-1)]",
            "standard_errors": "Newey-West HAC, lag = int(4*(T/100)^(2/9)) (Newey & West 1994 rule)",
            "p_values": "Two-sided, normal approximation (large T)",
            "source": "ercot_substation_nrel_map.parquet (unique bldg_ids)",
            "weather_source": "Embedded in consumption parquet files",
            "weather_columns": {
                "dni": "out.weather.direct_normal_solar_radiation..watt_per_m2",
                "dhi": "out.weather.diffuse_solar_radiation..watt_per_m2",
                "wind_speed":      "out.weather.wind_speed..meter_per_second",
                "humidity":        "out.outdoor_air_relative_humidity..percentage",
            },
            "output_formats": ["csv", "parquet", "json"],
            "batched":    batch,
            "batch_size": batch_size if batch else None,
            "n_workers":  n_workers  if batch else None,
            "timestamp":  pd.Timestamp.now().isoformat(),
        }
        metadata_file = out_dir / f"regression_coeff_{feature_name}_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

    if batch:
        batches = [bldg_ids_list[i:i + batch_size] for i in range(0, total, batch_size)]
        n_batches = len(batches)
        tmp_dir = output_dir / "thermal_model" / "_tmp_batch_results"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        print(f"Running in concurrent mode: {total} buildings, "
              f"{n_batches} batches of {batch_size}, {n_workers} workers")

        worker_args = [
            (batch_idx, batch_ids, input_dir, output_dir,
             ts_config, feature_sets, save_outputs, skip_missing_weather, tmp_dir)
            for batch_idx, batch_ids in enumerate(batches)
        ]

        t_start_workers = time.time()
        completed, errors = 0, []

        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_worker, args): args[0] for args in worker_args}
            for future in concurrent.futures.as_completed(futures):
                batch_idx = futures[future]
                result    = future.result()
                completed += 1

                if isinstance(result, str):
                    errors.append(result)
                    print(f"  [{completed}/{n_batches}] Batch {batch_idx} FAILED: {result}")
                else:
                    counts_str = " | ".join(f"{fs}: {n}" for fs, n in result.items())
                    print(f"  [{completed}/{n_batches}] Batch {batch_idx} done "
                          f"({time.time()-t_start_workers:.0f}s elapsed) | {counts_str}")

        if errors:
            print(f"\n{len(errors)} batch(es) failed:")
            for e in errors:
                print(f"  {e}")

        print("\nMerging batch results...")
        for feature_name in feature_sets:
            tmp_files = sorted(tmp_dir.glob(f"{feature_name}_batch_*.parquet"))
            if not tmp_files:
                print(f"  No results found for {feature_name}")
                continue

            merged_df = pd.concat([pd.read_parquet(f) for f in tmp_files], ignore_index=True)
            out_dir     = output_dir / "thermal_model" / feature_name
            out_csv     = out_dir / f"regression_coeff_{feature_name}.csv"
            out_parquet = out_dir / f"regression_coeff_{feature_name}.parquet"
            merged_df.to_csv(out_csv, index=False)
            merged_df.to_parquet(out_parquet, index=False)

            # --- Save as JSON ---
            out_json = _save_results_json(merged_df, out_dir, feature_name)
            print(f"  Saved {feature_name}: {len(merged_df)} buildings -> {out_csv}")
            print(f"  Saved {feature_name} JSON: {out_json}")

            for f in tmp_files:
                f.unlink()

        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    else:
        print(f"Running in single-pass mode: {total} buildings")

        ts_dict = create_building_timeseries(
            bldg_ids=bldg_ids_list,
            input_dir=input_dir,
            output_dir=output_dir,
            ts_config=ts_config,
            save_outputs=save_outputs,
            skip_missing_weather=skip_missing_weather,
        )

        for feature_name, feature_cols in feature_sets.items():
            results    = compute_regression_coefficients(
                all_ts_dict=ts_dict,
                output_dir=output_dir,
                feature_set=feature_name,
                required_columns=feature_cols,
            )
            results_df  = pd.DataFrame(results)
            out_dir     = output_dir / "thermal_model" / feature_name
            out_csv     = out_dir / f"regression_coeff_{feature_name}.csv"
            out_parquet = out_dir / f"regression_coeff_{feature_name}.parquet"
            results_df.to_csv(out_csv, index=False)
            results_df.to_parquet(out_parquet, index=False)

            # --- Save as JSON ---
            out_json = _save_results_json(results_df, out_dir, feature_name)
            print(f"\nSaved {feature_name} coefficients ({len(results_df)} buildings): {out_csv}")
            print(f"Saved {feature_name} JSON: {out_json}")


# ============================================================
# Function 4: Plot lowest R-squared buildings
# ============================================================
def _coef_column(feature_name):
    """Feature name -> coefficient column in the regression CSV."""
    if feature_name == "temp_diff_lag":
        return "k1"
    if feature_name == "radiation":
        return "k2"
    if feature_name in ("heat_minus_cool_w", "internal_gains_minus_cool_w"):
        return "k3"
    if feature_name.startswith("I_"):
        return "k2_" + feature_name[len("I_"):]
    return feature_name


def plot_lowest_r2_buildings(all_ts_dict, output_dir, feature_set="baseline"):
    coeff_file = output_dir / "thermal_model" / feature_set / f"regression_coeff_{feature_set}.csv"
    if not coeff_file.exists():
        print(f"Regression coefficients file not found: {coeff_file}")
        return

    coeffs_df = pd.read_csv(coeff_file)

    metadata_file = output_dir / "thermal_model" / feature_set / f"regression_coeff_{feature_set}_metadata.json"
    if metadata_file.exists():
        with open(metadata_file, "r") as f:
            feature_names = json.load(f).get("features", [])
    else:
        feature_names = ["temp_diff_lag", "radiation", "heat_minus_cool_w"]

    r_squared_list = []

    for bldg_id, df in all_ts_dict.items():
        df["heating_load_w"] = df["heating_load_w"].fillna(0)
        df["cooling_load_w"] = df["cooling_load_w"].fillna(0)
        # df["indoor_temp_c"]  = (df["indoor_temp_c"] * 2).round() / 2
        df_lag = df.shift(1)

        X_dict = {}
        skip_building = False

        for feature_name in feature_names:
            if feature_name == "internal_gains_minus_cool_w":
                net = df_lag["heating_load_w"].copy()
                for col in ["lighting_gain_w", "equipment_gain_w", "dhw_gain_w", "people_gain_w"]:
                    if col in df_lag.columns:
                        net = net + df_lag[col].fillna(0)
                net = net - df_lag["cooling_load_w"]
                X_dict[feature_name] = net
            elif feature_name == "heat_minus_cool_w":
                X_dict[feature_name] = df_lag["heating_load_w"] - df_lag["cooling_load_w"]
            elif feature_name == "temp_diff_lag":
                if "outdoor_temp_c" not in df_lag.columns or "indoor_temp_c" not in df_lag.columns:
                    skip_building = True; break
                X_dict[feature_name] = df_lag["outdoor_temp_c"] - df_lag["indoor_temp_c"]
            elif feature_name == "radiation":
                if "solar_radiation_w" not in df.columns:
                    skip_building = True; break
                X_dict[feature_name] = df["solar_radiation_w"]
            elif "lag" in feature_name:
                base_col = feature_name.replace("_lag", "")
                if base_col not in df.columns:
                    skip_building = True; break
                X_dict[feature_name] = df_lag[base_col]
            else:
                if feature_name not in df.columns:
                    skip_building = True; break
                X_dict[feature_name] = df[feature_name]

        if skip_building:
            continue

        X = pd.DataFrame(X_dict)
        coeff_row = coeffs_df[coeffs_df["bldg_id"] == int(bldg_id)]
        if coeff_row.empty:
            continue

        # Map every feature to its coefficient column (k1, k2_<orientation>, k3);
        # a NaN coefficient means the feature was dropped for this building.
        delta_T_pred = 0.0
        for fname in feature_names:
            ccol = _coef_column(fname)
            if ccol not in coeff_row.columns:
                continue
            kval = coeff_row[ccol].values[0]
            if np.isnan(kval):
                continue
            delta_T_pred = delta_T_pred + kval * X[fname]
        y_pred       = df_lag["indoor_temp_c"] + delta_T_pred

        valid_idx      = y_pred.dropna().index
        T_in_actual    = df.loc[valid_idx, "indoor_temp_c"].values
        T_in_pred_vals = y_pred.loc[valid_idx].values

        ss_res    = np.sum((T_in_actual - T_in_pred_vals) ** 2)
        ss_tot    = np.sum((T_in_actual - T_in_actual.mean()) ** 2)
        r_squared = (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

        r_squared_list.append((bldg_id, r_squared, df["datetime"], df["indoor_temp_c"], y_pred))

    if not r_squared_list:
        print("No buildings to plot.")
        return

    bottom3      = sorted([e for e in r_squared_list if not np.isnan(e[1])], key=lambda x: x[1])[:3]
    plots_folder = output_dir / "thermal_model" / feature_set / "plots"
    plots_folder.mkdir(parents=True, exist_ok=True)

    plt.ion()
    for bldg_id, r_squared, dt, y_true, y_pred in bottom3:
        plt.figure(figsize=(12, 5))
        plt.plot(dt, y_true, label="Actual (rounded)")
        plt.plot(dt, y_pred, label="Reconstructed")
        plt.title(f"{feature_set} | Building {bldg_id} | R²={r_squared:.4f}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_folder / f"{feature_set}_{bldg_id}_low_r2.png", dpi=300)
        plt.show(block=False)
        plt.pause(0.5)
    plt.show(block=True)


def get_buildings_ids(output_dir):
    consumption_dir = output_dir / "consumption_files"
    bldg_ids = [
        int(filename.split("-")[0])
        for filename in os.listdir(consumption_dir)
        if filename.endswith("-0.parquet")
    ]
    return bldg_ids

# ============================================================
# MAIN SCRIPT
# ============================================================
if __name__ == "__main__":

    use_batching = False
    batch_size   = 100
    n_workers    = 20
    save_flag    = False

    current_path = Path(__file__).resolve()
    parent_dir   = current_path.parents[1]
    input_dir    = parent_dir / "in"
    output_dir   = parent_dir / "out"

    ts_config = {
        "indoor_temp_key":  "out.indoor_temperature.conditioned_space..c",
        "cooling_load_key": "out.load.cooling.energy_delivered..kbtu",
        "heating_load_key": "out.load.heating.energy_delivered..kbtu",
    }

    # =========================================================
    # FEATURE SETS
    # =========================================================
    FEATURE_SETS = {
        # "baseline": {
        #     "temp_diff_lag":     ["outdoor_temp_c", "indoor_temp_c"],
        #     "radiation":         "solar_radiation_w",
        #     "heat_minus_cool_w": ["heating_load_w", "cooling_load_w"],
        # },
        "baseline_internal_gains": {
            "temp_diff_lag":               ["outdoor_temp_c", "indoor_temp_c"],

            "I_east": "I_east",
            "I_west": "I_west",
            "I_northeast": "I_northeast",
            "I_southwest": "I_southwest",
            "I_north": "I_north",
            "I_south": "I_south",
            "I_northwest": "I_northwest",
            "I_southeast": "I_southeast",
            "I_roof": "I_roof",
            "I_roof_north": "I_roof_north",
            "I_roof_northeast": "I_roof_northeast",
            "I_roof_east": "I_roof_east",
            "I_roof_southeast": "I_roof_southeast",
            "I_roof_south": "I_roof_south",
            "I_roof_southwest": "I_roof_southwest",
            "I_roof_west": "I_roof_west",
            "I_roof_northwest": "I_roof_northwest",

            "internal_gains_minus_cool_w": [
                "heating_load_w",
                "lighting_gain_w",
                "equipment_gain_w",
                "dhw_gain_w",
                "people_gain_w",
                "cooling_load_w",   # last entry is subtracted
            ],
        },
    }

    bldg_ids = get_buildings_ids(output_dir)
    # bldg_ids = ["41805"]

    print(f"\n=== Found {len(bldg_ids)} unique building IDs in substation map ===")
    print(f"=== Feature sets: {', '.join(FEATURE_SETS.keys())} ===")
    print(f"=== Concurrent: {use_batching} | Batch size: {batch_size} | Workers: {n_workers if use_batching else 'N/A'} ===\n")

    t_start = time.time()

    run_pipeline(
        bldg_ids=bldg_ids,
        input_dir=input_dir,
        output_dir=output_dir,
        ts_config=ts_config,
        feature_sets=FEATURE_SETS,
        save_outputs=save_flag,
        skip_missing_weather=True,
        batch=use_batching,
        batch_size=batch_size,
        n_workers=n_workers,
    )

    t_elapsed = time.time() - t_start
    print(f"\nDone! Elapsed time: {int(t_elapsed//3600)}h {int((t_elapsed%3600)//60)}m {int(t_elapsed%60)}s\n")