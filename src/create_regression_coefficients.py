"""Thermal model regression coefficients (k1, k2, k3) for every ResStock building.

For each building the indoor temperature variation is modelled as

    T_in(t) - T_in(t-1) = k1 * [T_out(t-1) - T_in(t-1)]
                        + k2 * solar_radiation_w(t)
                        + k3 * Q_net(t-1)

with k1, k2, k3 >= 0, where solar_radiation_w is the sum of area * irradiance
over every sun-exposed surface (walls and roof, from the HPXML files) and
Q_net is heating + internal gains - cooling. Inputs come from the ResStock
consumption files in out/consumption_files and the HPXML files in in/hpxml.

Pipeline:
    create_building_timeseries -> compute_regression_coefficients -> run_pipeline
    (build the per-building time series, fit the constrained least squares, and
    run both over batches of buildings in parallel, saving CSV/parquet/JSON).

Output: out/thermal_model/<feature_set>/regression_coeff_<feature_set>.{csv,parquet,json}

Usage (from src/):
    python create_regression_coefficients.py
"""
import concurrent.futures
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
    """Computes the sun elevation and azimuth for every timestamp of a building.

    Args:
        df: Building time series with a "datetime" column (naive, EST).
        lat: Latitude of the building weather file [deg].
        lon: Longitude of the building weather file [deg].

    Returns:
        (elevation, azimuth) numpy arrays in radians. Elevation is the apparent
        elevation clipped at 0 (sun below the horizon); azimuth is measured
        clockwise from north and forced to 0 when the sun is below the horizon.
    """
    # ResStock timestamps are in EST (UTC-5). DNI/DHI are interpolated to 15 min
    # as point values at the timestamp, so no half-step shift is applied
    # (with a -7.5 min shift, rows with irradiance but sun below the horizon appear).
    t = pd.DatetimeIndex(df["datetime"]).tz_localize("Etc/GMT+5")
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
    """Reads the roofs, walls and windows of a building from its HPXML file.

    Only walls between the conditioned space and the outside are returned
    (walls adjacent to other units, garages or attics are ignored).

    Args:
        input_dir: Path to the "in" directory that contains "hpxml/".
        bldg_id: Integer building id (the folder is bldg<id:07d>-up00).

    Returns:
        Dict with the lists "roofs", "walls" and "windows". Each element is a
        dict with orientation, azimuth [deg], area [ft2] and the surface
        properties. Roof entries also have "tilt" [rad] (0 = flat).
    """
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
            "area": area, # Gross area (including doors/windows)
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
    """Generic tilted-surface irradiance (isotropic diffuse sky model).

    Args:
        dni: Direct normal irradiance [W/m2] (time series).
        dhi: Diffuse horizontal irradiance [W/m2] (time series).
        elevation: Sun elevation [rad].
        azimuth: Sun azimuth [rad], clockwise from north.
        surface_azimuth_deg: Azimuth the surface faces [deg].
        tilt: Surface tilt from the horizontal [rad] (pi/2 = vertical).

    Returns:
        Irradiance on the surface [W/m2]: direct beam (only with the sun above
        the horizon) plus the isotropic diffuse sky component.
    """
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
    """Irradiance [W/m2] on a vertical surface (tilt = 90°), for walls and windows.

    Arguments as in _tilted_surface_irradiance; wall_azimuth_deg is the azimuth
    the wall faces [deg].
    """
    return _tilted_surface_irradiance(
        dni, dhi, elevation, azimuth, wall_azimuth_deg, tilt=math.pi / 2
    )

def roof_irradiance(dni, dhi, elevation, azimuth, roof_azimuth_deg, tilt):
    """Irradiance [W/m2] on a roof face: tilt 0 = flat, pitch angle = gable/hip face.

    Arguments as in _tilted_surface_irradiance; roof_azimuth_deg is the azimuth
    the roof face looks to [deg] and tilt is in radians.
    """
    if tilt == 0:
        # azimuth is irrelevant for a flat roof (sin(tilt)=0 kills that term),
        # but pass 0 explicitly for clarity rather than relying on it.
        return _tilted_surface_irradiance(dni, dhi, elevation, azimuth, 0, tilt=0.0)
    return _tilted_surface_irradiance(dni, dhi, elevation, azimuth, roof_azimuth_deg, tilt)

FT2_TO_M2 = 0.092903

def calculate_solar_radiation(bdg, dni, dhi, elevation, azimuth):
    """Solar regressor of the model: sum of area * irradiance over all surfaces.

    Sums, over every sun-exposed surface (exterior walls adjacent to the
    conditioned space, and roof faces), the area [m2] times the irradiance
    [W/m2] on that surface. Wall areas in the HPXML are gross, so windows are
    already inside them. No physical factors (absorptance, SHGC, U) are
    applied: those are left to k2, and later to the network through the
    building attributes.

    Args:
        bdg: Building geometry from load_hpxml_geometry.
        dni: Direct normal irradiance [W/m2] (time series).
        dhi: Diffuse horizontal irradiance [W/m2] (time series).
        elevation: Sun elevation [rad].
        azimuth: Sun azimuth [rad], clockwise from north.

    Returns:
        Time series of the total solar input [W] (sum of area * irradiance).
    """
    solar_area_w = 0   # sum of area [m2] * irradiance [W/m2] over all surfaces

    # Walls + windows + doors irradiance
    for wall in bdg["walls"]:
        i_wall = wall_irradiance(dni, dhi, elevation, azimuth, wall["azimuth"])
        solar_area_w += wall["area"] * FT2_TO_M2 * i_wall

    # Roof irradiance: flat roofs use the horizontal formula, pitched faces
    # (gable/hip) use their own tilt and azimuth
    for roof in bdg["roofs"]:
        if roof["tilt"] == 0 or roof["orientation"] is None:
            i_roof = roof_irradiance(dni, dhi, elevation, azimuth, 0, tilt=0.0)
        else:
            i_roof = roof_irradiance(dni, dhi, elevation, azimuth, roof["azimuth"], roof["tilt"])
        solar_area_w += roof["area"] * FT2_TO_M2 * i_roof

    return solar_area_w

# ============================================================
# Function 1: Create building timeseries from a list of bldg_ids
# ============================================================
def create_building_timeseries(
    bldg_ids, input_dir, output_dir, ts_config,
    save_outputs=False,
):
    """Builds the per-building time series used by the regression.

    Reads the consumption file of each building, checks that it has the data
    needed for k1, k2 and k3, computes the solar regressor from the HPXML
    geometry and converts loads and internal gains to watts. Buildings that
    cannot be fitted are skipped with a warning:
        - no square footage / latitude-longitude entry in TX_upgrade0.parquet,
        - no consumption file or timestamp,
        - outdoor/indoor temperature or DNI/DHI missing or entirely NaN,
        - all k3 inputs (heating/cooling loads and lighting, equipment, hot
          water and people gains) missing or zero (the k3 regressor would be
          identically zero),
        - HPXML geometry that cannot be read.

    NaN or absent individual k3 inputs are otherwise treated as 0.

    Args:
        bldg_ids: Iterable of building ids to process.
        input_dir: Path to the "in" directory (TX_upgrade0.parquet, hpxml/).
        output_dir: Path to the "out" directory (consumption_files/).
        ts_config: Dict with the column names "indoor_temp_key",
            "cooling_load_key" and "heating_load_key".
        save_outputs: If True, saves each time series as CSV in
            out/thermal_model/timeseries.

    Returns:
        Dict bldg_id (int) -> DataFrame with datetime, outdoor_temp_c,
        indoor_temp_c, cooling_load_w, heating_load_w, lighting_gain_w,
        equipment_gain_w, dhw_gain_w, people_gain_w, solar_radiation_w and the
        optional weather columns.
    """
    bldg_consumption_dir = output_dir / "consumption_files"

    # Optional weather columns (kept in the time series if present, unused by the fit)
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

    # Consumption columns that must always exist (and not be entirely NaN):
    #   k1: outdoor and indoor temperature
    #   k2: DNI and DHI (plus latitude/longitude and HPXML geometry)
    required_consumption_cols = [
        OUTDOOR_TEMP_COL,
        ts_config["indoor_temp_key"],
        DNI_COL,
        DHI_COL,
    ]

    # Inputs of the k3 regressor (heating + internal gains - cooling). A NaN or
    # absent column here means "no such load/gain" and is treated as 0, so a
    # single one missing is fine (e.g. a home without air conditioning). Only
    # if all of them are missing or zero is the regressor identically zero and
    # k3 cannot be estimated.
    k3_input_cols = [
        ts_config["heating_load_key"],
        ts_config["cooling_load_key"],
        LIGHTING_COL,
        EQUIPMENT_COL,
        DHW_COL,
        PEOPLE_COL,
    ]

    # Fraction of each internal gain that ends up as heat in the conditioned
    # space (the hot water gain is disabled with 0)
    LIGHTING_FRACTION  = 1.0
    EQUIPMENT_FRACTION = 0.9
    DHW_FRACTION       = 0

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

    resstock_df = resstock_df[["bldg_id", "in.sqft..ft2", "in.weather_file_latitude",
                               "in.weather_file_longitude"]].copy()
    resstock_df = resstock_df.rename(columns={"in.sqft..ft2": "sqft", "in.weather_file_latitude": "latitude",
                                              "in.weather_file_longitude": "longitude"})
    resstock_df["bldg_id"] = pd.to_numeric(resstock_df["bldg_id"], errors="coerce").astype("Int64")
    resstock_df["sqm"] = resstock_df["sqft"] * FT2_TO_M2
    resstock_df = resstock_df[["bldg_id", "latitude", "longitude", "sqm"]].copy()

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

            # The inputs of k1 and k2 must be present and not entirely NaN;
            # otherwise the coefficients cannot be estimated and the building
            # is skipped.
            missing_inputs = [
                col for col in required_consumption_cols
                if col not in df_bldg.columns or df_bldg[col].isna().all()
            ]
            if missing_inputs:
                print(f"    Warning: Missing {missing_inputs} in consumption file "
                      f"for building {bldg_id}, skipping")
                continue

            # Skip buildings where every k3 input is missing or zero (e.g. vacant
            # homes): the k3 regressor would be identically zero.
            if all(col not in df_bldg.columns or (df_bldg[col].fillna(0) == 0).all()
                   for col in k3_input_cols):
                print(f"    Warning: Missing or all-zero {k3_input_cols} in consumption "
                      f"file for building {bldg_id}, skipping")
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
                solar_area_w = calculate_solar_radiation(
                    bdg_geom,
                    df_bldg["dni_wm2"],
                    df_bldg["dhi_wm2"],
                    sun_elevation,
                    sun_azimuth,
                )

                df_bldg["solar_radiation_w"] = solar_area_w

            except (FileNotFoundError, ET.ParseError, AttributeError, KeyError) as e:
                print(f"    Error: HPXML geometry failed for {bldg_id} ({e})")
                continue

            # Absent heating/cooling load columns are 0 (all-NaN ones are
            # filled with 0 in compute_regression_coefficients)
            for load_key in (ts_config["heating_load_key"], ts_config["cooling_load_key"]):
                if load_key not in df_bldg.columns:
                    df_bldg[load_key] = 0

            df_cols = df_bldg.columns

            has_wind         = WIND_COL     in df_cols
            has_humidity     = HUMIDITY_COL in df_cols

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
            weather_src_cols  = [c for c, f in [(DHI_COL, True), (DNI_COL, True), (WIND_COL, has_wind), (HUMIDITY_COL, has_humidity)] if f]
            internal_src_cols = [c for c, f in [(LIGHTING_COL, has_lighting), (EQUIPMENT_COL, has_equipment), (DHW_COL, has_dhw), (PEOPLE_COL, has_people)] if f]

            df_bldg = df_bldg[base_cols + weather_src_cols + internal_src_cols + ["solar_radiation_w"]].copy()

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
def _fit_nonneg(X_vals, y_vals):
    """Least squares with all coefficients >= 0.

    Returns (coef, active): active marks coefficients pinned at the k >= 0
    bound. 'trf' leaves ~1e-13..1e-44 residue at the bound, so those are
    snapped to an exact 0.0 before being used for anything else.
    """
    n = X_vals.shape[1]
    res = lsq_linear(X_vals, y_vals, bounds=(np.zeros(n), np.inf * np.ones(n)))
    active = (res.active_mask == -1)
    return np.where(active, 0.0, res.x), active


def compute_regression_coefficients(
    all_ts_dict,
    output_dir,
    feature_set="baseline",
    required_columns=None,
):
    """Fits the constrained thermal regression per building.

    For each building, fits T_in(t) - T_in(t-1) = k1*[T_out(t-1)-T_in(t-1)]
    + k2 * solar_radiation_w(t) + k3 * Q_net(t-1) via constrained least
    squares (all k >= 0), with Newey-West HAC standard errors, a joint HAC
    Wald test over all coefficients (f_stat / f_pval) and a per-coefficient
    p-value (NaN where the coefficient is pinned at the k >= 0 bound).

    Structurally-absent regressors (columns identically zero for a
    building) are excluded from the fit and reported as NaN.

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
        columns bldg_id, k1, k2, k3, mse, r2, nw_lags, se_k1, se_k2, se_k3,
        f_stat, f_pval, p_k1, p_k2, p_k3. Buildings with fewer than 2 valid
        observations, a missing required column, or zero kept features are
        skipped.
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

        coef_kept, active_kept = _fit_nonneg(X_vals, y_vals)

        # NaN (not 0) for structurally-absent regressors (e.g. a building
        # with no roof column): excluded from cross-building averages
        # instead of being counted as "measured effect of zero".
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

        # r2: R^2 on the temperature level T_in(t).
        ss_res = np.sum((T_in_actual.values - T_in_pred.values) ** 2)
        ss_tot = np.sum((T_in_actual.values - T_in_actual.mean()) ** 2)
        r2     = (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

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
        # Per-coefficient p-values (two-sided, normal approximation).
        # NaN for coefficients pinned at the k >= 0 bound (se/t/p are not
        # meaningful there) and for structurally-absent regressors.
        # Coefficient names follow the feature names (k1, k2, k3).
        # -------------------------------------------
        FEATURE_NAME_BY_INDEX = [_coef_column(c) for c in original_columns]

        with np.errstate(divide="ignore", invalid="ignore"):
            t_kept = np.where(se > 0, coef_kept / se, np.nan)
        p_kept = np.where(active_kept, np.nan, 2 * scipy_stats.norm.sf(np.abs(t_kept)))

        p_full = np.full(len(original_columns), np.nan)
        p_full[kept_idx] = p_kept

        row = {"bldg_id": bldg_id}
        for i, name in enumerate(FEATURE_NAME_BY_INDEX):
            row[name] = coefficients[i]
        row["mse"]     = mse
        row["r2"]      = r2
        row["nw_lags"] = n_lags
        for i, name in enumerate(FEATURE_NAME_BY_INDEX):
            row[f"se_{name}"] = se_full[i]
        row["f_stat"] = f_stat
        row["f_pval"] = f_pval
        for i, name in enumerate(FEATURE_NAME_BY_INDEX):
            row[f"p_{name}"] = p_full[i]

        results.append(row)

    return results


# ============================================================
# Helper: Save regression results as JSON
# ============================================================
def _save_results_json(results_df, out_dir, feature_name):
    """Saves the regression coefficients DataFrame as a JSON file.

    Structure:  { "<bldg_id>": { "k1": ..., "k2": ..., "k3": ..., "mse": ...,
                                  "r2": ..., ... }, ... }
    with the same columns as the CSV (bldg_id is the key).
    """
    out_json = out_dir / f"regression_coeff_{feature_name}.json"
    keep_cols = [c for c in results_df.columns if c != "bldg_id"]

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
    """Processes one batch of buildings (runs in a worker process).

    Builds the time series of the batch, fits every feature set and writes the
    batch results to a temporary parquet file in tmp_dir.

    Args:
        args: Tuple (batch_idx, batch_ids, input_dir, output_dir, ts_config,
            feature_sets, save_outputs, tmp_dir).

    Returns:
        Dict feature_set -> number of buildings fitted in the batch, or an
        error string "ERROR in batch <idx>: ..." if the batch failed.
    """
    (batch_idx, batch_ids, input_dir, output_dir,
     ts_config, feature_sets, save_outputs, tmp_dir) = args

    try:
        ts_dict = create_building_timeseries(
            bldg_ids=batch_ids,
            input_dir=input_dir,
            output_dir=output_dir,
            ts_config=ts_config,
            save_outputs=save_outputs,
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
    batch=False,
    batch_size=100,
    n_workers=24,
):
    """Runs the whole pipeline and saves the regression coefficients.

    For every feature set it writes a metadata JSON and then, for all the
    buildings, the CSV, parquet and JSON with the coefficients. In batch mode
    the buildings are split into batches processed in parallel by a pool of
    worker processes and merged at the end; otherwise everything runs in this
    process.

    Args:
        bldg_ids: Iterable of building ids.
        input_dir: Path to the "in" directory.
        output_dir: Path to the "out" directory.
        ts_config: Column names of the indoor temperature and the loads (see
            create_building_timeseries).
        feature_sets: Dict feature_set name -> {feature: columns} (see
            compute_regression_coefficients).
        save_outputs: If True, also saves each building time series as CSV.
        batch: Whether to process the buildings in parallel batches.
        batch_size: Buildings per batch (batch mode only).
        n_workers: Number of worker processes (batch mode only).
    """
    bldg_ids_list = list(bldg_ids)
    total = len(bldg_ids_list)

    for feature_name, feature_cols in feature_sets.items():
        out_dir = output_dir / "thermal_model" / feature_name
        out_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            "feature_set": feature_name,
            "features": list(feature_cols.keys()),
            "constraints": "All coefficients (k1, k2, k3) constrained to be non-negative (>= 0)",
            "indoor_temp_rounding": "none",
            "r2": "R^2 on the level of T_in(t)",
            "model_form": "T_in(t) = T_in(t-1) + k1*[T_out(t-1)-T_in(t-1)] + k2*solar_radiation_w(t) + k3*[Q_net(t-1)]",
            "solar_regressors": "solar_radiation_w [W] = sum over every sun-exposed surface (exterior walls adjacent to conditioned space, and roof faces) of area [m2] * irradiance [W/m2] on that surface (surface tilt/azimuth + sun position). HPXML wall areas are gross, so windows are included. No physical factors (absorptance, SHGC, U) are applied: k2 [degC/W] absorbs them, and the network is meant to learn them from the building attributes. Walls adjacent to other housing units, garages or attics are excluded. Per-orientation k2 and separate facade/roof k2 were dropped because they are not identifiable (shared diffuse term, nearly coplanar roof faces, I_facade vs I_roof_total corr 0.65-0.88).",
            "standard_errors": "Newey-West HAC, lag = int(4*(T/100)^(2/9)) (Newey & West 1994 rule)",
            "p_values": "Two-sided, normal approximation (large T)",
            "source": "out/consumption_files (all buildings with a consumption file)",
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
             ts_config, feature_sets, save_outputs, tmp_dir)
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
    """Plots the 3 buildings with the lowest R^2 of the saved regression.

    Rebuilds the prediction T_in(t-1) + sum(k * regressor) of each building
    from the saved coefficients and compares it with the real indoor
    temperature. Plots are shown and saved in
    out/thermal_model/<feature_set>/plots. It is not called by the main script.

    Args:
        all_ts_dict: Dict bldg_id -> time series (from create_building_timeseries).
        output_dir: Path to the "out" directory.
        feature_set: Name of the feature set whose coefficients CSV is read.
    """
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
    """Returns the ids of all the buildings that have a consumption file.

    Args:
        output_dir: Path to the "out" directory (with consumption_files/).

    Returns:
        List of integer building ids (from the "<bldg_id>-0.parquet" names).
    """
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

    use_batching = True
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
        "baseline_internal_gains": {
            "temp_diff_lag":               ["outdoor_temp_c", "indoor_temp_c"],

            "radiation":                   "solar_radiation_w",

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

    print(f"\n=== Found {len(bldg_ids)} unique building IDs in consumption_files ===")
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
        batch=use_batching,
        batch_size=batch_size,
        n_workers=n_workers,
    )

    t_elapsed = time.time() - t_start
    print(f"\nDone! Elapsed time: {int(t_elapsed//3600)}h {int((t_elapsed%3600)//60)}m {int(t_elapsed%60)}s\n")