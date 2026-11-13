"""Build a one-row-per-building table of attributes plus the thermal model k's.

Buildings: those present in out/consumption_files AND in the regression
coefficients CSV (some downloaded buildings were never used by
create_regression_coefficients.py because they are not in TX_upgrade0.parquet).

Attributes, all of them inputs of EnergyPlus-OpenStudio-HPXML:
  - read from in/TX_upgrade0.parquet: the building envelope attributes listed in
    study_attributes.ipynb, plus HVAC, thermostat setpoint, location and
    household attributes (see NUMERIC_ATTRIBUTES, EQUIVALENCE_TABLES,
    PARSED_ATTRIBUTES and TEXT_ATTRIBUTES), and
  - the construction attributes of the HPXML files, from
    out/features/hpxml_attributes.csv (run extract_hpxml_attributes.py first),
    with column names "hpxml.<name>", and
  - the climate descriptors of the weather file, from
    out/features/climate_attributes.csv (run extract_climate_attributes.py first),
    with column names "climate.<name>".
Attributes whose value maps to several variables through the ResStock
documentation tables are split into one column per variable (numeric variables
as numbers, nominal ones as text). Text values that hold a number ("75F",
"10+", "20% Conditioned") are parsed into numeric columns. Column names follow
"<attribute>.<variable>" for expanded attributes; attributes used as-is keep
their original name.

The last three columns are k1, k2 and k3 from
out/thermal_model/baseline_internal_gains/regression_coeff_baseline_internal_gains.csv.

Output: out/features/building_attributes.csv

Usage (from src/):
    python build_building_attributes.py
"""
from pathlib import Path
import re

import pandas as pd

root_dir = Path(__file__).resolve().parents[1]
consumption_files_dir = root_dir / "out" / "consumption_files"
metadata_file = root_dir / "in" / "TX_upgrade0.parquet"
coeff_file = (root_dir / "out" / "thermal_model" / "baseline_internal_gains"
              / "regression_coeff_baseline_internal_gains.csv")
hpxml_file = root_dir / "out" / "features" / "hpxml_attributes.csv"
climate_file = root_dir / "out" / "features" / "climate_attributes.csv"
output_file = root_dir / "out" / "features" / "building_attributes.csv"

# Thermal model coefficients, in the model
#   T_in(t) - T_in(t-1) = k1*[T_out(t-1) - T_in(t-1)] + k2*solar(t) + k3*Q_hvac(t-1)
# k3 is NaN for buildings without any heating/cooling load (that regressor is
# identically zero, so create_regression_coefficients.py drops it from the fit);
# those buildings are removed from the output.
K_COLUMNS = ["k1", "k2", "k3"]

# Attributes used as they are (already numeric): floor area, number of stories
# and ground thermal conductivity (Btu/hr-ft-F). Original column names are kept.
# The out.params.* columns (cost multipliers such as areas and HVAC sizes) are not
# used: the ResStock workflow computes them, they are not inputs of EnergyPlus.
# The exact areas come from the HPXML files instead (see hpxml_file).
NUMERIC_ATTRIBUTES = [
    "in.sqft..ft2",
    "in.geometry_stories",
    "in.ground_thermal_conductivity",
    # Weather file location (deg)
    "in.weather_file_latitude",
    "in.weather_file_longitude",
]

# Attributes kept as text (one column, original name): categorical variables of
# the HVAC system, the thermostat schedule, the location and the household.
# (in.heating/cooling_unavailable_period are not included: they are date ranges
# with hundreds of values, summarized by the *_unavailable_days columns.)
TEXT_ATTRIBUTES = [
    # HVAC
    "in.ceiling_fan",
    "in.duct_location",
    "in.heating_fuel",
    "in.hvac_cooling_efficiency",
    "in.hvac_cooling_type",
    "in.hvac_has_ducts",
    "in.hvac_has_shared_system",
    "in.hvac_has_zonal_electric_heating",
    "in.hvac_heating_efficiency",
    "in.hvac_heating_type",
    "in.hvac_heating_type_and_fuel",
    "in.hvac_shared_efficiencies",
    # Thermostat schedule
    "in.cooling_setpoint_has_offset",
    "in.cooling_setpoint_offset_period",
    "in.heating_setpoint_has_offset",
    "in.heating_setpoint_offset_period",
    # Location (the climate enters through climate_attributes.csv, not through the place)
    "in.county",
    "in.city",
    "in.ashrae_iecc_climate_zone_2004",
    "in.building_america_climate_zone",
    # Household
    "in.clothes_dryer",
    "in.clothes_washer",
    "in.cooking_range",
    "in.dishwasher",
    "in.lighting",
    "in.misc_extra_refrigerator",
    "in.misc_freezer",
    "in.misc_gas_fireplace",
    "in.misc_gas_grill",
    "in.misc_gas_lighting",
    "in.misc_hot_tub_spa",
    "in.misc_pool",
    "in.misc_pool_heater",
    "in.misc_pool_pump",
    "in.misc_well_pump",
    "in.refrigerator",
    "in.usage_level",
    "in.water_heater_efficiency",
    "in.water_heater_fuel",
    "in.water_heater_in_unit",
    "in.water_heater_location",
]

# Equivalence tables from the ResStock documentation (see study_attributes.ipynb).
# attribute -> (variable names, {option name: values of those variables}).
# Numbers are numeric variables; strings are nominal (categorical) variables.
# Each tuple has the values in the same order as the variable names.
# Options that exist in the documentation but not in the Texas data are kept
# so that the script keeps working if more buildings are added.
EQUIVALENCE_TABLES = {
    "in.insulation_ceiling": (
        ["ceiling_assembly_r", "ceiling_insulation_r"],
        {
            "None": (0, 0),
            "Uninsulated": (2.1, 0),
            "R-7": (8.7, 7),
            "R-13": (14.6, 13),
            "R-19": (20.6, 19),
            "R-30": (31.6, 30),
            "R-38": (39.6, 38),
            "R-49": (50.6, 49),
        },
    ),
    "in.insulation_floor": (
        ["floor_over_foundation_assembly_r", "floor_over_garage_assembly_r"],
        {
            "None": (0, 5.3),
            "Uninsulated": (5.3, 5.3),
            "Ceiling R-13": (17.8, 17.8),
            "Ceiling R-19": (22.6, 22.6),
            "Ceiling R-30": (30.3, 30.3),
        },
    ),
    "in.insulation_foundation_wall": (
        ["foundation_wall_type", "foundation_wall_insulation_r",
         "foundation_wall_insulation_distance_to_bottom"],
        {
            "None": ("solid concrete", 0, "0"),
            "Uninsulated": ("solid concrete", 0, "0"),
            "Wall R-5, Exterior": ("solid concrete", 5, "auto"),
            "Wall R-10, Exterior": ("solid concrete", 10, "auto"),
            "Wall R-15, Exterior": ("solid concrete", 15, "auto"),
        },
    ),
    "in.insulation_rim_joist": (
        ["rim_joist_continuous_exterior_r"],
        {
            "None": (0,),
            "Uninsulated": (0,),
            "R-5, Exterior": (5,),
            "R-10, Exterior": (10,),
            "R-15, Exterior": (15,),
        },
    ),
    "in.insulation_roof": (
        ["roof_assembly_r"],
        {
            "Unfinished, Uninsulated": (2.3,),
            "Finished, Uninsulated": (3.7,),
            "Finished, R-7": (10.2,),
            "Finished, R-13": (14.3,),
            "Finished, R-19": (21.2,),
            "Finished, R-30": (29.7,),
            "Finished, R-38": (36.5,),
            "Finished, R-49": (47.0,),
        },
    ),
    "in.insulation_slab": (
        ["slab_perimeter_insulation_r", "slab_perimeter_depth",
         "slab_under_insulation_r", "slab_under_insulation_width"],
        {
            "None": (0, 0, 0, 0),
            "Uninsulated": (0, 0, 0, 0),
            "2ft R5 Under, Horizontal": (0, 0, 5, 2),
            "2ft R10 Under, Horizontal": (0, 0, 10, 2),
            "4ft R5 Under, Horizontal": (0, 0, 5, 4),
            "2ft R5 Perimeter, Vertical": (5, 2, 0, 0),
            "2ft R10 Perimeter, Vertical": (10, 2, 0, 0),
            "R10 Whole Slab, Horizontal": (0, 0, 10, 999),
        },
    ),
    "in.insulation_wall": (
        ["wall_type", "wall_assembly_r"],
        {
            "Wood Stud, Uninsulated": ("WoodStud", 3.4),
            "Wood Stud, R-7": ("WoodStud", 8.7),
            "Wood Stud, R-11": ("WoodStud", 10.3),
            "Wood Stud, R-15": ("WoodStud", 12.1),
            "Wood Stud, R-19": ("WoodStud", 15.4),
            "CMU, 6-in Hollow, Uninsulated": ("ConcreteMasonryUnit", 4),
            "CMU, 6-in Hollow, R-7": ("ConcreteMasonryUnit", 9.4),
            "CMU, 6-in Hollow, R-11": ("ConcreteMasonryUnit", 12.4),
            "CMU, 6-in Hollow, R-15": ("ConcreteMasonryUnit", 15),
            "CMU, 6-in Hollow, R-19": ("ConcreteMasonryUnit", 17.4),
            "Brick, 12-in, 3-wythe, Uninsulated": ("StructuralBrick", 4.9),
            "Brick, 12-in, 3-wythe, R-7": ("StructuralBrick", 10.3),
            "Brick, 12-in, 3-wythe, R-11": ("StructuralBrick", 13.3),
            "Brick, 12-in, 3-wythe, R-15": ("StructuralBrick", 15.9),
            "Brick, 12-in, 3-wythe, R-19": ("StructuralBrick", 18.3),
        },
    ),
    "in.interior_shading": (
        ["window_interior_shading_winter", "window_interior_shading_summer"],
        {
            "Summer = 0.7, Winter = 0.85": (0.85, 0.7),
        },
    ),
    "in.orientation": (
        ["geometry_unit_orientation"],
        {
            "North": (0,),
            "Northeast": (45,),
            "East": (90,),
            "Southeast": (135,),
            "South": (180,),
            "Southwest": (225,),
            "West": (270,),
            "Northwest": (315,),
        },
    ),
    "in.radiant_barrier": (
        ["radiant_barrier_attic_location", "radiant_barrier_grade"],
        {
            "None": ("none", 1),
            "Yes": ("attic roof only", 1),
            "No": ("none", 1),
        },
    ),
    "in.roof_material": (
        ["roof_material_type", "roof_color"],
        {
            "Asphalt Shingles, Medium": ("asphalt or fiberglass shingles", "medium"),
            "Composition Shingles": ("asphalt or fiberglass shingles", "medium"),
            "Metal, Dark": ("metal surfacing", "dark"),
            "Slate": ("slate or tile shingles", "medium"),
            "Tile, Clay or Ceramic": ("slate or tile shingles", "medium"),
            "Tile, Concrete": ("slate or tile shingles", "medium"),
            "Wood Shingles": ("wood shingles or shakes", "medium"),
        },
    ),
    "in.windows": (
        ["window_ufactor", "window_shgc"],
        {
            "Single, Clear, Metal": (1.16, 0.76),
            "Single, Clear, Metal, Exterior Clear Storm": (0.67, 0.56),
            "Single, Clear, Non-metal": (0.84, 0.63),
            "Single, Clear, Non-metal, Exterior Clear Storm": (0.47, 0.54),
            "Double, Clear, Metal, Air": (0.76, 0.67),
            "Double, Clear, Metal, Air, Exterior Clear Storm": (0.55, 0.51),
            "Double, Clear, Non-metal, Air": (0.49, 0.56),
            "Double, Clear, Non-metal, Air, Exterior Clear Storm": (0.34, 0.49),
            "Double, Low-E, Non-metal, Air, M-Gain": (0.38, 0.44),
            "Triple, Low-E, Non-metal, Air, L-Gain": (0.29, 0.26),
        },
    ),
    "in.geometry_attic_type": (
        ["geometry_attic_type"],
        {
            "Finished Attic or Cathedral Ceilings": ("ConditionedAttic",),
            "None": ("FlatRoof",),
            "Unvented Attic": ("UnventedAttic",),
            "Vented Attic": ("VentedAttic",),
        },
    ),
    "in.geometry_foundation_type": (
        ["geometry_foundation_type", "geometry_foundation_height",
         "geometry_foundation_height_above_grade", "geometry_rim_joist_height"],
        {
            "Ambient": ("Ambient", 4, 4, 0),
            "Heated Basement": ("ConditionedBasement", 8, 1, 9.25),
            "Slab": ("SlabOnGrade", 0, 0, 0),
            "Unheated Basement": ("UnconditionedBasement", 8, 1, 9.25),
            "Unvented Crawlspace": ("UnventedCrawlspace", 4, 1, 9.25),
            "Vented Crawlspace": ("VentedCrawlspace", 4, 1, 9.25),
        },
    ),
    "in.geometry_wall_exterior_finish": (
        ["wall_siding_type", "wall_color", "exterior_finish_r"],
        {
            "Aluminum, Light": ("aluminum siding", "light", 0.6),
            "Brick, Light": ("brick veneer", "light", 0.7),
            "Brick, Medium/Dark": ("brick veneer", "medium dark", 0.7),
            "Fiber-Cement, Light": ("fiber cement siding", "light", 0.2),
            "None": ("none", "medium", 0),
            "Shingle, Asbestos, Medium": ("asbestos siding", "medium", 0.6),
            "Shingle, Composition, Medium": ("composite shingle siding", "medium", 0.6),
            "Stucco, Light": ("stucco", "light", 0.2),
            "Stucco, Medium/Dark": ("stucco", "medium dark", 0.2),
            "Vinyl, Light": ("vinyl siding", "light", 0.6),
            "Wood, Medium/Dark": ("wood siding", "medium dark", 1.4),
        },
    ),
    "in.geometry_building_type_recs": (
        ["geometry_unit_type", "geometry_unit_aspect_ratio"],
        {
            "Mobile Home": ("manufactured home", 1.8),
            "Multi-Family with 2 - 4 Units": ("apartment unit", 0.5556),
            "Multi-Family with 5+ Units": ("apartment unit", 0.5556),
            "Single-Family Attached": ("single-family attached", 0.5556),
            "Single-Family Detached": ("single-family detached", 1.8),
        },
    ),
}


def parse_infiltration(value):
    """'3 ACH50' -> [3.0] (air changes per hour at 50 Pa)."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?) ACH50", value)
    if match is None:
        raise ValueError(f"Unexpected in.infiltration value: {value!r}")
    return [float(match.group(1))]


def parse_window_areas(value):
    """'F12 B12 L12 R12' -> [0.12, 0.12, 0.12, 0.12] (front, back, left, right WWR)."""
    match = re.fullmatch(r"F(\d+) B(\d+) L(\d+) R(\d+)", value)
    if match is None:
        raise ValueError(f"Unexpected in.window_areas value: {value!r}")
    return [int(g) / 100 for g in match.groups()]


def parse_neighbors(value):
    """'Left/Right at 15ft' -> [15, 15]; '7' -> [7, 7]; 'None' -> [0, 0] (ft)."""
    if value == "None":
        return [0.0, 0.0]
    if value == "Left/Right at 15ft":
        return [15.0, 15.0]
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return [float(value)] * 2
    raise ValueError(f"Unexpected in.neighbors value: {value!r}")


def parse_number(value):
    """First number found in a text value; 'None' -> 0.

    '75F' -> [75.0], '12F' -> [12.0], '10+' -> [10.0], '100% Usage' -> [100.0],
    '20% Conditioned' -> [20.0], '104%' -> [104.0], '3' -> [3.0].
    """
    if value == "None":
        return [0.0]
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    if match is None:
        raise ValueError(f"No number found in value: {value!r}")
    return [float(match.group())]


UNAVAILABLE_DAYS = {
    "Never": 0, "1 day": 1, "3 days": 3, "1 week": 7, "2 weeks": 14,
    "1 month": 30, "3 months": 90, "Year round": 365,
}


def parse_unavailable_days(value):
    """'1 week' -> [7.0]: days per year the HVAC is unavailable (Never -> 0)."""
    if value not in UNAVAILABLE_DAYS:
        raise ValueError(f"Unexpected unavailable days value: {value!r}")
    return [float(UNAVAILABLE_DAYS[value])]


def parse_vintage(value):
    """'1980s' -> [1980.0]; '<1940' -> [1930.0] (decade of construction)."""
    match = re.fullmatch(r"(<)?(\d{4})s?", value)
    if match is None:
        raise ValueError(f"Unexpected in.vintage value: {value!r}")
    year = float(match.group(2))
    return [year - 10 if match.group(1) else year]


def parse_duct(value):
    """'30% Leakage to Outside, R-8' -> [30.0, 8.0]; 'None' -> [0, 0].

    Returns [leakage to outside (%), duct insulation R-value]; 'Uninsulated'
    is R-0. Buildings without ducts ('None') get zeros (see in.hvac_has_ducts).
    """
    if value == "None":
        return [0.0, 0.0]
    match = re.fullmatch(r"(\d+)% Leakage to Outside, (?:Uninsulated|R-(\d+))", value)
    if match is None:
        raise ValueError(f"Unexpected in.duct_leakage_and_insulation value: {value!r}")
    return [float(match.group(1)), float(match.group(2) or 0)]


# attribute -> (variable names, parsing function)
PARSED_ATTRIBUTES = {
    "in.infiltration": (["infiltration_ach50"], parse_infiltration),
    "in.window_areas": (
        ["window_front_wwr", "window_back_wwr", "window_left_wwr", "window_right_wwr"],
        parse_window_areas,
    ),
    "in.neighbors": (["neighbor_left_distance", "neighbor_right_distance"], parse_neighbors),
    # Thermostat: setpoints and offsets in F, unavailable days per year
    "in.cooling_setpoint": (["cooling_setpoint_f"], parse_number),
    "in.heating_setpoint": (["heating_setpoint_f"], parse_number),
    "in.cooling_setpoint_offset_magnitude": (["cooling_setpoint_offset_f"], parse_number),
    "in.heating_setpoint_offset_magnitude": (["heating_setpoint_offset_f"], parse_number),
    "in.cooling_unavailable_days": (["cooling_unavailable_days"], parse_unavailable_days),
    "in.heating_unavailable_days": (["heating_unavailable_days"], parse_unavailable_days),
    # HVAC
    "in.duct_leakage_and_insulation": (["duct_leakage_pct", "duct_insulation_r"], parse_duct),
    "in.hvac_cooling_partial_space_conditioning": (["cooling_conditioned_pct"], parse_number),
    # Household
    "in.bedrooms": (["bedrooms"], parse_number),
    "in.occupants": (["occupants"], parse_number),
    "in.vintage": (["vintage_decade"], parse_vintage),
    "in.clothes_dryer_usage_level": (["clothes_dryer_usage_pct"], parse_number),
    "in.clothes_washer_usage_level": (["clothes_washer_usage_pct"], parse_number),
    "in.cooking_range_usage_level": (["cooking_range_usage_pct"], parse_number),
    "in.dishwasher_usage_level": (["dishwasher_usage_pct"], parse_number),
    "in.refrigerator_usage_level": (["refrigerator_usage_pct"], parse_number),
    "in.plug_loads": (["plug_loads_pct"], parse_number),
    "in.plug_load_diversity": (["plug_load_diversity_pct"], parse_number),
}


def expand_table_attribute(series, variables, table, attribute):
    """Expands an attribute into one column per variable using its table.

    Args:
        series: Option names of the attribute, indexed by bldg_id.
        variables: Variable names, in the same order as the table values.
        table: Mapping option name -> tuple of variable values.
        attribute: Original attribute name, used as column prefix.

    Returns:
        DataFrame with one column "<attribute>.<variable>" per variable.

    Raises:
        ValueError: If an option is missing from the table.
    """
    unknown = sorted(set(series.unique()) - set(table))
    if unknown:
        raise ValueError(f"{attribute}: options missing from the table: {unknown}")
    rows = series.map(table)
    return pd.DataFrame(rows.tolist(), index=series.index,
                        columns=[f"{attribute}.{v}" for v in variables])


def expand_parsed_attribute(series, variables, parser, attribute):
    """Expands an attribute that has no table but a parseable value.

    Each distinct value is parsed once (not once per building) and then mapped.

    Args:
        series: Raw string values of the attribute, indexed by bldg_id.
        variables: Variable names, in the same order as the parser output.
        parser: Function mapping a raw value to a list of numbers.
        attribute: Original attribute name, used as column prefix.

    Returns:
        DataFrame with one column "<attribute>.<variable>" per variable.
    """
    parsed = {value: parser(value) for value in series.unique()}
    rows = series.map(parsed)
    return pd.DataFrame(rows.tolist(), index=series.index,
                        columns=[f"{attribute}.{v}" for v in variables])


def main():
    """Builds out/features/building_attributes.csv (attributes + k1, k2, k3 per building)."""
    # Buildings downloaded (consumption files are named "<bldg_id>-0.parquet")
    bldg_ids = {int(f.name.removesuffix("-0.parquet"))
                for f in consumption_files_dir.glob("*-0.parquet")}
    print(f"Consumption files found: {len(bldg_ids)}")

    # k's; keep only buildings that were actually used in the regression
    coeffs = pd.read_csv(coeff_file, usecols=["bldg_id"] + K_COLUMNS)
    coeffs = coeffs[coeffs["bldg_id"].isin(bldg_ids)]
    print(f"Buildings in both consumption_files and the coefficients CSV: {len(coeffs)}")

    # Drop buildings with a NaN k (k3 is NaN when the building has no HVAC load,
    # so the regressor is all zeros and is excluded from the fit)
    has_nan_k = coeffs[K_COLUMNS].isna().any(axis=1)
    if has_nan_k.any():
        print(f"Dropping {int(has_nan_k.sum())} buildings with NaN k: "
              f"{coeffs.loc[has_nan_k, 'bldg_id'].tolist()}")
        coeffs = coeffs[~has_nan_k]

    # Attributes, only for the selected buildings
    attributes = (NUMERIC_ATTRIBUTES + list(EQUIVALENCE_TABLES) + list(PARSED_ATTRIBUTES)
                  + TEXT_ATTRIBUTES)
    metadata = pd.read_parquet(metadata_file, engine="fastparquet",
                               columns=["bldg_id"] + attributes)
    metadata = metadata[metadata["bldg_id"].isin(coeffs["bldg_id"])].set_index("bldg_id")
    if metadata.index.has_duplicates:
        raise ValueError("Duplicated bldg_id in TX_upgrade0.parquet")
    missing = set(coeffs["bldg_id"]) - set(metadata.index)
    if missing:
        raise ValueError(f"{len(missing)} buildings with coefficients are not in TX_upgrade0.parquet")

    # Build the attribute columns (numeric, tables, parsed, text)
    parts = {}
    for attribute in attributes:
        series = metadata[attribute]
        if attribute in NUMERIC_ATTRIBUTES:
            parts[attribute] = series.astype(float).to_frame()
        elif attribute in EQUIVALENCE_TABLES:
            variables, table = EQUIVALENCE_TABLES[attribute]
            parts[attribute] = expand_table_attribute(series, variables, table, attribute)
        elif attribute in TEXT_ATTRIBUTES:
            parts[attribute] = series.astype(str).to_frame()
        else:
            variables, parser = PARSED_ATTRIBUTES[attribute]
            parts[attribute] = expand_parsed_attribute(series, variables, parser, attribute)
    df_attributes = pd.concat(parts.values(), axis=1)

    # Attributes made by the extraction scripts: construction attributes of the HPXML
    # files and climate descriptors of the weather file.
    # keep_default_na=False: text values such as "none" are real categories.
    for extra_file, script in ((hpxml_file, "extract_hpxml_attributes.py"),
                               (climate_file, "extract_climate_attributes.py")):
        if not extra_file.exists():
            raise FileNotFoundError(f"{extra_file} not found; run {script} first")
        extra = pd.read_csv(extra_file, index_col="bldg_id", keep_default_na=False, na_values=[""])
        missing_extra = set(df_attributes.index) - set(extra.index)
        if missing_extra:
            raise ValueError(f"{len(missing_extra)} buildings are missing in {extra_file}")
        n_before = df_attributes.shape[1]
        df_attributes = df_attributes.join(extra)
        print(f"Added {df_attributes.shape[1] - n_before} attributes from {extra_file.name} "
              f"(total {df_attributes.shape[1]})")

    # Attributes first, k1-k3 as the last three columns
    result = df_attributes.join(coeffs.set_index("bldg_id")[K_COLUMNS]).sort_index()
    result.index.name = "bldg_id"

    if df_attributes.isna().any().any():
        nan_cols = df_attributes.columns[df_attributes.isna().any()].tolist()
        raise ValueError(f"NaN values found in attributes: {nan_cols}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_file)
    print(f"Saved {result.shape[0]} buildings x {result.shape[1]} columns to {output_file}")


if __name__ == "__main__":
    main()
