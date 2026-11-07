"""Build a one-row-per-building table of attributes plus the thermal model k's.

Buildings: those present in out/consumption_files AND in the regression
coefficients CSV (some downloaded buildings were never used by
create_regression_coefficients.py because they are not in TX_upgrade0.parquet).

Attributes: the 34 attributes listed in study_attributes.ipynb, read from
in/TX_upgrade0.parquet. Attributes whose value maps to several variables through
the ResStock documentation tables are split into one column per variable
(numeric variables as numbers, nominal ones as text). Column names follow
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
output_file = root_dir / "out" / "features" / "building_attributes.csv"

# Thermal model coefficients, in the model
#   T_in(t) - T_in(t-1) = k1*[T_out(t-1) - T_in(t-1)] + k2*solar(t) + k3*Q_hvac(t-1)
# k3 is NaN for buildings without any heating/cooling load (that regressor is
# identically zero, so create_regression_coefficients.py drops it from the fit);
# those buildings are removed from the output.
K_COLUMNS = ["k1", "k2", "k3"]

# Attributes used as they are (already numeric): the cost multipliers
# (out.params.*, areas in ft2 and lengths in ft), floor area, number of stories
# and ground thermal conductivity (Btu/hr-ft-F). Original column names are kept.
NUMERIC_ATTRIBUTES = [
    "in.sqft..ft2",
    "out.params.door_area..ft2",
    "out.params.duct_unconditioned_surface_area..ft2",
    "out.params.floor_area_attic..ft2",
    "out.params.floor_area_foundation..ft2",
    "out.params.floor_area_lighting..ft2",
    "out.params.rim_joist_area_above_grade_exterior..ft2",
    "out.params.roof_area..ft2",
    "out.params.slab_perimeter_exposed_conditioned..ft",
    "out.params.wall_area_above_grade_conditioned..ft2",
    "out.params.wall_area_above_grade_exterior..ft2",
    "out.params.wall_area_below_grade..ft2",
    "out.params.window_area..ft2",
    "in.geometry_stories",
    "in.ground_thermal_conductivity",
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


# attribute -> (variable names, parsing function)
PARSED_ATTRIBUTES = {
    "in.infiltration": (["infiltration_ach50"], parse_infiltration),
    "in.window_areas": (
        ["window_front_wwr", "window_back_wwr", "window_left_wwr", "window_right_wwr"],
        parse_window_areas,
    ),
    "in.neighbors": (["neighbor_left_distance", "neighbor_right_distance"], parse_neighbors),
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
    attributes = (NUMERIC_ATTRIBUTES + list(EQUIVALENCE_TABLES) + list(PARSED_ATTRIBUTES))
    metadata = pd.read_parquet(metadata_file, engine="fastparquet",
                               columns=["bldg_id"] + attributes)
    metadata = metadata[metadata["bldg_id"].isin(coeffs["bldg_id"])].set_index("bldg_id")
    if metadata.index.has_duplicates:
        raise ValueError("Duplicated bldg_id in TX_upgrade0.parquet")
    missing = set(coeffs["bldg_id"]) - set(metadata.index)
    if missing:
        raise ValueError(f"{len(missing)} buildings with coefficients are not in TX_upgrade0.parquet")

    # Build the attribute columns in the order of the notebook list
    parts = {}
    for attribute in attributes:
        series = metadata[attribute]
        if attribute in NUMERIC_ATTRIBUTES:
            parts[attribute] = series.astype(float).to_frame()
        elif attribute in EQUIVALENCE_TABLES:
            variables, table = EQUIVALENCE_TABLES[attribute]
            parts[attribute] = expand_table_attribute(series, variables, table, attribute)
        else:
            variables, parser = PARSED_ATTRIBUTES[attribute]
            parts[attribute] = expand_parsed_attribute(series, variables, parser, attribute)
    df_attributes = pd.concat(parts.values(), axis=1)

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
