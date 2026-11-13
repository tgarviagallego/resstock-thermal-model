"""Construction attributes taken from the HPXML files (the EnergyPlus inputs).

For every building in in/hpxml/bldg<id:07d>-up00/home.xml this script computes a
fixed set of numeric columns, so that every building has every column. HPXML
elements that a building does not have (e.g. no roof, no foundation walls) give
an area of 0 (and 0 for the properties weighted by that area).

Only construction attributes are extracted (geometry, areas, U/R values,
absorptance, SHGC, shading, infiltration). Nothing comes from simulation
outputs, HVAC sizing, occupancy or schedules. Areas are in ft2, lengths in ft,
R-values in h*ft2*F/Btu, U-factors in Btu/h*ft2*F, UA in Btu/h*F. Orientation
sectors are the eight compass directions of the surface azimuth.

Output: out/features/hpxml_attributes.csv (index bldg_id, columns "hpxml.<name>").
build_building_attributes.py merges it into the attributes table.

Usage (from src/):
    python extract_hpxml_attributes.py
"""
import concurrent.futures
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

root_dir = Path(__file__).resolve().parents[1]
hpxml_dir = root_dir / "in" / "hpxml"
output_file = root_dir / "out" / "features" / "hpxml_attributes.csv"

NS = {"h": "http://hpxmlonline.com/2023/09"}
SECTORS = ["n", "ne", "e", "se", "s", "sw", "w", "nw"]


def sector(azimuth):
    """Compass sector (one of SECTORS) of an azimuth in degrees."""
    return SECTORS[int(round(azimuth / 45.0)) % 8]


def text(element, path, default=None):
    """Text of a child element, or default if it does not exist."""
    child = element.find(path, NS)
    return default if child is None or child.text is None else child.text


def number(element, path, default=0.0):
    """Numeric value of a child element, or default if it does not exist."""
    value = text(element, path)
    return default if value is None else float(value)


def weighted(values_areas):
    """Area-weighted mean of a list of (value, area); 0 when there is no area."""
    total = sum(a for _, a in values_areas)
    return sum(v * a for v, a in values_areas) / total if total > 0 else 0.0


def add_by_sector(features, prefix, items):
    """Adds <prefix>_<sector> columns with the sum of the areas of each sector.

    Args:
        features: Dict that receives the columns.
        prefix: Column prefix.
        items: List of (azimuth, value); the value is summed per sector.
    """
    for s in SECTORS:
        features[f"{prefix}_{s}"] = 0.0
    for azimuth, value in items:
        features[f"{prefix}_{sector(azimuth)}"] += value


def insulation_r(element):
    """R-value of a surface: the assembly effective R, or 0 if not given."""
    return number(element, "h:Insulation/h:AssemblyEffectiveRValue", 0.0)


def extract_building(path):
    """Computes the HPXML attributes of one building.

    Args:
        path: Path to the home.xml file.

    Returns:
        Dict column name -> value (all columns prefixed with "hpxml.").
    """
    root = ET.parse(path).getroot()
    f = {}

    # ---- Building and site -------------------------------------------------
    construction = root.find(".//h:BuildingConstruction", NS)
    f["volume_ft3"] = number(construction, "h:ConditionedBuildingVolume")
    f["ceiling_height_ft"] = number(construction, "h:AverageCeilingHeight")
    f["bathrooms"] = number(construction, "h:NumberofBathrooms")
    f["conditioned_floors"] = number(construction, "h:NumberofConditionedFloors")
    f["conditioned_floors_above_grade"] = number(construction, "h:NumberofConditionedFloorsAboveGrade")
    f["unit_height_above_grade_ft"] = number(construction, "h:UnitHeightAboveGrade")
    f["units_in_building"] = number(construction, "h:NumberofUnitsInBuilding", 1.0)
    f["year_built"] = number(construction, "h:YearBuilt")
    site = root.find(".//h:BuildingSummary/h:Site", NS)
    f["front_azimuth_deg"] = number(site, "h:AzimuthOfFrontOfHome")
    f["soil_conductivity"] = number(site, "h:Soil/h:Conductivity")
    f["soil_diffusivity"] = number(site, "h:Soil/h:extension/h:Diffusivity")
    f["surroundings"] = text(site, "h:Surroundings", "none")
    f["vertical_surroundings"] = text(site, "h:VerticalSurroundings", "none")

    # ---- Air infiltration (ACH at 50 Pa) ----------------------------------
    leak = root.find(".//h:AirInfiltrationMeasurement", NS)
    f["infiltration_ach50"] = number(leak, "h:BuildingAirLeakage/h:AirLeakage")
    f["infiltration_volume_ft3"] = number(leak, "h:InfiltrationVolume")
    f["infiltration_aext"] = number(leak, "h:extension/h:Aext", 1.0)

    # ---- Walls -------------------------------------------------------------
    ext_walls, garage_walls, shared_walls = [], [], []
    for wall in root.findall(".//h:Wall", NS):
        if text(wall, "h:InteriorAdjacentTo") != "conditioned space":
            continue
        area, r = number(wall, "h:Area"), insulation_r(wall)
        record = {
            "area": area, "r": r, "az": number(wall, "h:Azimuth"),
            "abs": number(wall, "h:SolarAbsorptance"),
            "type": wall.find("h:WallType", NS)[0].tag.split("}")[-1],
        }
        outside = text(wall, "h:ExteriorAdjacentTo")
        if outside == "outside":
            ext_walls.append(record)
        elif outside == "garage":
            garage_walls.append(record)
        elif outside == "other housing unit":
            shared_walls.append(record)
    ext_area = sum(w["area"] for w in ext_walls)
    f["wall_ext_area_ft2"] = ext_area
    f["wall_ext_ua"] = sum(w["area"] / w["r"] for w in ext_walls if w["r"] > 0)
    f["wall_ext_r"] = weighted([(w["r"], w["area"]) for w in ext_walls])
    f["wall_ext_absorptance"] = weighted([(w["abs"], w["area"]) for w in ext_walls])
    for wall_type in ("WoodStud", "ConcreteMasonryUnit", "StructuralBrick"):
        f[f"wall_ext_frac_{wall_type}"] = (
            sum(w["area"] for w in ext_walls if w["type"] == wall_type) / ext_area
            if ext_area > 0 else 0.0)
    add_by_sector(f, "wall_ext_area", [(w["az"], w["area"]) for w in ext_walls])
    f["wall_garage_area_ft2"] = sum(w["area"] for w in garage_walls)
    f["wall_garage_ua"] = sum(w["area"] / w["r"] for w in garage_walls if w["r"] > 0)
    f["wall_shared_area_ft2"] = sum(w["area"] for w in shared_walls)

    # ---- Windows -----------------------------------------------------------
    windows = []
    for window in root.findall(".//h:Window", NS):
        windows.append({
            "area": number(window, "h:Area"), "az": number(window, "h:Azimuth"),
            "u": number(window, "h:UFactor"), "shgc": number(window, "h:SHGC"),
            "int_summer": number(window, "h:InteriorShading/h:SummerShadingCoefficient", 1.0),
            "int_winter": number(window, "h:InteriorShading/h:WinterShadingCoefficient", 1.0),
            "ext_summer": number(window, "h:ExteriorShading/h:SummerShadingCoefficient", 1.0),
            "oh_depth": number(window, "h:Overhangs/h:Depth"),
            "oh_top": number(window, "h:Overhangs/h:DistanceToTopOfWindow"),
            "oh_bottom": number(window, "h:Overhangs/h:DistanceToBottomOfWindow"),
            "operable": number(window, "h:FractionOperable"),
        })
    f["window_area_ft2"] = sum(w["area"] for w in windows)
    f["window_count"] = float(len(windows))
    f["window_ua"] = sum(w["area"] * w["u"] for w in windows)
    f["window_u"] = weighted([(w["u"], w["area"]) for w in windows])
    f["window_shgc"] = weighted([(w["shgc"], w["area"]) for w in windows])
    f["window_shgc_area_ft2"] = sum(w["area"] * w["shgc"] for w in windows)
    f["window_interior_shading_summer"] = weighted([(w["int_summer"], w["area"]) for w in windows])
    f["window_interior_shading_winter"] = weighted([(w["int_winter"], w["area"]) for w in windows])
    f["window_exterior_shading_summer"] = weighted([(w["ext_summer"], w["area"]) for w in windows])
    f["window_overhang_depth_ft"] = weighted([(w["oh_depth"], w["area"]) for w in windows])
    f["window_overhang_dist_top_ft"] = weighted([(w["oh_top"], w["area"]) for w in windows])
    f["window_overhang_dist_bottom_ft"] = weighted([(w["oh_bottom"], w["area"]) for w in windows])
    f["window_fraction_operable"] = weighted([(w["operable"], w["area"]) for w in windows])
    add_by_sector(f, "window_area", [(w["az"], w["area"]) for w in windows])
    add_by_sector(f, "window_shgc_area", [(w["az"], w["area"] * w["shgc"]) for w in windows])
    f["window_to_ext_wall_ratio"] = f["window_area_ft2"] / ext_area if ext_area > 0 else 0.0

    # ---- Doors -------------------------------------------------------------
    doors = [(number(d, "h:Area"), number(d, "h:RValue")) for d in root.findall(".//h:Door", NS)]
    f["door_area_ft2"] = sum(a for a, _ in doors)
    f["door_ua"] = sum(a / r for a, r in doors if r > 0)

    # ---- Roofs -------------------------------------------------------------
    roofs = []
    for roof in root.findall(".//h:Roof", NS):
        pitch = number(roof, "h:Pitch")
        roofs.append({
            "area": number(roof, "h:Area"), "r": insulation_r(roof),
            "tilt": math.degrees(math.atan(pitch / 12.0)),
            "az": number(roof, "h:Azimuth", 0.0), "has_az": roof.find("h:Azimuth", NS) is not None,
            "abs": number(roof, "h:SolarAbsorptance"), "emit": number(roof, "h:Emittance"),
            "under": text(roof, "h:InteriorAdjacentTo"),
        })
    roof_area = sum(r["area"] for r in roofs)
    f["roof_area_ft2"] = roof_area
    f["roof_ua"] = sum(r["area"] / r["r"] for r in roofs if r["r"] > 0)
    f["roof_r"] = weighted([(r["r"], r["area"]) for r in roofs])
    f["roof_tilt_deg"] = weighted([(r["tilt"], r["area"]) for r in roofs])
    f["roof_absorptance"] = weighted([(r["abs"], r["area"]) for r in roofs])
    f["roof_emittance"] = weighted([(r["emit"], r["area"]) for r in roofs])
    f["roof_area_flat_ft2"] = sum(r["area"] for r in roofs if r["tilt"] == 0)
    f["roof_area_over_conditioned_ft2"] = sum(r["area"] for r in roofs if r["under"] == "conditioned space")
    add_by_sector(f, "roof_area", [(r["az"], r["area"]) for r in roofs if r["tilt"] > 0 and r["has_az"]])

    # ---- Floors (by what is on the other side) ----------------------------
    floor_groups = {"attic": [], "foundation": [], "garage": [], "other_unit": [], "outside": []}
    for floor in root.findall(".//h:Floor", NS):
        if text(floor, "h:InteriorAdjacentTo") != "conditioned space":
            continue
        other = text(floor, "h:ExteriorAdjacentTo")
        if other.startswith("attic"):
            group = "attic"
        elif other.startswith(("crawlspace", "basement")):
            group = "foundation"
        elif other == "garage":
            group = "garage"
        elif other == "other housing unit":
            group = "other_unit"
        elif other == "outside":
            group = "outside"
        else:
            continue
        floor_groups[group].append((number(floor, "h:Area"), insulation_r(floor)))
    for group, items in floor_groups.items():
        f[f"floor_{group}_area_ft2"] = sum(a for a, _ in items)
        f[f"floor_{group}_ua"] = sum(a / r for a, r in items if r > 0)

    # ---- Slabs, foundation walls, rim joists ------------------------------
    slabs = [s for s in root.findall(".//h:Slab", NS) if text(s, "h:InteriorAdjacentTo") == "conditioned space"]
    f["slab_area_ft2"] = sum(number(s, "h:Area") for s in slabs)
    f["slab_exposed_perimeter_ft"] = sum(number(s, "h:ExposedPerimeter") for s in slabs)
    f["slab_perimeter_ins_r"] = sum(number(s, "h:PerimeterInsulation/h:Layer/h:NominalRValue") for s in slabs)
    f["slab_under_ins_r"] = sum(number(s, "h:UnderSlabInsulation/h:Layer/h:NominalRValue") for s in slabs)
    f["slab_carpet_fraction"] = weighted([(number(s, "h:extension/h:CarpetFraction"), number(s, "h:Area")) for s in slabs])

    fwalls = root.findall(".//h:FoundationWall", NS)
    f["foundation_wall_area_ft2"] = sum(number(w, "h:Area") for w in fwalls)
    f["foundation_wall_height_ft"] = weighted([(number(w, "h:Height"), number(w, "h:Area")) for w in fwalls])
    f["foundation_wall_depth_below_grade_ft"] = weighted(
        [(number(w, "h:DepthBelowGrade"), number(w, "h:Area")) for w in fwalls])
    f["foundation_wall_ins_r"] = weighted(
        [(sum(float(x.text) for x in w.findall("h:Insulation/h:Layer/h:NominalRValue", NS)), number(w, "h:Area"))
         for w in fwalls])
    rims = [(number(r, "h:Area"), insulation_r(r)) for r in root.findall(".//h:RimJoist", NS)]
    f["rim_joist_area_ft2"] = sum(a for a, _ in rims)
    f["rim_joist_ua"] = sum(a / r for a, r in rims if r > 0)

    # ---- Total conductance of the envelope --------------------------------
    f["envelope_ua"] = (f["wall_ext_ua"] + f["window_ua"] + f["door_ua"] + f["roof_ua"]
                        + sum(f[f"floor_{g}_ua"] for g in ("attic", "foundation", "garage", "outside"))
                        + f["rim_joist_ua"])
    return {f"hpxml.{k}": v for k, v in f.items()}


def _extract(bldg_id):
    """Worker: (bldg_id, attributes) of one building."""
    return bldg_id, extract_building(hpxml_dir / f"bldg{bldg_id:07d}-up00" / "home.xml")


def main():
    """Extracts the HPXML attributes of all the buildings in in/hpxml."""
    bldg_ids = sorted(int(p.name[len("bldg"):len("bldg") + 7]) for p in hpxml_dir.glob("bldg*-up00"))
    print(f"HPXML folders found: {len(bldg_ids)}")
    start = time.time()
    rows = {}
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for bldg_id, features in executor.map(_extract, bldg_ids, chunksize=200):
            rows[bldg_id] = features
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "bldg_id"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file)
    print(f"Saved {table.shape[0]} buildings x {table.shape[1]} columns to {output_file} "
          f"({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
