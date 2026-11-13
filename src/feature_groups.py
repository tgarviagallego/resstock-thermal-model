"""Groups of building attributes and selection of the model inputs.

The columns of out/features/building_attributes.csv belong to one of five
groups: the building envelope, the thermostat, the HVAC system, the household
and the location. This module is shared by the training scripts (to choose
which attributes the models use) and by the explanation code (to report the
importance by group).
"""

GROUPS = ["envelope", "thermostat", "hvac", "household", "location"]

# Prefixes of the building envelope attributes: the ResStock ones (the 34 attributes
# of the study) and the construction attributes taken from the HPXML files ("hpxml.")
ENVELOPE_PREFIXES = (
    "in.sqft", "in.infiltration", "in.insulation", "in.interior_shading", "in.orientation",
    "in.radiant", "in.roof", "in.windows", "in.window_areas", "in.geometry",
    "in.ground", "in.neighbors", "hpxml.",
)

# Attributes that never enter the models. in.county and in.city are identifiers
# with many values (253 counties, 83 cities) that let the models memorize places
# instead of learning the physics. The weather file city and coordinates are not
# used either: the climate enters through numeric descriptors of the weather file
# ("climate." columns), which mean the same anywhere and do not tie the model to the
# places it was trained on. The rest describe appliances, water heating and
# miscellaneous equipment (or only flag that the equipment exists); adding them back
# did not improve the validation R2 of the network.
DROPPED_FEATURES = [
    "in.county", "in.city",
    # Miscellaneous equipment
    "in.misc_freezer", "in.misc_gas_fireplace", "in.misc_gas_grill", "in.misc_gas_lighting",
    "in.misc_pool", "in.misc_pool_pump", "in.misc_well_pump", "in.misc_hot_tub_spa",
    "in.misc_pool_heater", "in.misc_extra_refrigerator",
    # Appliances and lighting
    "in.clothes_dryer", "in.clothes_washer", "in.cooking_range", "in.dishwasher",
    "in.refrigerator", "in.lighting",
    # Water heater
    "in.water_heater_efficiency", "in.water_heater_fuel", "in.water_heater_in_unit",
    "in.water_heater_location",
    # Place of the weather file and climate zones: the climate descriptors are used instead
    "in.weather_file_latitude", "in.weather_file_longitude",
    "in.ashrae_iecc_climate_zone_2004", "in.building_america_climate_zone",
    # Ceiling fans
    "in.ceiling_fan",
    # Year of construction (already reflected in the envelope attributes)
    "in.vintage.vintage_decade",
    # Usage levels of the appliances
    "in.clothes_dryer_usage_level.clothes_dryer_usage_pct",
    "in.clothes_washer_usage_level.clothes_washer_usage_pct",
    "in.cooking_range_usage_level.cooking_range_usage_pct",
    "in.dishwasher_usage_level.dishwasher_usage_pct",
    "in.refrigerator_usage_level.refrigerator_usage_pct",
    "in.usage_level",
]


def feature_group(feature):
    """Group of an attribute: envelope, thermostat, HVAC, household or location.

    Args:
        feature: Column name of building_attributes.csv.

    Returns:
        One of GROUPS.
    """
    if "setpoint" in feature or "unavailable" in feature:
        return "thermostat"
    if (feature.startswith(("in.hvac", "in.duct", "in.heating_fuel", "in.ceiling_fan"))
            or "cooling_conditioned_pct" in feature):
        return "hvac"
    if (feature in ("in.county", "in.city") or "climate_zone" in feature or "weather_file" in feature
            or feature.startswith("climate.")):
        return "location"
    if feature.startswith(ENVELOPE_PREFIXES):
        return "envelope"
    return "household"


def select_features(X, groups=None):
    """Drops the attributes in DROPPED_FEATURES and keeps only the given groups.

    Args:
        X: Features DataFrame (columns of building_attributes.csv).
        groups: List of groups to keep (subset of GROUPS), or None to keep all.

    Returns:
        DataFrame with the selected columns.
    """
    X = X.drop(columns=[c for c in DROPPED_FEATURES if c in X.columns])
    if groups is not None:
        unknown = set(groups) - set(GROUPS)
        if unknown:
            raise ValueError(f"Unknown groups {sorted(unknown)}; choose from {GROUPS}")
        X = X[[c for c in X.columns if feature_group(c) in groups]]
    return X
