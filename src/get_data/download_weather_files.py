from pathlib import Path
import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.client import Config

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
current_path = Path(__file__).resolve()
parent_dir = current_path.parents[1]
input_dir = parent_dir / "in"
output_dir = parent_dir / "out"

UPGRADE_CSV = input_dir / "TX_upgrade0.csv"
CONSUMPTION_DIR = output_dir / "consumption_files"
WEATHER_DIR = input_dir / "TX_weather_data"

WEATHER_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Read metadata
# ------------------------------------------------------------------
df = pd.read_csv(UPGRADE_CSV, low_memory=False)

# ------------------------------------------------------------------
# Get downloaded building ids
# ------------------------------------------------------------------
bldg_ids = {
    int(f.stem.split("-")[0])
    for f in CONSUMPTION_DIR.glob("*-0.parquet")
}

print(f"Found {len(bldg_ids)} downloaded buildings.")

# ------------------------------------------------------------------
# Get counties for those buildings
# ------------------------------------------------------------------
counties = (
    df.loc[df["bldg_id"].isin(bldg_ids), "in.county"]
    .dropna()
    .astype(str)
    .unique()
)

print(f"Found {len(counties)} counties.")

# ------------------------------------------------------------------
# Connect anonymously to the public S3 bucket
# ------------------------------------------------------------------
bucket = "oedi-data-lake"
prefix = (
    "nrel-pds-building-stock/"
    "end-use-load-profiles-for-us-building-stock/"
    "2025/"
    "resstock_amy2018_release_1/"
    "weather/state=TX/"
)

s3 = boto3.client(
    "s3",
    config=Config(signature_version=UNSIGNED)
)

# ------------------------------------------------------------------
# List all weather files in Texas
# ------------------------------------------------------------------
print("Listing weather files...")

paginator = s3.get_paginator("list_objects_v2")

weather_keys = []

for page in paginator.paginate(
    Bucket=bucket,
    Prefix=prefix,
):
    for obj in page.get("Contents", []):
        weather_keys.append(obj["Key"])

print(f"Found {len(weather_keys)} weather files.")

# ------------------------------------------------------------------
# Download files corresponding to the counties
# ------------------------------------------------------------------
for county in counties:
    matches = [
        key
        for key in weather_keys
        if county in Path(key).name
    ]

    if not matches:
        print(f"No weather file found for county {county}")
        continue

    for key in matches:
        filename = Path(key).name
        destination = WEATHER_DIR / filename

        if destination.exists():
            print(f"Already exists: {filename}")
            continue

        print(f"Downloading {filename}...")

        s3.download_file(
            bucket,
            key,
            str(destination)
        )

print("Done.")