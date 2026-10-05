import boto3
from botocore import UNSIGNED
from botocore.client import Config
import os
import zipfile
from pathlib import Path

bucket = "oedi-data-lake"
prefix = (
    "nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/"
    "2025/resstock_amy2018_release_1/"
    "building_energy_models/"
    "upgrade=0/"
)

current_path = Path(__file__).resolve()
parent_dir = current_path.parents[2]
input_dir = parent_dir / "in"
output_dir = parent_dir / "out"

zip_dir = input_dir / "hpxml_zips"
extract_dir = input_dir / "hpxml"
os.makedirs(zip_dir, exist_ok=True)
os.makedirs(extract_dir, exist_ok=True)

s3 = boto3.client(
    "s3",
    config=Config(signature_version=UNSIGNED)
)

# Define building IDs
consumption_dir = output_dir / "consumption_files"

building_ids = [
    int(f.split("-")[0])
    for f in os.listdir(consumption_dir)
    if f.endswith(".parquet")
]

for i, bldg_id in enumerate(building_ids, start=1):
    zip_name = f"bldg{bldg_id:07d}-up00.zip"
    key = prefix + zip_name
    zip_path = os.path.join(zip_dir, zip_name)
    extract_path = os.path.join(extract_dir, f"bldg{bldg_id:07d}-up00")

    # Skip buildings already downloaded and extracted
    if os.path.isdir(extract_path) and os.listdir(extract_path):
        continue

    print(f"[{i}/{len(building_ids)}] Downloading {zip_name}...")
    s3.download_file(bucket, key, zip_path)

    print(f"Extracting {zip_name}...")
    os.makedirs(extract_path, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_path)

print("Download and extraction completed.")