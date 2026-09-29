import boto3
from botocore import UNSIGNED
from botocore.client import Config
import os
import random
from pathlib import Path

bucket = "oedi-data-lake"
prefix = (
    "nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/"
    "2025/resstock_amy2018_release_1/"
    "timeseries_individual_buildings/by_state/"
    "upgrade=0/state=TX/"
)

current_path = Path(__file__).resolve()
parent_dir = current_path.parents[1]
input_dir = parent_dir / "in"
output_dir = parent_dir / "out"

download_dir = output_dir / "consumption_files"
os.makedirs(download_dir, exist_ok=True)

s3 = boto3.client(
    "s3",
    config=Config(signature_version=UNSIGNED)
)

# Get the list of all .parquet files
parquet_keys = []

paginator = s3.get_paginator("list_objects_v2")

for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
    for obj in page.get("Contents", []):
        key = obj["Key"]
        if key.endswith(".parquet"):
            parquet_keys.append(key)

print(f"Found {len(parquet_keys)} .parquet files.")

# Randomly select 30 files
random.seed(42)  # Optional: ensures reproducibility
selected_keys = random.sample(parquet_keys, 30)

print("Selected files:")
for key in selected_keys:
    print(f"  - {os.path.basename(key)}")

# Download the selected files
for key in selected_keys:
    filename = os.path.join(download_dir, os.path.basename(key))
    print(f"Downloading {filename}...")
    s3.download_file(bucket, key, filename)

print("Download completed.")