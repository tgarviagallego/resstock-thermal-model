import boto3
from botocore import UNSIGNED
from botocore.client import Config
import os
import random
from pathlib import Path

# Number of random buildings to download; None downloads all of them
SAMPLE_SIZE = None

bucket = "oedi-data-lake"
prefix = (
    "nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/"
    "2025/resstock_amy2018_release_1/"
    "timeseries_individual_buildings/by_state/"
    "upgrade=0/state=TX/"
)

current_path = Path(__file__).resolve()
parent_dir = current_path.parents[2]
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

# Select files to download
if SAMPLE_SIZE is None:
    selected_keys = parquet_keys
else:
    random.seed(42)  # Ensures reproducibility
    selected_keys = random.sample(parquet_keys, SAMPLE_SIZE)

print(f"Selected {len(selected_keys)} files.")

# Download the selected files (skipping those already downloaded)
for i, key in enumerate(selected_keys, start=1):
    filename = os.path.join(download_dir, os.path.basename(key))
    if os.path.exists(filename):
        continue
    print(f"[{i}/{len(selected_keys)}] Downloading {filename}...")
    s3.download_file(bucket, key, filename)

print("Download completed.")