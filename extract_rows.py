import pandas as pd

def parquet_to_csv(csv_path, csv_small_path):
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Extract first 20 rows
    df_small = df.head(20).copy()
    df_small.to_csv(csv_small_path, index=False)

    print(f"Extracted first 20 rows '{csv_path}' → '{csv_small_path}'")

if __name__ == "__main__":
    # Example usage
    csv_file = f"C:/Users/txiao/OneDrive - Universidad Pontificia Comillas/Documentos/ICAI/iMAT/Verano 2026/TX_upgrade0.csv" # r"Z:\ercot_project\109086-0.csv"
    csv_small_file = f"C:/Users/txiao/OneDrive - Universidad Pontificia Comillas/Documentos/ICAI/iMAT/Verano 2026/TX_upgrade0_small.csv"
    parquet_to_csv(csv_file, csv_small_file)
