import pandas as pd

# Ruta a tu CSV
csv_path = "consumption_files/100-0.csv"   # Cambia por el nombre de tu archivo

# Leer el archivo
df = pd.read_csv(csv_path)

# Nombre de la columna que quieres inspeccionar
col = "out.indoor_temperature.conditioned_space..c"

# Comprobar si existe
if col in df.columns:
    print("La columna existe.\n")
    print(df[col].head())
else:
    print("La columna NO existe.")
    print("\nColumnas que contienen 'indoor':")
    for c in df.columns:
        if "indoor" in c.lower():
            print(c)