import os
import pandas as pd

DATA_PATH = "data/fuel_economy
.csv"

def main():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: File not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"Loaded {DATA_PATH}")
    print(f"SHAPE: {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("=== 1. COLUMNS WITH MISSING > 0 ===")
    miss = df.isna().mean().sort_values(ascending=False)
    for col, rate in miss[miss > 0].items():
        print(f"{col:25s}: {rate*100:5.1f}% missing")

    print("\n=== 2. TARGET comb08 ===")
    t = pd.to_numeric(df["comb08"], errors="coerce")
    print(f"Missing: {t.isna().sum()}")
    print(f"Min: {t.min()} | Max: {t.max()}")
    print(f"Mean: {t.mean():.2f} | Median: {t.median():.2f}")
    print("Quantiles:")
    print(t.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
    print("comb08 <= 0 or >= 150 count:", ((t <= 0) | (t >= 150)).sum())

    print("\n=== 3. FUEL TYPES ===")
    for col in ["fuelType", "fuelType1", "atvType", "is_electric", "is_hybrid", "is_plugin_hybrid", "is_diesel"]:
        if col in df.columns:
            print(f"\n--- {col} ---")
            print(df[col].value_counts(dropna=False).head(12))

    print("\n=== 4. YEAR RANGE ===")
    print(df["year"].min(), "to", df["year"].max())
    print("Top 5 years:", df["year"].value_counts().head(5).to_dict())
    print("Bottom 5 years:", df["year"].value_counts().tail(5).to_dict())

    print("\n=== 5. PLACEHOLDER VALUES (-1 or 0) in key numeric cols ===")
    for col in ["displ", "cylinders", "comb08", "city08", "highway08", "co2", "fuelCost08"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            print(f"{col:15s}: -1 count = {(s == -1).sum():5d} | 0 count = {(s == 0).sum():5d}")

if __name__ == "__main__":
    main()