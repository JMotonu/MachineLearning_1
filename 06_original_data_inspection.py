
# ============================================================
# 06. ORIGINAL BLUEBERRY DATASET INSPECTION
# ============================================================

import pandas as pd
from pathlib import Path

# 1. Define file paths
DATA_PATH = Path("data/original/WildBlueberryPollinationSimulationData.csv")
OUTPUT_DIR = Path("Original_Data_Outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# 2. Load original dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("ORIGINAL BLUEBERRY DATASET INSPECTION")
print("=" * 60)

# 3. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 4. Column information
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 5. Missing values
print("\n3. MISSING VALUES")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No missing values found.")

# 6. Duplicate records
print("\n4. DUPLICATE RECORDS")

# Exclude Row# because it is an identifier
substantive_df = df.drop(columns=["Row#"])

print(
    "Duplicate substantive records:",
    substantive_df.duplicated().sum()
)

# 7. Data types
print("\n5. DATA TYPES")
print(df.dtypes)

# 8. Descriptive statistics
print("\n6. DESCRIPTIVE STATISTICS")
print(df.drop(columns=["Row#"]).describe().T)

# 9. Target variable inspection
print("\n7. TARGET VARIABLE: YIELD")
print(df["yield"].describe())

print("\nZero or negative yield values:")
print((df["yield"] <= 0).sum())

# 10. Save inspection reports
missing_report = missing.rename("missing_count").to_frame()
missing_report.to_csv(
    OUTPUT_DIR / "missing_values_report.csv"
)

df.drop(columns=["Row#"]).describe().T.to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv"
)

print("\nInspection reports saved in:", OUTPUT_DIR)
print("\nInspection completed successfully.")
