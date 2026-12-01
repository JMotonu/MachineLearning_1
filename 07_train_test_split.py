
# ============================================================
# 07. TRAIN-TEST SPLIT
# Original Wild Blueberry Dataset
# ============================================================

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. File paths
DATA_PATH = Path(
    "data/original/WildBlueberryPollinationSimulationData.csv"
)

OUTPUT_DIR = Path("Model_Data")
OUTPUT_DIR.mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

# 3. Define predictors and target
X = df.drop(columns=["yield", "Row#"])
y = df["yield"]

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 5. Display split information
print("=" * 55)
print("TRAIN-TEST SPLIT RESULTS")
print("=" * 55)

print("\nOriginal dataset:", df.shape)
print("Training predictors:", X_train.shape)
print("Testing predictors:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nTraining proportion:",
      round(len(X_train) / len(df) * 100, 2), "%")

print("Testing proportion:",
      round(len(X_test) / len(df) * 100, 2), "%")

# 6. Save reproducible split files
X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

y_train.to_frame().to_csv(
    OUTPUT_DIR / "y_train.csv", index=False
)

y_test.to_frame().to_csv(
    OUTPUT_DIR / "y_test.csv", index=False
)

print("\nTrain-test datasets saved in:", OUTPUT_DIR)
print("Train-test splitting completed successfully.")
