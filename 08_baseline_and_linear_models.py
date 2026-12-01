
# ============================================================
# 08. BASELINE AND LINEAR REGRESSION MODELS
# Wild Blueberry Yield Prediction
# ============================================================

import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import KFold, cross_validate

# ------------------------------------------------------------
# 1. DEFINE PATHS
# ------------------------------------------------------------

DATA_DIR = Path("Model_Data")
OUTPUT_DIR = Path("Model_Outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD TRAINING DATA ONLY
# ------------------------------------------------------------

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

print("=" * 65)
print("BASELINE AND LINEAR REGRESSION MODELS")
print("=" * 65)

print("\nTraining predictors:", X_train.shape)
print("Training target:", y_train.shape)

# ------------------------------------------------------------
# 3. DEFINE CROSS-VALIDATION
# ------------------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ------------------------------------------------------------
# 4. DEFINE MODELS
# ------------------------------------------------------------

models = {

    "Dummy Baseline": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyRegressor(strategy="mean"))
    ]),

    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "Lasso Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=1.0, max_iter=20000))
    ])
}

# ------------------------------------------------------------
# 5. EVALUATE USING CROSS-VALIDATION
# ------------------------------------------------------------

results = []

for name, pipeline in models.items():

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2"
        },
        n_jobs=-1
    )

    results.append({
        "Model": name,
        "Mean RMSE": -scores["test_rmse"].mean(),
        "Std RMSE": scores["test_rmse"].std(),
        "Mean MAE": -scores["test_mae"].mean(),
        "Mean R2": scores["test_r2"].mean()
    })

# ------------------------------------------------------------
# 6. DISPLAY RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean RMSE",
    ascending=True
)

print("\nCROSS-VALIDATION RESULTS")
print(results_df.to_string(index=False))

# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------

results_df.to_csv(
    OUTPUT_DIR / "08_baseline_linear_results.csv",
    index=False
)

print("\nResults saved to:", OUTPUT_DIR)
print("Model comparison completed successfully.")
