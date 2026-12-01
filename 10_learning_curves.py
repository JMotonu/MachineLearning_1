
# 10_learning_curves.py
# Learning curves for the tuned Ridge Regression model.
# All preprocessing is contained inside a Pipeline to prevent data leakage.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, learning_curve


# --------------------------------------------------
# 1. Load training data only
# --------------------------------------------------

X_train = pd.read_csv("Model_Data/X_train.csv")
y_train = pd.read_csv("Model_Data/y_train.csv").squeeze()

print("LEARNING CURVE ANALYSIS")
print("Training predictors:", X_train.shape)
print("Training target:", y_train.shape)


# --------------------------------------------------
# 2. Define the best model from Stage 09
# --------------------------------------------------

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("poly", PolynomialFeatures(
        degree=1,
        include_bias=False
    )),

    ("scaler", StandardScaler()),

    ("model", Ridge(alpha=0.1))
])


# --------------------------------------------------
# 3. Define five-fold cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 4. Calculate learning curves
# --------------------------------------------------

train_sizes, train_scores, validation_scores = learning_curve(
    estimator=pipeline,
    X=X_train,
    y=y_train,
    train_sizes=np.linspace(0.1, 1.0, 8),
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=1,
    shuffle=True,
    random_state=42
)


# Convert negative RMSE scores into positive RMSE values
train_scores = -train_scores
validation_scores = -validation_scores


# Calculate means and standard deviations
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)

validation_mean = np.mean(validation_scores, axis=1)
validation_std = np.std(validation_scores, axis=1)


# --------------------------------------------------
# 5. Create a results table
# --------------------------------------------------

results = pd.DataFrame({
    "training_samples": train_sizes,
    "training_RMSE": train_mean,
    "training_RMSE_std": train_std,
    "validation_RMSE": validation_mean,
    "validation_RMSE_std": validation_std
})

results["generalisation_gap"] = (
    results["validation_RMSE"] - results["training_RMSE"]
)


# --------------------------------------------------
# 6. Create output directory
# --------------------------------------------------

output_dir = Path("Model_Outputs")
output_dir.mkdir(exist_ok=True)


# Save learning curve results
results.to_csv(
    output_dir / "10_learning_curve_results.csv",
    index=False
)


# --------------------------------------------------
# 7. Plot the learning curve
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    train_sizes,
    train_mean,
    marker="o",
    label="Training RMSE"
)

plt.plot(
    train_sizes,
    validation_mean,
    marker="o",
    label="Validation RMSE"
)

# Show variation across cross-validation folds
plt.fill_between(
    train_sizes,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.15
)

plt.fill_between(
    train_sizes,
    validation_mean - validation_std,
    validation_mean + validation_std,
    alpha=0.15
)

plt.title("Learning Curve - Tuned Ridge Regression")
plt.xlabel("Number of Training Samples")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    output_dir / "10_learning_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 8. Plot the generalisation gap
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    train_sizes,
    results["generalisation_gap"],
    marker="o"
)

plt.axhline(
    y=0,
    linestyle="--",
    label="Zero gap"
)

plt.title("Generalisation Gap - Tuned Ridge Regression")
plt.xlabel("Number of Training Samples")
plt.ylabel("Validation RMSE - Training RMSE")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    output_dir / "10_generalisation_gap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nLEARNING CURVE RESULTS")

print(
    results.round(3).to_string(index=False)
)

print("\nFINAL LEARNING CURVE OBSERVATIONS")

print("Training RMSE:", round(train_mean[-1], 3))
print("Validation RMSE:", round(validation_mean[-1], 3))
print("Generalisation gap:", round(
    validation_mean[-1] - train_mean[-1], 3
))

print("\nFiles saved in Model_Outputs/")
print("1. 10_learning_curve_results.csv")
print("2. 10_learning_curve.png")
print("3. 10_generalisation_gap.png")

print("\nLearning curve analysis completed successfully.")
