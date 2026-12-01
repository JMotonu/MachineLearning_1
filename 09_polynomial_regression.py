
# 09_polynomial_regression.py
# Polynomial Regression with Ridge Regularisation
# Uses a Pipeline to prevent data leakage.

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV


# --------------------------------------------------
# 1. Load training data only
# --------------------------------------------------

X_train = pd.read_csv("Model_Data/X_train.csv")
y_train = pd.read_csv("Model_Data/y_train.csv").squeeze()

print("POLYNOMIAL REGRESSION")
print("Training predictors:", X_train.shape)
print("Training target:", y_train.shape)


# --------------------------------------------------
# 2. Define cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 3. Build the complete modelling pipeline
# --------------------------------------------------

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("poly", PolynomialFeatures(
        include_bias=False
    )),

    ("scaler", StandardScaler()),

    ("model", Ridge())
])


# --------------------------------------------------
# 4. Define hyperparameter search
# --------------------------------------------------

param_grid = {
    "poly__degree": [1, 2],
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}


# --------------------------------------------------
# 5. Grid search using training data only
# --------------------------------------------------

search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=1,
    return_train_score=True
)

search.fit(X_train, y_train)


# --------------------------------------------------
# 6. Display the best model
# --------------------------------------------------

print("\nBEST MODEL")
print("Best parameters:", search.best_params_)
print("Best cross-validation RMSE:", -search.best_score_)


# --------------------------------------------------
# 7. Save all model comparison results
# --------------------------------------------------

results = pd.DataFrame(search.cv_results_)

results = results[
    [
        "param_poly__degree",
        "param_model__alpha",
        "mean_train_score",
        "mean_test_score",
        "std_test_score"
    ]
].copy()

results["mean_train_RMSE"] = -results["mean_train_score"]
results["mean_validation_RMSE"] = -results["mean_test_score"]
results["std_validation_RMSE"] = results["std_test_score"]

results = results.drop(
    columns=["mean_train_score", "mean_test_score", "std_test_score"]
)

results = results.sort_values(
    by="mean_validation_RMSE"
)

# Create output directory if necessary
from pathlib import Path

output_dir = Path("Model_Outputs")
output_dir.mkdir(exist_ok=True)

results.to_csv(
    output_dir / "09_polynomial_regression_results.csv",
    index=False
)

print("\nTOP MODEL COMBINATIONS")
print(results.head(10).to_string(index=False))

print("\nResults saved in Model_Outputs/")
print("Polynomial regression completed successfully.")
