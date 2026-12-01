# Wild Blueberry Yield Prediction

## 1. Project Overview

This project applies machine learning regression techniques to predict wild blueberry yield using environmental, pollination, and fruit-development variables.

The project follows a structured end-to-end machine learning workflow, beginning with problem definition and data inspection, followed by data cleaning, exploratory data analysis (EDA), preprocessing, model development, evaluation, and model selection.

The primary objective is to develop a reliable regression model that accurately predicts blueberry yield while demonstrating sound machine learning practices, including appropriate preprocessing, cross-validation, regularisation, learning-curve analysis, and prevention of data leakage.

## 2. Problem Statement

Accurate prediction of agricultural yield can support production planning, resource allocation, and evidence-based agricultural decision-making.

Wild blueberry yield is influenced by several factors, including pollination conditions, environmental characteristics, and fruit-development attributes. These relationships may be complex and potentially non-linear.

The challenge is to identify the variables and regression techniques that provide the most accurate and generalisable predictions of blueberry yield.

### Project Objectives

1. Examine and understand the original dataset, including its structure, quality, distributions, and relationships between variables.
2. Prepare the data for machine learning through appropriate cleaning, exploratory analysis, preprocessing, and feature selection.
3. Develop and compare different regression models, including linear regression, regularised regression, and polynomial regression.
4. Evaluate model performance using cross-validation, appropriate regression metrics, and learning curves.
5. Identify the best-performing model based on predictive accuracy and generalisation performance.

## 3. Dataset Description

The project uses the Wild Blueberry Pollination Simulation Dataset.

**Original dataset dimensions:**
- Observations: 777
- Variables: 18
- Predictors: 16
- Target variable: `yield`
- Identifier: `Row#`

The dataset includes variables describing pollinator activity, environmental conditions, fruit set, fruit mass, and seed production.

The `Row#` column is an identifier and is excluded from model predictors.

The target variable is `yield`, which represents the blueberry yield to be predicted.

**Data source:** Wild Blueberry Pollination Simulation Dataset. The original dataset is maintained locally and excluded from GitHub.

## 4. Machine Learning Workflow

The project follows the stages below.

### Stage 1: Problem Definition

Define the prediction problem, identify the target variable, establish the project objectives, and determine suitable evaluation metrics.

### Stage 2: Data Inspection and Cleaning

Inspect the original dataset for:
- Missing values.
- Duplicate observations.
- Incorrect data types.
- Invalid or suspicious values.
- Inconsistent variable representations.
- Target-variable quality.

Data quality reports are generated to document the inspection process.

### Stage 3: Exploratory Data Analysis (EDA)

EDA is conducted to understand the underlying structure and characteristics of the data.

The analysis includes:
- Descriptive statistics.
- Target-variable distribution.
- Predictor distributions.
- Correlation analysis.
- Outlier and unusual-value inspection.
- Relationships between predictors and yield.

Visualisations are generated and saved to support interpretation and communicate important findings.

### Stage 4: Data Preprocessing and Feature Preparation

Prepare the dataset for modelling by:
- Separating predictors from the target variable.
- Excluding the identifier column.
- Splitting the data into training and testing subsets.
- Applying suitable imputation and feature transformations.
- Scaling numerical features where required.

The dataset is split using an 80:20 training-testing ratio, with `random_state=42`.

The resulting datasets contain:
- Training observations: 621
- Testing observations: 156
- Predictor variables: 16

**Important:** The test dataset is reserved for final model evaluation. It must not be used during model training, cross-validation, hyperparameter tuning, or model selection.

### Stage 5: Preventing Data Leakage Using Pipelines

Scikit-learn Pipelines are used wherever preprocessing and model fitting must be performed together.

This ensures that transformations such as imputation, feature generation, and scaling are fitted only on the training portion of each cross-validation fold.

The general pipeline structure is:

`Imputation → Feature Transformation → Scaling → Regression Model`

Not every model requires every transformation. For example, polynomial regression requires polynomial feature generation, while tree-based models generally do not require standardisation.

Using Pipelines with cross-validation and GridSearchCV helps prevent information from validation folds leaking into the training process.

### Stage 6: Model Development

Different regression techniques are developed and compared.

#### 6.1 Baseline Regression

A Dummy Regressor is used as a baseline. It predicts the mean of the training target and provides a reference point against which more sophisticated models can be evaluated.

#### 6.2 Linear Regression

Linear Regression is used to establish a basic relationship between the predictors and blueberry yield.

Its performance provides a benchmark for assessing whether more advanced regression techniques offer meaningful improvements.

#### 6.3 Regularised Regression

Regularisation techniques are used to control model complexity and reduce the potential effects of multicollinearity and overfitting.

The project evaluates:

- **Ridge Regression (L2):** Penalises large coefficient values.
- **Lasso Regression (L1):** Applies coefficient shrinkage and can reduce some coefficients to zero.

Hyperparameter tuning is used to identify suitable regularisation strengths.

#### 6.4 Polynomial Regression

Polynomial Regression is investigated to determine whether non-linear relationships and interactions between predictors improve predictive performance.

Polynomial feature generation is combined with Ridge regularisation to control model complexity.

The polynomial degree and Ridge regularisation parameter are selected through cross-validation using a complete Pipeline.

#### 6.5 Further Regression Models

Additional regression algorithms, including ensemble and tree-based methods, may be evaluated to determine whether they improve upon the performance of the linear and regularised models.

Candidate models will be assessed using consistent validation procedures.

## 5. Model Evaluation

Model performance is assessed using five-fold cross-validation on the training dataset.

The principal evaluation metrics are:

| Metric | Purpose |
|---|---|
| RMSE | Measures prediction error while penalising larger errors more heavily. |
| MAE | Measures the average absolute prediction error. |
| R² | Measures the proportion of target variance explained by the model. |

Lower RMSE and MAE values indicate better predictive accuracy. Higher R² values indicate a greater proportion of explained variance.

Cross-validation results are used to compare models and identify suitable hyperparameters.

The final selected model will subsequently be evaluated on the reserved test dataset.

## 6. Learning Curves and Bias-Variance Analysis

Learning curves are generated to investigate model performance as the number of training observations increases.

Both training and validation RMSE are plotted against the number of training observations.

This analysis helps assess model generalisation and identify potential high-bias or high-variance behaviour.

### Interpreting Learning Curves

**High Bias (Underfitting)**

A model may exhibit high bias when:
- Training error is relatively high.
- Validation error is also relatively high.
- The difference between training and validation errors is relatively small.
- Both curves tend to converge at an unsatisfactory error level.

Potential responses include improving feature representation, introducing suitable non-linear relationships, or considering a more flexible model.

**High Variance (Overfitting)**

A model may exhibit high variance when:
- Training error is relatively low.
- Validation error is substantially higher.
- There is a persistent gap between the two curves.
- Validation performance may improve as more training data becomes available.

Potential responses include stronger regularisation, reducing model complexity, improving data quality, or obtaining more representative training observations.

**Reasonable Generalisation**

A model may demonstrate reasonable generalisation when:
- Training and validation errors are relatively close.
- Validation error is acceptably low.
- Both curves become relatively stable as training data increases.

### Learning Curve Reporting Requirement

For every model where learning curves are evaluated, the corresponding analysis must be documented in Markdown.

The report should include:
1. The learning curve plot.
2. Training and validation RMSE.
3. The generalisation gap.
4. An interpretation of the observed learning behaviour.
5. A reasoned conclusion on whether the model exhibits high bias, high variance, or reasonable generalisation.
6. Recommended actions, where necessary.

Bias and variance conclusions should be based on the actual curves and supporting results rather than assumptions based solely on model type.

## 7. Current Experimental Results

The following results have been obtained from the initial regression experiments.

### 7.1 Baseline and Linear Regression

Five-fold cross-validation results:

| Model | Mean RMSE | Mean MAE | Mean R² |
|---|---:|---:|---:|
| Dummy Baseline | 1347.12 | 1099.43 | -0.0271 |
| Linear Regression | 367.22 | 118.80 | 0.8105 |
| Ridge Regression | 131.49 | 99.04 | 0.9902 |
| Lasso Regression | 130.94 | 98.31 | 0.9903 |

Regularised regression substantially outperformed the ordinary linear regression and dummy baseline in these experiments.

### 7.2 Polynomial Regression with Ridge Regularisation

GridSearchCV evaluated polynomial degrees 1 and 2 and Ridge alpha values of 0.01, 0.1, 1, 10, and 100.

The best configuration was:

| Parameter | Selected value |
|---|---:|
| Polynomial degree | 1 |
| Ridge alpha | 0.1 |
| Mean CV RMSE | 128.24 |

Degree 2 did not improve validation performance. Its lower training error and higher validation error suggest that the additional polynomial complexity did not generalise as effectively.

The improvement over the earlier Ridge model was modest and resulted primarily from hyperparameter tuning rather than polynomial expansion.

### 7.3 Learning Curve Analysis: Tuned Ridge Regression

The selected configuration from the polynomial regression experiment was evaluated using five-fold learning curves.

At the largest learning-curve training subset:

| Measure | Result |
|---|---:|
| Training RMSE | 123.407 |
| Validation RMSE | 128.196 |
| Generalisation gap | 4.789 |
| Training observations | 496 |

The relatively small training-validation gap suggests reasonable generalisation at the largest evaluated training size.

Validation performance was substantially less stable at smaller training sizes but improved as more observations were included.

**Preliminary conclusion:** The tuned Ridge model demonstrates encouraging generalisation behaviour. There is no strong evidence of substantial overfitting at the largest evaluated training size. The final bias-variance assessment will also consider the complete learning curve and subsequent model comparisons.

## 8. Project Structure

The project is organised into sequential Python scripts, with separate directories for datasets and generated outputs.

```text
Week_2/
│
├── data/
│   └── original/
│       └── WildBlueberryPollinationSimulationData.csv
│
├── EDA_Outputs/
│
├── Original_Data_Outputs/
│
├── Model_Data/
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   └── y_test.csv
│
├── Model_Outputs/
│   ├── 08_baseline_linear_results.csv
│   ├── 09_polynomial_regression_results.csv
│   ├── 10_learning_curve_results.csv
│   ├── 10_learning_curve.png
│   └── 10_generalisation_gap.png
│
├── 01_data_cleaning.py
├── 02_domain_validation.py
├── 03_inspect_suspicious_values.py
├── 04_corrected_domain_validation.py
├── 05_exploratory_data_analysis.py
├── 06_original_data_inspection.py
├── 07_train_test_split.py
├── 08_baseline_and_linear_models.py
├── 09_polynomial_regression.py
├── 10_learning_curves.py
│
├── test_blueberry_model.py
├── synthetic_blueberry_data.csv
├── synthetic_blueberry_data_cleaned.csv
├── data_quality_report.csv
├── README.md
└── .gitignore
```

Additional scripts, results, and visualisations will be incorporated as the project progresses.

The original dataset, generated train-test datasets, and virtual environments are excluded from version control through `.gitignore`.

The synthetic dataset is retained as a separate experiment and is not substituted for the original research dataset in the modelling workflow described here.

## 9. Reproducibility and Technical Environment

The project is developed using Python and Scikit-learn.

Key libraries include:

- pandas
- NumPy
- Matplotlib
- Scikit-learn

The development environment is macOS using Visual Studio Code and a Python virtual environment.

The project uses Python 3.12 in `.venv312` for compatibility with the installed dependencies.

To activate the environment:

```bash
source .venv312/bin/activate
```

To run a project script:

```bash
python 08_baseline_and_linear_models.py
```

Use the corresponding script filename for each subsequent experiment.

Random seeds are specified where appropriate to improve reproducibility.

## 10. Final Model Selection

The best-performing model will be selected after comparing all candidate regression algorithms.

Selection will consider:

- Cross-validation RMSE and MAE.
- R² performance.
- Variation in performance across validation folds.
- Learning curve behaviour.
- Evidence of high bias or high variance.
- Model complexity and interpretability.

The reserved test dataset will be used only once for the final evaluation of the selected model.

The final report will document the selected algorithm, tuned parameters, validation performance, test performance, learning curves, limitations, and recommendations.

## 11. Research and Modelling Considerations

The dataset contains both environmental and fruit-development variables. Some variables may describe conditions that occur after pollination or during fruit development.

Consequently, strong predictive performance does not automatically establish that a model can forecast yield early in the growing season.

The interpretation of the results must consider when each predictor would realistically become available.

The project will distinguish between:
- Yield estimation using the available dataset variables.
- Early-season yield forecasting using only predictors available at the intended forecasting time.

This distinction is important when assessing the practical usefulness of the final model.

## 12. Project Status

The project is being developed incrementally, with scripts, results, and documentation maintained in GitHub.

Completed stages include data cleaning and validation, exploratory data analysis, original dataset inspection, train-test splitting, baseline and linear regression, Ridge and Lasso regression, polynomial regression, and learning-curve analysis.

Further model development, comparative evaluation, final test-set assessment, and final reporting remain ongoing.

**GitHub Repository:** https://github.com/JMotonu/MachineLearning_1