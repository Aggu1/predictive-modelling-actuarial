# Medical Insurance Cost Prediction (EDA & Regression)

Predicting individual medical insurance charges based on demographic and health attributes using regression models.

## Dataset
* **Source:** Medical Cost Personal Datasets (`insurance.csv` — 1,338 records, 7 features)
* **Target Variable:** `charges` (individual medical costs billed by health insurance)
* **Key Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`

## Key Exploratory Findings
* **Primary Cost Driver:** Smoking status is the single strongest predictor of medical charges, shifting median costs dramatically upward.
* **Interaction Effect:** Combining smoking status with Body Mass Index (`bmi >= 30`) reveals a sharp non-linear jump in charges, explaining why linear models underperform tree-based ensembles on this dataset.
* **Age Trajectory:** Medical charges increase steadily with age across both smoker and non-smoker cohorts.

## Methodology
1. **Data Cleaning:** Verified data types, checked distributions for skewness, and removed duplicate records.
2. **Preprocessing:** Applied One-Hot Encoding (`drop_first=True`) for categorical variables, performed an 80/20 train-test split, and standardized numerical features (`StandardScaler` fit strictly on training data to prevent data leakage).
3. **Modeling & Evaluation:** Benchmarked a baseline Linear Regression against Random Forest and Gradient Boosting regressors using MAE, RMSE, and $R^2$.

## Model Results

| Model | MAE ($) | RMSE ($) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **$2,513.71** | **$4,257.34** | **0.9014** |
| Random Forest Regressor | $2,632.50 | $4,691.99 | 0.8802 |
| Linear Regression (Baseline) | $4,177.05 | $5,956.34 | 0.8069 |

## Conclusion
Gradient Boosting achieved the strongest generalization on unseen test data (R^2 = 0.9014$), reducing average prediction error by **$1,663** compared to the linear baseline by capturing the non-linear interaction between smoking status and BMI.
