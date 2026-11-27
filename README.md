# California Housing Price Prediction

## 1. Project Overview

Built a Machine Learning regression model to predict house prices in California using housing-related features such as median income, house age, population, and location.

**Goal:** Predict median house values using supervised machine learning.

## 2. Dataset

- Dataset: California Housing Dataset
- Source: Scikit-learn
- Total records: 20,640
- Input features: 8
- Target: `MedHouseVal`

The target represents house value in units of $100,000.

## 3. Data Preprocessing

- Loaded the dataset using Scikit-learn.
- Inspected the dataset using Pandas.
- Checked for missing values.
- Explored feature distributions and outliers.
- Separated input features (X) and target (y).
- Split the data into 80% training and 20% testing.

## 4. Models Implemented

Five model approaches were evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Tuned Random Forest Regressor
5. Gradient Boosting Regressor

## 5. Model Evaluation

Evaluation metrics:
- **R² Score:** Measures how much variation in the target is explained by the model.
- **MAE:** Measures the average absolute prediction error.

| Model | Test R² | Test MAE |
|---|---:|---:|
| Linear Regression | 0.5758 | 0.5332 |
| Decision Tree | 0.5997 | 0.5223 |
| Random Forest | 0.8051 | 0.3275 |
| Tuned Random Forest | 0.8061 | 0.3260 |
| Gradient Boosting | 0.7756 | 0.3716 |

*The tuned Random Forest results come directly from the earlier GridSearchCV evaluation. Its final comparison row was not independently rerun.*

## 6. Hyperparameter Tuning

Used GridSearchCV with 5-fold cross-validation to search across 18 Random Forest configurations.

Best parameters:

- `n_estimators`: 200
- `max_depth`: None
- `min_samples_leaf`: 2

Results:
- Best CV R²: 0.8052
- Test R²: 0.8061
- Test MAE: 0.3260

## 7. Key Findings

- Random Forest performed better than the other evaluated models.
- Hyperparameter tuning produced a small improvement over the original Random Forest.
- Median income was the most important feature in the original Random Forest feature-importance analysis.
- Cross-validation helped assess model stability.
- Decision Trees can overfit when allowed to grow without restrictions.

## 8. Limitations

- The dataset's target values are capped at approximately $500,000.
- The model may not predict expensive properties accurately.
- The dataset contains limited information about individual properties.
- Feature importance does not establish causation.
- Model performance on this dataset does not guarantee performance on new real-world data.

## 9. Conclusion

This project provided practical experience with supervised machine learning, regression, data preprocessing, model evaluation, cross-validation, feature importance, and hyperparameter tuning.

The tuned Random Forest achieved an R² score of approximately 0.806 and an MAE of approximately $32,600 on the test dataset.

**Technologies:** Python, Pandas, Scikit-learn, Google Colab.
