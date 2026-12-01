# Fashion Sales Prediction System

A machine learning project that predicts the number of **clothing units sold** in a retail store, using historical sales data. This is a **supervised regression** problem: the target (`Units Sold`) is a number, not a label.

## Group Members

| Student Name | Student ID |
|---|---|
| Muhammad Ali Olia | 70146729 |
| Muhammad Abdullah | 70150245 |

## Project Overview

Stores need a good estimate of future demand to decide how much stock to buy, what price to set and when to run promotions. A wrong estimate leads to overstock or empty shelves. This project builds a regression pipeline that predicts `Units Sold` for **Clothing** records using store, product, region, price, discount, weather, promotion status and date.

| Item | Details |
|---|---|
| Learning type | Supervised learning (regression) |
| Dataset | `retail_store_inventory.csv` |
| Target variable | `Units Sold` |
| Final model | Original AdaBoost Regressor |

## Dataset

- Source: [Kaggle: Retail Store Inventory Forecasting Dataset](https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset) (synthetic data)
- Original file: **73,100 rows × 15 columns**, 5 categories (Furniture, Toys, Clothing, Groceries, Electronics), 731 days
- Used in this project: **Clothing only, 14,626 rows**, after dropping the constant `Category` column

**Input features (14):** Store ID, Product ID, Region, Inventory Level, Price, Discount, Weather Condition, Holiday/Promotion, Competitor Pricing, Seasonality, Year, Month, Day, DayOfWeek

**Left out on purpose:** `Units Ordered` and `Demand Forecast` (they can leak information about the target), and the raw `Date` (replaced by Year, Month, Day, DayOfWeek).

## Workflow

1. Load the dataset (Google Colab upload)
2. Clean the data (remove duplicates, make `Units Sold` numeric)
3. Filter to the Clothing category
4. Exploratory data analysis (statistics, histogram, boxplot, correlation heatmap)
5. Create date features
6. Chronological **70/30 train/test split** (10,238 training rows, 4,388 test rows)
7. Preprocessing pipeline
   - Numeric: median imputation + `StandardScaler`
   - Categorical: most-frequent imputation + `OneHotEncoder`
8. Train a baseline and 7 regression models
9. Evaluate with MAE, RMSE and R²
10. 5-fold time-series cross-validation
11. AdaBoost hyperparameter tuning (`RandomizedSearchCV`)
12. Feature importance and actual vs predicted analysis
13. Save the model and outputs

## Models Compared

Baseline (mean), Linear Regression, Ridge Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting and AdaBoost.

## Results

Test-set results, sorted by RMSE:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **AdaBoost** | 69.181 | 88.252 | 0.3482 |
| Ridge Regression | 69.182 | 88.298 | 0.3475 |
| Linear Regression | 69.183 | 88.298 | 0.3475 |
| Gradient Boosting | 69.323 | 88.678 | 0.3419 |
| Random Forest | 69.969 | 89.881 | 0.3239 |
| Extra Trees | 70.398 | 90.919 | 0.3082 |
| Baseline | 89.481 | 109.335 | -0.0004 |
| Decision Tree | 93.328 | 125.008 | -0.3078 |

- AdaBoost has about **19.3% lower RMSE** than the mean baseline.
- **5-fold time-series CV:** fold RMSEs 85.618, 88.310, 88.435, 87.992, 86.643; average **87.400**, standard deviation 1.095.
- **Tuning:** best settings were `n_estimators=100`, `loss='exponential'`, `learning_rate=0.1` (CV RMSE 87.337). The tuned model did not beat the original on the test set (RMSE 88.329 vs 88.252), so the **original AdaBoost was kept**.

### Feature Importance (top 5)

| Feature | Importance |
|---|---|
| Inventory Level | 97.43% |
| Price | 0.70% |
| Holiday/Promotion | 0.39% |
| DayOfWeek | 0.38% |
| Competitor Pricing | 0.29% |

## Limitations

- The dataset is synthetic, so results on real retail data may differ.
- R² is moderate (about 0.35), so single predictions can be far off. This is an educational model, not a reliable business forecaster.
- Inventory Level dominates the model. Its timing should be checked to rule out target leakage.
- The original vs tuned model was chosen using test-set scores, not a separate validation set.

## Future Work

- Test on real clothing-store sales data
- Make sure every input is available before the forecast date
- Use a separate validation period for model and parameter selection
- Add lagged sales, rolling averages and product-level demand history
- Try other forecasting models

## How to Run

1. Open `Fashion_Sales_Prediction_System.ipynb` in **Google Colab**.
2. Run the notebook cells in order.
3. When prompted, upload `retail_store_inventory.csv`.
4. The notebook trains all models, prints the comparison and downloads the outputs.

**Requirements:** Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn, joblib

## Output Files

| File | Description |
|---|---|
| `Fashion_Sales_Best_Model.pkl` | Trained model pipeline (saved with joblib) |
| `Fashion_Sales_Model_Comparison.csv` | MAE, RMSE and R² of every model |
| `Fashion_Sales_Predictions.csv` | Actual vs predicted sales on the test set |

## Repository Contents

| File | Description |
|---|---|
| `Fashion_Sales_Prediction_System.ipynb` | Complete project notebook |
| `Fashion_Sales_Prediction_System_Report.docx` | Project report |
| `Fashion_Sales_Prediction_Presentation.pptx` | Presentation slides |
| `README.md` | This file |

## References

- Dataset: `retail_store_inventory.csv` (Kaggle)
- Scikit-learn: https://scikit-learn.org/stable/
- Pandas: https://pandas.pydata.org/docs/
- Matplotlib: https://matplotlib.org/ and Seaborn: https://seaborn.pydata.org/
