# California House Price – Feature Engineering, Model Optimization & Comparison

**Author:** Jewel Kariya  
AI & ML Internship – Task 2. Builds on Task 1 (linear-regression baseline): proper preprocessing, several regression models,
overfitting analysis, feature engineering, hyper-parameter tuning and justified model selection.

## Results (20% test set)

| Stage | Best model | Test R² | Test RMSE |
|---|---|---|---|
| Task 1 baseline | Linear Regression | 0.576 | 0.746 |
| Required 3 models | Decision Tree (depth 5) | 0.600 | 0.724 |
| + Feature engineering | Gradient Boosting | 0.844 | 0.452 |
| + Tuning (**final model**) | **Gradient Boosting** | **0.854** | **0.438** |

The final model's average error (MAE) is about **$28k**, versus about $53k for the Task 1 baseline.
RMSE/MAE are in units of $100,000.

![Final model](outputs/fig_final_model.png)

## What was done
1. Split first, then **scale inside a Pipeline** (no data leakage)
2. Compared **Linear Regression, Ridge, Decision Tree** (required) + Random Forest and Gradient Boosting (extra)
3. Showed **overfitting** (train vs. test score by tree depth)
4. Added 8 **engineered features** (bedroom ratio, rooms per person, log population, distances to big cities)
5. **Tuned** every model with 5-fold cross-validated grid search
6. Selected the model with the lowest CV RMSE, evaluated it once on the test set, and saved it with `joblib`

## Files
```
├── AI_ML_Task2_Model_Comparison.ipynb   # main notebook
├── Task2_Report.pdf                     # 2-page report
├── features.py                          # feature-engineering function (needed to load the saved model)
├── make_report.py                       # rebuilds the PDF from the notebook results
├── outputs/                             # best_model.joblib, model_comparison.csv, results.json, figures
├── data/housing.csv                     # CSV fallback dataset
└── requirements.txt
```

## Run
```bash
pip install -r requirements.txt
jupyter notebook AI_ML_Task2_Model_Comparison.ipynb      # run all cells (about 2-5 minutes)
python make_report.py                                    # optional: rebuild the PDF
```

Use the saved model (it accepts the 8 raw columns):
```python
import joblib, pandas as pd
model = joblib.load("outputs/best_model.joblib")          # run from the repo folder (features.py must be importable)
house = pd.DataFrame([{"MedInc": 5, "HouseAge": 20, "AveRooms": 5.5, "AveBedrms": 1.1,
                       "Population": 1200, "AveOccup": 3, "Latitude": 34.05, "Longitude": -118.25}])
print(model.predict(house)[0] * 100000)
```
