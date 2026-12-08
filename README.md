# Water Quality Prediction and Analysis

VOIS AICTE Batch 2 (2026-2027) Major Project

Predicts whether a water sample is potable (`Potability` = 1) or not (0) from nine chemical and physical measurements, compares several classification models, and reports honestly what the results can and cannot tell us.

## Dataset

`water_potability.csv`: 3,276 samples, 9 features plus the `Potability` label.

| Feature | Notes |
|---|---|
| ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity | Numeric water measurements |
| Potability | 1 = potable (1,278 samples, 39%), 0 = non-potable (1,998 samples, 61%) |

Missing values: `ph` (491), `Sulfate` (781), `Trihalomethanes` (162). No duplicate rows.

## Approach

1. Inspect and clean the data
2. Visualise class balance, distributions, correlations and WHO/EPA reference limits
3. Stratified 80/20 train/test split
4. scikit-learn pipelines with median imputation (and scaling for Logistic Regression), so no test data leaks into training
5. Train Logistic Regression, Decision Tree and Random Forest
6. Evaluate with accuracy, precision, recall, F1, ROC-AUC and confusion matrices
7. Extra checks: class weighting, hyperparameter tuning, KNN and indicator imputation, gradient boosting, permutation importance and a precision-first threshold
8. Sample prediction and saved models

## Results (test set, 656 samples)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always non-potable) | 0.610 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.610 | 0.000 | 0.000 | 0.000 |
| Decision Tree | 0.636 | 0.589 | 0.219 | 0.319 |
| **Random Forest** | **0.674** | **0.662** | **0.336** | **0.446** |
| Random Forest (balanced class weights) | 0.639 | 0.546 | 0.438 | 0.486 |

Key findings:

- Random Forest is the best model, with ROC-AUC 0.665 (0.5 = chance).
- Accuracy alone is misleading: always predicting "non-potable" already scores 61%.
- Permutation importance shows `Sulfate` and `ph` carry the most signal; `Turbidity`, `Conductivity` and `Organic_carbon` add almost nothing.
- Tuning, KNN imputation and gradient boosting did **not** beat the simple Random Forest.

## Limitations

- **Weak signal.** No feature has |correlation| above 0.04 with potability, and the classes overlap heavily. The best model finds only about one third of potable samples.
- **Label quality.** 518 of the 1,278 potable-labelled samples have pH outside 6.5-8.5, and 1,242 exceed 4 mg/L chloramines (US EPA limit). The labels do not follow standard drinking-water rules, which limits any model.
- **Missing data types.** There are no microbiological indicators (e.g. E. coli) or heavy-metal measurements, and the data source and sampling method are unknown.
- **Not a safety test.** These models are a learning and screening aid. A "potable" prediction is not proof that water is safe, and does not replace laboratory testing.

## Project structure

```
water_quality_project/
├── Water_Quality_Prediction_Final.ipynb   # full notebook with an explanation after each step
├── water_potability.csv                   # dataset
├── model_comparison.csv                   # results table
├── model_comparison_balanced.csv          # results with balanced class weights
├── models/                                # saved pipelines (.joblib)
└── figures/                               # charts used in the notebook
```

## How to run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook Water_Quality_Prediction_Final.ipynb
```

Keep `water_potability.csv` in the same folder as the notebook, then run all cells.

To load a saved model and predict:

```python
import joblib, pandas as pd
model = joblib.load("models/random_forest.joblib")
sample = pd.DataFrame([{"ph": 7.0, "Hardness": 190.0, "Solids": 20000.0, "Chloramines": 7.0,
                        "Sulfate": 330.0, "Conductivity": 420.0, "Organic_carbon": 14.0,
                        "Trihalomethanes": 66.0, "Turbidity": 4.0}])
print(model.predict_proba(sample)[0, 1])   # probability of potable
```

## Tech stack

Python 3, Jupyter Notebook, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib

## Author

Rahul Kumar, IIT Guwahati
