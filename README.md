# Sleep Disorder Prediction Using Lifestyle & Health Indicators

Predicts sleep disorder diagnosis (None, Insomnia, or Sleep Apnea) from lifestyle and physiological features using multi-class classification. Includes statistical hypothesis testing, cross-validated model evaluation, SHAP interpretability analysis, and an honest data leakage investigation.

---

## Dataset

**Source:** [Sleep Health and Lifestyle Dataset — Kaggle](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)  
**Size:** 374 rows × 13 columns (included as `Sleep_health_and_lifestyle_dataset.csv`)  
**Features:** Age, Gender, Occupation, Sleep Duration, Quality of Sleep, Physical Activity Level, Stress Level, BMI Category, Blood Pressure, Heart Rate, Daily Steps  
**Target classes:** None (58.6%) · Insomnia (20.6%) · Sleep Apnea (20.9%)

---

## Approach

1. **EDA** — class distribution, correlation heatmap, feature histograms, pairplot by class
2. **Statistical testing** — Kruskal-Wallis H-test per feature, Chi-Square for BMI Category, to validate which features differ significantly across disorder groups before modeling
3. **Preprocessing** — Blood Pressure string split → SystolicBP/DiastolicBP, label encoding, one-hot encoding, StandardScaler (fit on train only)
4. **Data leakage check** — feature-target correlation analysis; explains the inflated single-split accuracy
5. **Modeling** — Logistic Regression, Random Forest, Gradient Boosting, XGBoost with RandomizedSearchCV tuning; `class_weight='balanced'` applied throughout
6. **Evaluation** — stratified 5-fold CV (mean ± std), confusion matrices, classification reports, ROC curves
7. **Interpretability** — Random Forest Gini importance + SHAP summary and per-class beeswarm plots
8. **Error analysis** — misclassification breakdown by class pair

---

## Models Compared

| Model | 5-Fold CV Accuracy | Macro F1 (CV) |
|---|---|---|
| Logistic Regression | 0.9010 ± 0.0385 | 0.8831 ± 0.0447 |
| Random Forest | 0.8984 ± 0.0400 | 0.8745 ± 0.0454 |
| **Gradient Boosting** | **0.9145 ± 0.0298** | **0.8899 ± 0.0394** |
| XGBoost (tuned) | 0.9011 ± 0.0409 | 0.8699 ± 0.0596 |

**Best model (by CV stability):** Gradient Boosting — 0.9145 ± 0.0298 accuracy.

> Note: A single-split test accuracy of 0.987 was observed but is not the headline result. With n=75 test samples, single-split estimates are high-variance. 5-fold CV on the full dataset is the reliable generalization estimate.

### Why didn't tuned XGBoost win?

Despite hyperparameter tuning via `RandomizedSearchCV`, XGBoost (0.9011 ± 0.0409) did not
outperform Gradient Boosting (0.9145 ± 0.0298). This is expected given the constraints:

- **Limited search budget:** `n_iter=20` with `cv=3` explores only a small slice of
  XGBoost's large hyperparameter space.
- **Small data:** with ~299 training rows split 3 ways, each validation fold holds only
  ~100 samples, making the tuning signal noisy.
- **XGBoost's variance on small datasets:** without a wider search, XGBoost tends to overfit
  the training folds rather than generalize better than Gradient Boosting's defaults.

The takeaway: on small datasets, a more aggressively tuned model is not automatically the
better choice. Cross-validated stability (Gradient Boosting's lower std) is a more reliable
selection criterion here than peak single-split accuracy.

---

## Key Findings

- **BMI Category** is the strongest predictor (Chi-Square: χ²=247, p=1.8×10⁻⁵⁰), followed by **SystolicBP**, **Physical Activity Level**, and **Sleep Duration** (top features by SHAP)
- **All numeric features tested differ significantly across disorder groups** (Kruskal-Wallis): Physical Activity Level (H=70.4, p=5.1×10⁻¹⁶), Sleep Duration (H=43.9, p=2.9×10⁻¹⁰), Heart Rate (H=37.3, p=8.0×10⁻⁹), Stress Level (H=10.0, p=6.6×10⁻³)
- **Error pattern:** Misclassifications concentrate at the Insomnia ↔ Sleep Apnea boundary — the two classes with the most overlapping physiological profiles. The model rarely predicts 'None' for a true disorder case
- **Dataset is likely synthetic:** The extreme statistical separation between BMI/Blood Pressure and the target label is atypical of real clinical data, which explains model accuracy higher than expected for 374 rows

![Feature Importance](feature_importance.png)

---

## Limitations

- Small dataset (~374 rows); cross-validated std of ±3–4% spans a meaningful performance range
- Dataset is likely synthetically generated — results should not be interpreted as clinically validated
- No external validation on independent clinical populations
- Missing clinically important features (polysomnography, medications, comorbidities)

---

## How to Run

```bash
git clone https://github.com/christinexu05/sleep-disorder-prediction.git
cd sleep-disorder-prediction
pip install -r requirements.txt
jupyter notebook sleep_disorder_prediction.ipynb
```

The dataset CSV is included in the repository. No Kaggle API credentials required.

---

## Tech Stack

Python · Pandas · NumPy · Scikit-Learn · XGBoost · SHAP · SciPy · Matplotlib · Seaborn
