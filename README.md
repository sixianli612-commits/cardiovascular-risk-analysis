# 🫀 Cardiovascular Risk Factor Analysis

Logistic regression model to identify and quantify predictors of cardiovascular disease, built with Python and scikit-learn on the UCI Heart Disease dataset.

---

## Overview

This project explores which clinical features most strongly predict the presence of cardiovascular disease using a binary logistic regression classifier. The workflow covers exploratory data analysis, model training with cross-validation, and visual interpretation of results.

**Dataset:** [UCI Heart Disease (Cleveland)](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) — 303 patients, 13 features  
**Task:** Binary classification — disease present vs. absent  
**Model AUC:** ~0.92 on held-out test set

---

## Key Findings

| Risk Factor | Direction | Interpretation |
|---|---|---|
| Number of major vessels (fluoroscopy) | ↑ risk | Strongest predictor; blocked vessels indicate disease |
| ST depression (exercise ECG) | ↑ risk | Myocardial ischemia marker |
| Exercise-induced angina | ↑ risk | Chest pain during exertion signals reduced blood flow |
| Chest pain type | ↑ risk | Asymptomatic type paradoxically linked to higher disease rate |
| Max heart rate achieved | ↓ risk | Higher capacity inversely associated with disease |
| Age / Sex | Moderate ↑ | Older males at elevated baseline risk |

---

## Project Structure

```
cardiovascular-risk-analysis/
│
├── cardiovascular_risk_analysis.ipynb   # Main analysis notebook
├── requirements.txt                     # Python dependencies
└── README.md
```

Figures are saved to the working directory when the notebook is run:

| File | Description |
|---|---|
| `fig1_distributions.png` | KDE plots — continuous features by disease status |
| `fig2_correlation.png` | Feature correlation heatmap |
| `fig3_categorical.png` | Disease prevalence across categorical variables |
| `fig4_evaluation.png` | Confusion matrix + ROC curve |
| `fig5_coefficients.png` | Model coefficients (feature importance) |
| `fig6_probability_dist.png` | Predicted probability distributions by true class |

---

## Quickstart

### Option 1 — Google Colab (recommended, no setup needed)

1. Open the notebook in Colab: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
2. Run all cells — the dataset is fetched automatically

### Option 2 — Local

```bash
git clone https://github.com/YOUR_USERNAME/cardiovascular-risk-analysis.git
cd cardiovascular-risk-analysis
pip install -r requirements.txt
jupyter notebook cardiovascular_risk_analysis.ipynb
```

---

## Methods

**Preprocessing**
- StandardScaler applied to all features before model fitting
- Stratified 80/20 train-test split

**Model**
- `sklearn.linear_model.LogisticRegression` with L2 regularization (`C=1.0`)
- 5-fold cross-validation on training set for unbiased AUC estimate

**Evaluation**
- ROC-AUC, precision, recall, F1
- Confusion matrix on held-out test set
- Coefficient plot for feature-level interpretation
- Probability distribution plot to assess model calibration and separation

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

Install all: `pip install -r requirements.txt`

---

## Limitations & Next Steps

- Small single-center dataset (n=303); external validation needed before clinical use
- Logistic regression assumes linearity; non-linear models (XGBoost, Random Forest) may capture more complex interactions
- Future: SHAP values for patient-level explainability; threshold tuning to minimize false negatives

---

## References

- Detrano, R. et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology.
- UCI Machine Learning Repository — [Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
