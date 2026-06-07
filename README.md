# Heart Attack Risk Prediction — Linear & Logistic Regression

A complete machine learning project that predicts **heart attack risk** from patient health and lifestyle data. The work moves from exploratory data analysis through preprocessing and feature engineering, then applies **linear regression** (including a from-scratch gradient descent implementation), **Ridge/Lasso regularization**, and finally **logistic regression** for the binary classification task.

The main deliverable is an interactive Jupyter notebook (`Linear_Regression.ipynb`) with automated grading via [Otter Grader](https://otter-grader.readthedocs.io/).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset Description](#dataset-description)
3. [Theoretical Background](#theoretical-background)
4. [How Theory Was Applied in This Project](#how-theory-was-applied-in-this-project)
5. [Project Structure & Navigation Guide](#project-structure--navigation-guide)
6. [End-to-End Workflow (Q1–Q17)](#end-to-end-workflow-q1q17)
7. [Key Results & Findings](#key-results--findings)
8. [Getting Started](#getting-started)
9. [Running the Notebook & Tests](#running-the-notebook--tests)
10. [Dependencies](#dependencies)
11. [Design Decisions & Lessons Learned](#design-decisions--lessons-learned)
12. [Future Improvements](#future-improvements)

---

## Project Overview

### What this project does

| Phase | What you built |
|-------|----------------|
| **Data exploration** | Loaded and inspected 8,763 patient records; profiled dtypes, missing values, and target distribution |
| **Visualization** | Plotted target balance, age/cholesterol vs. risk, and BMI–cholesterol relationships |
| **Feature engineering** | Target-encoded `Country`; one-hot encoded low-cardinality categoricals; split blood pressure into systolic/diastolic |
| **Preprocessing** | 80/20 train–test split; selective `StandardScaler` on continuous features only |
| **Linear models** | sklearn `LinearRegression`, custom gradient descent, Ridge (L2), and Lasso (L1) |
| **Classification** | `LogisticRegression` with accuracy, precision, and recall |

### Why linear regression on a binary target?

The target (`Heart Attack Risk`: 0 or 1) is inherently a **classification** problem. This project deliberately uses **ordinary least squares (OLS) linear regression first** as a teaching step — to understand the loss function, coefficients, and limitations — before switching to **logistic regression**, which is the statistically appropriate model for binary outcomes.

---

## Dataset Description

**File:** `heart_attack_prediction_dataset.csv`

| Property | Value |
|----------|-------|
| Rows | 8,763 |
| Columns | 26 |
| Target | `Heart Attack Risk` (0 = no risk, 1 = at risk) |
| Missing values | None (all columns have 0 nulls) |

### Target distribution

| Class | Count (approx.) | Proportion |
|-------|-----------------|------------|
| 0 (No risk) | ~5,624 | ~64.2% |
| 1 (At risk) | ~3,139 | ~35.8% |

The dataset is **moderately imbalanced** — more patients are labeled as not at risk.

### Feature categories

| Category | Columns |
|----------|---------|
| **Identifiers** | `Patient ID` |
| **Demographics** | `Age`, `Sex`, `Income`, `Country`, `Continent`, `Hemisphere` |
| **Vitals & labs** | `Cholesterol`, `Blood Pressure`, `Heart Rate`, `BMI`, `Triglycerides` |
| **Lifestyle** | `Smoking`, `Obesity`, `Alcohol Consumption`, `Exercise Hours Per Week`, `Diet`, `Sedentary Hours Per Day`, `Physical Activity Days Per Week`, `Sleep Hours Per Day` |
| **Medical history** | `Diabetes`, `Family History`, `Previous Heart Problems`, `Medication Use`, `Stress Level` |
| **Target** | `Heart Attack Risk` |

### Data types at load time

- **Numeric (int/float):** `Age`, `Cholesterol`, `Heart Rate`, binary flags (`Diabetes`, `Smoking`, etc.), `Exercise Hours Per Week`, `BMI`, etc.
- **Categorical (object):** `Patient ID`, `Sex`, `Blood Pressure`, `Diet`, `Country`, `Continent`, `Hemisphere`

---

## Theoretical Background

### 1. Simple & Multiple Linear Regression

Linear regression models a continuous response \(y\) as a weighted sum of features plus a bias:

\[
\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_p x_p = \mathbf{X}\boldsymbol{\beta}
\]

**Ordinary Least Squares (OLS)** finds coefficients that minimize the **Mean Squared Error (MSE)**:

\[
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
\]

**R² (coefficient of determination)** measures how much variance in \(y\) is explained by the model:

\[
R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}
\]

- \(R^2 = 1\): perfect fit
- \(R^2 = 0\): model explains no more variance than predicting the mean
- \(R^2 < 0\): model performs worse than the mean baseline (common when applying linear regression to poorly suited problems, such as binary classification)

### 2. Gradient Descent

When datasets are large or closed-form solutions are expensive, **gradient descent** iteratively updates parameters:

\[
\boldsymbol{\beta} \leftarrow \boldsymbol{\beta} - \alpha \cdot \nabla_{\boldsymbol{\beta}} \text{MSE}
\]

Where:
- \(\alpha\) = learning rate
- Gradients for MSE loss:
  - \(\frac{\partial}{\partial \mathbf{w}} \text{MSE} = \frac{2}{n} \mathbf{X}^T (\hat{\mathbf{y}} - \mathbf{y})\)
  - \(\frac{\partial}{\partial b} \text{MSE} = \frac{2}{n} \sum (\hat{y}_i - y_i)\)

The loss should **monotonically decrease** (with a well-chosen learning rate), demonstrating **convergence** toward a minimum.

### 3. Regularization (Ridge & Lasso)

Unregularized linear regression can **overfit** or suffer from **multicollinearity** (correlated features inflating coefficient variance).

| Method | Penalty | Loss function | Effect |
|--------|---------|---------------|--------|
| **Ridge (L2)** | \(\lambda \sum \beta_j^2\) | MSE + L2 penalty | Shrinks coefficients toward zero; keeps all features |
| **Lasso (L1)** | \(\lambda \sum \|\beta_j\|\) | MSE + L1 penalty | Can zero out coefficients → **feature selection** |

**When to prefer each:**
- **L1 (Lasso):** High-dimensional data, sparse solutions, automatic feature selection
- **L2 (Ridge):** Correlated predictors, when you want to retain all features with shared importance

### 4. Logistic Regression (Binary Classification)

For binary targets, logistic regression models the **probability** of class 1:

\[
P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{x}^T \boldsymbol{\beta}) = \frac{1}{1 + e^{-\mathbf{x}^T \boldsymbol{\beta}}}
\]

Where \(\sigma\) is the **sigmoid function**, mapping any real value to \((0, 1)\).

Instead of MSE, it minimizes **log loss (cross-entropy)**:

\[
\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]
\]

**Evaluation metrics used:**
- **Accuracy:** fraction of correct predictions
- **Precision:** of predicted positives, how many are truly positive
- **Recall:** of actual positives, how many were correctly identified

### 5. Feature Engineering Concepts Used

| Technique | Purpose | Used on |
|-----------|---------|---------|
| **One-hot encoding** | Convert categoricals to binary columns | `Sex`, `Diet`, `Continent`, `Hemisphere` |
| **Drop-first** | Avoid dummy variable trap / multicollinearity | All one-hot encoded columns |
| **Target encoding** | Encode high-cardinality categoricals with target statistics | `Country` (via out-of-fold smoothing) |
| **Feature splitting** | Extract numeric sub-features | `Blood Pressure` → `Systolic`, `Diastolic` |
| **Standardization** | Zero mean, unit variance for comparable scales | 11 continuous columns only |

### 6. Data Leakage Prevention

Several steps explicitly prevent **data leakage** (test information influencing training):

1. **Train–test split before scaling** — scaler `fit` only on `X_train`
2. **Out-of-fold target encoding** — country means computed within K-fold training folds, not on the full dataset at once
3. **Dropping identifiers** — `Patient ID` and raw `Country` excluded from feature matrix `X`

---

## How Theory Was Applied in This Project

### Linear regression as a baseline (Q12)

```python
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)
```

**Result:** MSE ≈ 0.2311, R² ≈ -0.0052

**Interpretation:** Negative R² confirms that treating a binary label as a continuous variable is a poor fit. Predictions can fall outside [0, 1], and MSE is not the right objective for classification. This motivates logistic regression in Q17.

### Gradient descent from scratch (Q13–Q14)

A custom `SimpleLinearRegressionGD` class implements:
- Zero initialization of weights and bias
- Forward pass: \(\hat{y} = Xw + b\)
- MSE loss computation
- Gradient updates over 1,000 iterations
- Loss history tracking and convergence plot

**Learning rate used:** `0.0000001` (very small, required because scaled features still produce stable gradients over 30 dimensions)

The convergence plot shows MSE decreasing from ~0.358 → ~0.232, mirroring the sklearn baseline.

### Regularization comparison (Q15–Q16)

```python
ridge_model = Ridge(alpha=1.0)   # L2
lasso_model = Lasso(alpha=0.1)   # L1
```

| Model | Test MSE |
|-------|----------|
| OLS Linear Regression | 0.2311 |
| Ridge (L2, α=1.0) | 0.2311 |
| Lasso (L1, α=0.1) | 0.2298 |

Lasso achieves marginally lower MSE here, but all three perform similarly poorly on this binary-as-continuous task — reinforcing that the modeling approach, not just regularization, needs to change.

### Logistic regression for classification (Q17)

```python
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)
```

| Metric | Value |
|--------|-------|
| Accuracy | ~0.642 |
| Precision | 0.0 |
| Recall | 0.0 |

**Interpretation:** Accuracy near the majority-class baseline (~64%) with zero precision/recall suggests the model may be predicting only the majority class (0). This is a common issue with imbalanced data and default decision thresholds — a point for future improvement (class weights, threshold tuning, F1-score).

### Preprocessing pipeline (Q9–Q11)

The final feature matrix after all transformations:

| Step | Action |
|------|--------|
| Target encode | `Country` → `Country_encoded` |
| One-hot encode | `Sex`, `Diet`, `Continent`, `Hemisphere` with `drop_first=True` |
| Split BP | `Blood Pressure` → `Systolic`, `Diastolic` |
| Drop from X | `Heart Attack Risk`, `Patient ID`, `Country` |
| Scale (train only) | 11 continuous columns via `StandardScaler` |
| Keep unscaled | Binary flags, one-hot dummies, `Country_encoded`, `Systolic`, `Diastolic` |

**Final shapes:**
- `X_train`: (7,010 × 30)
- `X_test`: (1,753 × 30)

---

## Project Structure & Navigation Guide

```
Linear Regression/
│
├── README.md                              ← You are here — project documentation
├── Linear_Regression.ipynb                ← Main notebook: all analysis & modeling (Q1–Q17)
├── heart_attack_prediction_dataset.csv    ← Raw dataset (8,763 patients × 26 features)
│
└── tests/                                 ← Otter Grader autograder test definitions
    ├── q1.py                              ← Tests: DataFrame load, shape (8763, 26), key columns
    ├── q2.py                              ← Tests: first_five_rows shape and content
    ├── q3.py                              ← Tests: column_types Series matches df.dtypes
    ├── q4.py                              ← Tests: missing_counts, dropna, no nulls remain
    ├── q9.py                              ← Tests: one-hot encoding, dummy column counts
    ├── q10.py                             ← Tests: 80/20 split, no leakage, target excluded
    └── q11.py                             ← Tests: StandardScaler, scaled vs unscaled columns
```

### How to navigate as a visitor

#### If you want to understand the **full story** → start here

Open `Linear_Regression.ipynb` and run cells **top to bottom**. The notebook is structured as a linear assignment with 17 questions (Q1–Q17), each building on the previous step.

#### If you want to see the **raw data** first

Open `heart_attack_prediction_dataset.csv` in any spreadsheet tool or:

```python
import pandas as pd
df = pd.read_csv("heart_attack_prediction_dataset.csv")
df.head()
```

#### If you want to verify **grading requirements**

Each graded question has a corresponding file in `tests/`. For example:
- Completed Q1? → `grader.check("q1")` runs assertions in `tests/q1.py`
- Completed Q11? → `tests/q11.py` verifies scaler behavior, binary columns untouched, etc.

#### If you want to find a **specific topic** in the notebook

| Topic | Notebook section |
|-------|------------------|
| Data loading & inspection | Q1–Q4 |
| EDA & visualizations | Q5–Q8 |
| Target encoding (Country) | Between Q8 and Q9 |
| Categorical encoding | Q9 |
| Train/test split & scaling | Q10–Q11 |
| sklearn Linear Regression | Q12 |
| Gradient descent from scratch | Q13–Q14 |
| Ridge & Lasso | Q15–Q16 |
| Logistic Regression | Q17 |

#### Files you can ignore

- `.OTTER_LOG` — internal Otter Grader log file (not part of the analysis)

---

## End-to-End Workflow (Q1–Q17)

### Phase 1: Data Loading & Inspection (Q1–Q4)

| Question | Task | Key variables |
|----------|------|---------------|
| **Q1** | Load CSV into `df` | `df` — shape `(8763, 26)` |
| **Q2** | Display first 5 rows | `first_five_rows` |
| **Q3** | Store column data types | `column_types = df.dtypes` |
| **Q4** | Check & handle missing values | `missing_counts = df.isnull().sum()`; `df.dropna()` |

### Phase 2: Exploratory Data Analysis (Q5–Q8)

| Question | Visualization | Key observation |
|----------|---------------|-----------------|
| **Q5** | Count plot of `Heart Attack Risk` | Class imbalance: ~64% no risk, ~36% at risk |
| **Q6** | Box plot: Age vs. Heart Attack Risk | Very slight age increase in at-risk group; not substantial |
| **Q7** | Box plot: Cholesterol vs. Heart Attack Risk | Negligible difference between groups; some outliers present |
| **Q8** | Scatter plot: BMI vs. Cholesterol (colored by risk) | Explores relationship between two continuous health metrics |

### Phase 3: Feature Engineering (Q8.5–Q9)

**Target encoding for `Country`** (provided in notebook):
- High-cardinality categorical (many unique countries)
- Replaced with smoothed mean heart attack risk per country
- Computed with **5-fold out-of-fold encoding** to prevent leakage

| Question | Task |
|----------|------|
| **Q9** | One-hot encode `Sex`, `Diet`, `Continent`, `Hemisphere` with `drop_first=True` |

**New dummy columns created:**
- `Sex_Male`
- `Diet_Healthy`, `Diet_Unhealthy`
- `Continent_Asia`, `Continent_Australia`, `Continent_Europe`, `Continent_North America`, `Continent_South America`
- `Hemisphere_Southern Hemisphere`

### Phase 4: Model Preparation (Q10–Q11)

| Question | Task |
|----------|------|
| **Q10** | Split `Blood Pressure` → `Systolic`, `Diastolic`; define `X` and `y`; 80/20 `train_test_split` |
| **Q11** | `StandardScaler` on 11 continuous columns; fit on train, transform both sets |

**Columns scaled:**
`Age`, `Cholesterol`, `Heart Rate`, `Exercise Hours Per Week`, `Sedentary Hours Per Day`, `Income`, `BMI`, `Triglycerides`, `Physical Activity Days Per Week`, `Sleep Hours Per Day`, `Stress Level`

**Columns NOT scaled:** Binary indicators (0/1), one-hot dummies, `Country_encoded`, `Systolic`, `Diastolic`

### Phase 5: Linear Regression & Regularization (Q12–Q16)

| Question | Task |
|----------|------|
| **Q12** | Train `LinearRegression`; report MSE and R² |
| **Q13** | Implement `SimpleLinearRegressionGD` class |
| **Q14** | Train GD model; plot MSE convergence |
| **Q15** | Train `Ridge` and `Lasso`; report MSE |
| **Q16** | Written discussion: L1 vs L2 trade-offs |

### Phase 6: Logistic Regression (Q17)

| Question | Task |
|----------|------|
| **Q17** | Train `LogisticRegression`; report accuracy, precision, recall |

---

## Key Results & Findings

### Model performance summary

| Model | Metric | Value | Notes |
|-------|--------|-------|-------|
| Linear Regression (sklearn) | MSE | 0.2311 | Poor — wrong loss for binary target |
| Linear Regression (sklearn) | R² | -0.0052 | Worse than predicting the mean |
| Gradient Descent (scratch) | Final training MSE | ~0.2319 | Converges similarly to sklearn |
| Ridge (α=1.0) | Test MSE | 0.2311 | L2 regularization, no improvement |
| Lasso (α=0.1) | Test MSE | 0.2298 | Slight improvement via L1 sparsity |
| Logistic Regression | Accuracy | ~0.642 | Near majority-class baseline |
| Logistic Regression | Precision | 0.0 | Model may not predict positives |
| Logistic Regression | Recall | 0.0 | No true positives captured |

### EDA insights

1. **Class imbalance** — The dataset has more non-risk patients; accuracy alone can be misleading.
2. **Age** — At-risk patients show only a marginally higher median age; age alone is not a strong separator in this data.
3. **Cholesterol** — Distributions overlap heavily between risk groups; differences are minimal.
4. **No missing data** — The pipeline did not need imputation; all 8,763 rows were retained.

---

## Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Installation

```bash
# Clone the repository (after pushing to GitHub)
git clone https://github.com/<your-username>/linear-regression-heart-attack.git
cd linear-regression-heart-attack

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn otter-grader jupyter
```

### Launch the notebook

```bash
jupyter notebook Linear_Regression.ipynb
```

Run all cells sequentially. Graded checkpoints (`grader.check("qN")`) validate your work at Q1, Q2, Q3, Q4, Q9, Q10, and Q11.

---

## Running the Notebook & Tests

### Otter Grader integration

The notebook initializes Otter at the top:

```python
import otter
grader = otter.Notebook()
```

After completing each graded question, run:

```python
grader.check("q1")   # Replace q1 with q2, q3, q4, q9, q10, or q11
```

### What each test file validates

| Test file | Points | Validates |
|-----------|--------|-----------|
| `tests/q1.py` | 2 | `df` is a DataFrame with shape `(8763, 26)` and required columns |
| `tests/q2.py` | 2 | `first_five_rows` matches `df.iloc[:5]` |
| `tests/q3.py` | 3 | `column_types` equals `df.dtypes`; key columns are numeric |
| `tests/q4.py` | 3 | `missing_counts` correct; `df` has zero nulls after `dropna` |
| `tests/q9.py` | 3 | One-hot columns created; original categoricals removed |
| `tests/q10.py` | 3 | 80/20 split; disjoint indices; target not in `X` |
| `tests/q11.py` | 3 | `StandardScaler` applied correctly; binary columns unscaled |

**Total autograded points:** 19 (Q5–Q8, Q12–Q17 are evaluated manually or by inspection)

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations, gradient descent |
| `pandas` | Data loading, manipulation, feature engineering |
| `matplotlib` | Plotting (loss convergence) |
| `seaborn` | Statistical visualizations (count/box/scatter plots) |
| `scikit-learn` | `train_test_split`, `StandardScaler`, `LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression`, metrics |
| `otter-grader` | Automated notebook testing |
| `jupyter` | Interactive notebook environment |

---

## Design Decisions & Lessons Learned

### 1. Selective scaling
Only continuous features with varying ranges are standardized. Binary and one-hot features are left as 0/1 because scaling them would destroy their interpretability and provide no benefit.

### 2. Drop-first in one-hot encoding
Dropping the first category per feature avoids the **dummy variable trap** — perfect multicollinearity among encoded columns that would make OLS coefficients unstable.

### 3. Target encoding for high-cardinality `Country`
One-hot encoding ~50+ countries would explode feature dimensionality. Target encoding captures country-level risk patterns compactly, with out-of-fold computation preventing leakage.

### 4. Linear regression on binary targets — intentional limitation
The negative R² is not a bug; it demonstrates why **classification requires different models and metrics**. Logistic regression uses sigmoid + cross-entropy, which respects the binary nature of the outcome.

### 5. Class imbalance affects logistic regression
With ~64% class 0, a model predicting all zeros achieves ~64% accuracy — exactly what we observe. Future work should address this with `class_weight='balanced'`, SMOTE, or threshold optimization.

### 6. Blood pressure as two numeric features
`"158/88"` string format is split into `Systolic` and `Diastolic` floats, making the information usable by regression models.

---

## Future Improvements

- [ ] Add `class_weight='balanced'` to logistic regression
- [ ] Report F1-score, ROC-AUC, and confusion matrix
- [ ] Hyperparameter tuning for Ridge/Lasso alpha via cross-validation
- [ ] Feature importance analysis (Lasso coefficients, logistic regression coefficients)
- [ ] Cross-validation instead of single train/test split
- [ ] Add `requirements.txt` and pin dependency versions
- [ ] Remove `Country` column from features after target encoding (currently dropped in Q10)
- [ ] Try polynomial features or interaction terms for non-linear relationships

---

## Author

**Ahsan Khan**

Machine Learning / Data Science project — Linear Regression, Regularization, and Logistic Regression applied to heart attack risk prediction.

---

## License

This project is shared for educational and portfolio purposes. The dataset is included for analysis within this repository.
