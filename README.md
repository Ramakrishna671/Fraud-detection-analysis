# **Fraud Detection Analysis**

## 📌 Project Overview

This project performs **Exploratory Data Analysis (EDA)** and preliminary investigation on the **PaySim synthetic mobile money transaction dataset** to support the development of fraud detection models.

The analysis focuses on understanding:

* Data structure and quality
* Fraud patterns
* Feature behavior
* Class imbalance
* Temporal trends

This groundwork helps in building effective machine learning models for fraud detection.

---

## 📂 Project Files

| File          | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `Code.ipynb`  | Jupyter Notebook containing full analysis and visualizations |
| `Dataset.csv` | PaySim synthetic transaction dataset                         |

---

## 🔗 Important Notebook Objects

| Variable            | Description                      |
| ------------------- | -------------------------------- |
| `df`                | Main pandas DataFrame            |
| `target`            | Fraud label column (`isFraud`)   |
| `selected_features` | Features used for pairwise plots |
| `df['hour']`        | Time feature derived from `step` |
| `fraud_by_hour`     | Hourly fraud rate series         |

---

## ⚙️ Environment & Dependencies

### Requirements

* Python 3.8 or higher
* pandas
* numpy
* matplotlib
* seaborn
* jupyterlab / notebook

### Installation

```bash
pip install pandas numpy matplotlib seaborn jupyterlab
```

---

## ▶️ How to Run the Project

1. Open the project folder.
2. Start Jupyter Lab:

```bash
jupyter lab
```

3. Open `Code.ipynb`.
4. Make sure `Dataset.csv` is in the same directory.
5. Run all cells from top to bottom.

---

## 📊 Notebook Workflow (Step-by-Step Analysis)

### 1. Imports and Setup

* Imported standard libraries:

  * os, zipfile, Path
  * numpy, pandas
  * matplotlib, seaborn
  * Counter

---

### 2. Load Dataset

* Loaded CSV file using:

```python
pd.read_csv("Dataset.csv")
```

* Stored in `df`.

---

### 3. Initial Inspection

* Checked:

  * First rows: `df.head()`
  * Shape: `df.shape`
  * Data types: `df.info()`
  * Summary statistics: `df.describe()`

---

### 4. Identify Target and Features

* Target variable: `isFraud`
* Identified:

  * Numerical features
  * Categorical features

---

### 5. Missing Value Analysis

* Checked missing values:

```python
df.isnull().sum()
```

* Verified data completeness.

---

### 6. Class Imbalance Analysis

* Counted fraud vs non-fraud samples.
* Plotted distribution using `sns.countplot`.
* Observed severe class imbalance.

---

### 7. Numeric Feature Analysis

* Analyzed:

  * Descriptive statistics
  * Histograms
  * Boxplots
* Identified skewness and outliers.

---

### 8. Correlation Analysis

* Computed correlation matrix.
* Visualized using heatmap.
* Identified relationships between numerical variables.

---

### 9. Categorical Feature Analysis

* Calculated value counts and percentages.
* Observed dominant transaction categories.

---

### 10. Transaction Type vs Fraud

* Grouped by transaction type.
* Calculated fraud rate:

```python
df.groupby("type")["isFraud"].mean()
```

* Plotted bar chart.

---

### 11. Amount Distribution vs Fraud

* Compared transaction amounts for fraud and non-fraud.
* Used log scale for better visualization.

---

### 12. Pairwise Feature Relationships

* Selected important features.
* Sampled 5,000 rows.
* Used `sns.pairplot` with fraud labels.

---

### 13. Temporal Analysis

* Converted `step` to time feature:

```python
pd.to_datetime(df["step"], unit="h")
```

* Created hourly fraud rate.
* Plotted fraud activity over time.

---

## 📈 Key Findings

### 🔹 1. Class Imbalance

* Fraud cases form a very small percentage of the dataset.
* Requires special handling during modeling (sampling, weighting, etc.).

### 🔹 2. Transaction Type Risk

* Certain types (e.g., `TRANSFER`, `CASH_OUT`) show higher fraud rates.
* Transaction type is a strong predictive feature.

### 🔹 3. Amount and Balance Patterns

* Fraud transactions show unusual amount and balance changes.
* Log-scale visualization reveals hidden patterns.

### 🔹 4. Temporal Trends

* Fraud activity varies over time.
* Certain hours show increased fraud probability.

---

## 🎯 Project Outcome

This EDA provides:

* Clear understanding of dataset structure
* Identification of high-risk features
* Insights into fraud behavior
* Basis for feature engineering
* Foundation for building ML models

The analysis prepares the dataset for further steps such as:

* Feature selection
* Model training
* Evaluation
* Deployment

---

## 🚀 Future Improvements

* Apply resampling techniques (SMOTE, undersampling)
* Train ML models (Random Forest, XGBoost, Neural Networks)
* Perform hyperparameter tuning
* Evaluate using ROC-AUC, Precision-Recall
* Deploy as a fraud detection service
