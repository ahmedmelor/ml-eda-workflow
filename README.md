# Machine Learning Workflow & Exploratory Data Analysis Report

## 1. Overview & Datasets
This report summarizes the initial data exploration, target analysis, data cleaning, and exploratory data analysis (EDA) performed on two datasets in Python (`pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`):

* **Electrical Grid (`Data_for_UCI_named.csv`):** 10,000 rows and 14 columns (`tau1`–`tau4`, `p1`–`p4`, `g1`–`g4`, continuous `stab`, and categorical target `stabf`).
* **Online Shoppers (`online_shoppers_intention.csv`):** 12,330 rows and 18 columns (behavioral page counts/durations, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`, categorical/ordinal attributes such as `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`, and boolean target `Revenue`).

---

## 2. Data Quality & Target Analysis

### Electrical Grid (`stabf`)
* **Completeness & Uniqueness:** No missing values (`0` across all columns) and no duplicate rows (`0`). All 13 numerical columns have 10,000 unique values.
* **Target Distribution (`stabf`):**
  * `unstable`: **6,380** records (**63.80%**)
  * `stable`: **3,620** records (**36.20%**)
  * Shows a moderate class imbalance favoring unstable grid states (~64% vs. ~36%).

### Online Shoppers (`Revenue`)
* **Completeness & Uniqueness:** No missing values (`0` across all columns), but **125 duplicate rows** were identified in the raw data.
* **Target Distribution (`Revenue`):**
  * `False` (non-purchasing sessions): **10,422** records (**84.53%**)
  * `True` (purchasing sessions): **1,908** records (**15.47%**)
  * Exhibits notable class imbalance, with roughly 1 in 6.5 sessions resulting in revenue.

---

## 3. Data Cleaning
To prepare clean working copies (`grid_clean` and `shoppers_clean`) while preserving the raw DataFrames:

* **Electrical Grid:**
  * Dropped duplicate rows (none present; shape remained `(10000, 14)`).
  * Dropped the `stab` column (`grid_clean.drop(columns=["stab"])`), reducing the dataset to `(10000, 13)`. Because `stabf` is derived from the stability threshold of `stab`, retaining `stab` as a feature would cause **target leakage**.
* **Online Shoppers:**
  * Removed **125 duplicate rows**, reducing the dataset from `(12330, 18)` to `(12205, 18)`.
* **Post-Cleaning Verification:** Confirmed `0` missing values in both cleaned datasets.

---

## 4. Exploratory Data Analysis (EDA) Highlights

### Electrical Grid Numerical Features
* **Feature Set:** 12 numerical predictors (`tau1`–`tau4`, `p1`–`p4`, `g1`–`g4`).
* **Summary Statistics:**
  * `tau1`–`tau4` have means around `5.25` and standard deviations around `2.74` (range roughly `0.50` to `10.00`).
  * `p1` has a mean of `3.75` (`std ≈ 0.75`), while `p2`–`p4` each have means around `-1.25` (`std ≈ 0.43`, range roughly `-2.00` to `-0.50`).
  * `g1`–`g4` have means around `0.525` and standard deviations around `0.274` (range roughly `0.05` to `1.00`).
* **Correlations & Distributions:** Correlation heatmaps and 30-bin histograms were generated across all 12 numerical variables to inspect linear relationships and distribution shapes prior to model training and feature scaling.

### Online Shoppers Numerical Features
* **Summary Statistics & Skewness:**
  * Engagement counts and durations (`Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`) and `PageValues` are strongly right-skewed with wide ranges (e.g., `ProductRelated` up to `705` with a median of `18.0` vs. mean of `31.73`; `ProductRelated_Duration` up to `~63,973.52` with a median of `~598.94` vs. mean of `~1,194.75`; `PageValues` has a median and 75th percentile of `0.0` with a max of `~361.76`).
  * `BounceRates` and `ExitRates` are bounded between `0.0` and `0.2` (means `~0.022` and `~0.043`, respectively).
* **Correlations & Distributions:** Correlation heatmaps and histograms highlight right-skewness and potential outliers in duration/page-count/value variables, motivating `StandardScaler` / `SimpleImputer` pipelines and tree-based vs. linear model comparisons in subsequent modeling stages.
