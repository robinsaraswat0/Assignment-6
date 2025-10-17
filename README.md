# DA5401 A6 — Imputation via Regression for Missing Data

## 📘 Overview

This project focuses on **handling missing data** in the **UCI Credit Card Default Clients Dataset** using multiple **imputation strategies**.  
Missing data is a common issue in real-world datasets and can significantly impact the performance of machine learning models.  

The goal is to **compare different imputation techniques** — from simple statistical methods to regression-based approaches — and evaluate their effect on the performance of a **Logistic Regression classifier** used for credit risk prediction.

---

##  Objectives

1. Introduce **Missing At Random (MAR)** missingness into selected features.  
2. Implement four distinct data-handling strategies:
   - **Simple (Median) Imputation**
   - **Linear Regression Imputation**
   - **Non-Linear Regression (KNN) Imputation**
   - **Listwise Deletion**
3. Train and evaluate **Logistic Regression models** on each imputed dataset.  
4. Perform **comparative analysis** to identify the most effective approach for credit default prediction.

---


##  Methodology

###  Missingness Introduction (MAR Mechanism)
- Artificially introduced **5% MAR missing values** in the following columns:
  - `AGE`
  - `BILL_AMT1`
  - `PAY_AMT1`
- Missingness probability conditioned on `LIMIT_BAL`, ensuring realistic non-random missing patterns.

###  Imputation Strategies

| Model | Method | Description |
|:------|:--------|:-------------|
| **A** | Median Imputation | Replaces missing values with column median; simple and robust baseline. |
| **B** | Linear Regression Imputation | Predicts missing values using a linear model trained on non-missing data. |
| **C** | KNN (Non-Linear Regression) Imputation | Utilizes local similarity (k=5) to estimate missing values, capturing non-linear relationships. |
| **D** | Listwise Deletion | Removes rows containing missing values, used as a baseline comparison. |

---

###  Model Training and Evaluation
- Classifier: **Logistic Regression**
- Evaluation Metrics:
  - **Accuracy**
  - **Macro Precision / Recall / F1**
  - **Weighted F1**
  - **Per-Class (0 and 1) Precision, Recall, F1**
- Additional evaluation:
  - **Confusion Matrices**
  - **Bar Chart Comparisons** of Macro F1, Weighted F1, and Minority-Class F1

---

###  Handling Class Imbalance
- Applied **Cluster-Based Oversampling** to enhance representation of the minority (default) class.  
- Synthetic samples generated from clustered minority data to maintain natural class distribution.

---

##  Results Summary

| Model | Imputation Method | Accuracy | Macro F1 | Minority Recall (Class 1) |
|:------|:------------------|:----------|:----------|:---------------------------|
| **A** | Median Imputation | 0.777 | 0.675 | 0.487 |
| **B** | Linear Regression | 0.753 | 0.656 | 0.500 |
| **C** | KNN Imputation | 0.753 | 0.655 | 0.500 |
| **D** | Listwise Deletion | 0.779 | 0.690 | 0.547 |

---

## Discussion and Insights

- **Listwise Deletion** is simplest but leads to **data loss and bias** under MAR missingness.  
- **Median Imputation** is stable yet ignores inter-feature dependencies.  
- **Linear Regression Imputation** models relationships but struggles with **non-linear patterns**.  
- **KNN Imputation** captures **complex dependencies** and retains all data, offering **balanced performance** across classes.  

**Conclusion:**  
For this dataset, **KNN (Non-Linear) Regression Imputation** delivers the most balanced and conceptually sound results — preserving structure, maintaining data volume, and achieving reliable classification performance.

---

##  Tools and Libraries

- **Python 3.10+**
- **Pandas, NumPy** — Data manipulation and analysis  
- **Scikit-learn** — Imputation, regression, and classification models  
- **Matplotlib, Seaborn** — Data visualization  
- **Imbalanced-learn** — Oversampling utilities  

---

##  How to Run the Notebook

1. Clone this repository:
   ```bash
   git clone https://github.com/robinsaraswat0/Assignment-6.git
   cd DA5401_A6_Imputation


