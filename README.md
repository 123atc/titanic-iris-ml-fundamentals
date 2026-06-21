# Machine Learning Fundamentals: Titanic & Iris Classification

Welcome to my Week 3 project repository for the **AnalystLab Africa Machine Learning Internship Program (Batch B)**. This week shifts from data preprocessing and Exploratory Data Analysis (EDA) into constructing, training, and structurally evaluating predictive machine learning models.

---

## 📊 Summary Report & Key Learnings

### 1. Core Workflow Implemented
This project demonstrates the complete machine learning lifecycle pipeline:
1. **Feature Engineering & Local Encoding** using Pandas.
2. **Data Partitioning** via a strict 80/20 Train/Test Split to isolate evaluation data.
3. **Model Fitting** utilizing Scikit-Learn baseline estimators.
4. **Performance Evaluation** via detailed Classification Reports and Confusion Matrix visualizations.

---

## 🛠️ Dataset Breakdown & Architectural Choices

### Part 1: Titanic Dataset (Binary Classification)
* **Objective:** Predict passenger survival outcomes (0 = Did Not Survive, 1 = Survived).
* **Model Choice:** `Logistic Regression` (the gold-standard industry baseline for probabilistic binary classification).
* **Performance Metric:** Achieved an overall **Accuracy of 80.4%** on unseen test data. The baseline model displayed strong precision but indicated an area for future optimization regarding survivor recall flags.

### Part 2: Iris Dataset (Multi-Class Classification)
* **Objective:** Predict flower category across three distinct target species (*Setosa*, *Versicolor*, *Virginica*).
* **Model Choice:** `Decision Tree Classifier` (ideal for navigating multi-class branching logic).
* **Overfitting Mitigation:** Explicitly restricted the model parameter using `max_depth=3` to prevent the tree from perfectly memorizing training data noise and encourage reliable real-world generalization.

---

## ⚠️ Challenges Encountered & Resolution

During model initialization on the Titanic dataset, the pipeline threw a critical error: `ValueError: could not convert string to float: 'Lam, Mr. Ali'`.

* **Root Cause:** Machine Learning algorithms run on mathematical equations and cannot native-process raw categorical string text columns.
* **Troubleshooting Step:** Implemented localized structural cleaning directly within the training cell loop. Dropped high-cardinality unique string blocks (`Name`, `Ticket`) and applied One-Hot Encoding via `pd.get_dummies(drop_first=True)` to convert features into pure numeric parameters. This allowed the model to train seamlessly with 0% data leakage.

---

## 🚀 Repository Contents
* `concept_notebook.ipynb` - Completed Jupyter Notebook containing step-by-step markdown explanations, Python source code, and Seaborn confusion matrix heatmaps.

---
*Submitted by Dickson Ochieng Odongo — June 21, 2026*
