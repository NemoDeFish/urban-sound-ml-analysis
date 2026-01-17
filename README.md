# Urban Sound Classification – Machine Learning Analysis

## Overview

This project explores classical machine learning techniques for **urban sound classification** using features derived from the **UrbanSound8K** dataset. The goal is not just to achieve high accuracy, but to **understand how different models behave**, how preprocessing affects performance, and how to properly evaluate multiclass classifiers.

The project covers the **full applied ML pipeline**:

- Data exploration and summarisation
- Feature visualisation
- Model training and comparison
- Feature scaling analysis
- Hyperparameter sensitivity
- Model evaluation using multiple metrics

---

## Dataset

- **UrbanSound8K (feature subset)**
- 10 environmental sound classes (e.g. dog bark, air conditioner, drilling)
- Pre-extracted acoustic features including spectral contrast, MFCCs, etc.

📎 Dataset source: _UrbanSound8K (Salamon et al.)_

---

## Tasks and Methods

### 1. Data Exploration

- Summary statistics: number of samples, features, and class distribution
- Output stored as structured JSON for reproducibility

### 2. Feature Visualisation

- Violin plot comparing `spectral_contrast0` between:
    - `dog_bark`
    - `air_conditioner`

- Used to assess feature separability between classes

### 3. K-Nearest Neighbours (Baseline)

- Stratified train/test split (80/20)
- KNN with `k = 5`
- Evaluation on **unscaled features**

### 4. Feature Scaling Impact

- Min–Max normalisation applied
- Same KNN configuration
- Demonstrates KNN’s sensitivity to feature scale

### 5. Naive Bayes

- Gaussian Naive Bayes trained on unscaled data
- Performance comparison with KNN baseline

### 6. Decision Tree

- Decision Tree classifier using information gain
- Analysis of:
    - Tree depth
    - Root feature

- Visualisation of the top three levels

### 7. Support Vector Machines

- Linear SVM trained with varying regularisation values (`C`)
- Performance trend visualised

### 8. Model Evaluation

- Confusion matrix heatmap
- Precision, recall, and F1-score for each class
- Discussion of when F1-score is preferable to accuracy

---

## Key Findings

- Feature scaling significantly improves KNN performance due to its distance-based nature
- Decision Trees provide interpretability but can overfit without depth control
- SVM performance is sensitive to regularisation strength
- Accuracy alone can be misleading in multiclass problems — F1-score provides better insight into per-class performance

Detailed analysis and reasoning can be found in the **discussion report** under `discussion/report.pdf`.

---

## Project Structure

- `src/` – Modular implementations for each experiment
- `outputs/json/` – Model results and statistics
- `outputs/plots/` – Visualisations and evaluation plots
- `discussion/` – PDF report analysing results and insights

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run a specific task

```bash
python decision_tree.py
```

---

## Technologies Used

- Python
- pandas, numpy
- scikit-learn
- seaborn, matplotlib

---

## Notes

This project was developed as part of a structured machine learning exercise. It has been refactored and documented here to highlight **applied ML skills, experimental analysis, and model evaluation**.
