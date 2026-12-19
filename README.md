# 🎗️ Breast Cancer Diagnosis · Comparing 6 Classifiers

Predict whether a breast tumour is **malignant or benign** from 30 cell-nucleus measurements, and compare six machine-learning models after outlier treatment and LDA dimensionality reduction.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-Boosting-0A7D70)
![Accuracy](https://img.shields.io/badge/Best%20accuracy-97.4%25-success)

<p align="center">
  <img src="assets/breast_cancer_classification_c051.png" width="55%" alt="Accuracy of the six classifiers">
</p>

---

## Pipeline

```mermaid
flowchart LR
    A[Diagnostic dataset<br/>569 tumours · 30 features] --> B[Data checks<br/>missing values, types]
    B --> C[Outlier treatment<br/>IQR capping at 1.5×IQR]
    C --> D[EDA: class balance,<br/>feature importance, correlation]
    D --> E[Train / test split 80/20]
    E --> F[LDA → 1 component]
    F --> G1[SVM]
    F --> G2[LightGBM]
    F --> G3[XGBoost]
    F --> G4[Logistic Regression]
    F --> G5[SGD]
    F --> G6[Naive Bayes]
    G1 & G2 & G3 & G4 & G5 & G6 --> H[Compare accuracy]
```

## Results

| Model | Test accuracy |
|---|---|
| SVM | **97.4%** |
| LightGBM | **97.4%** |
| Logistic Regression | **97.4%** |
| SGD Classifier | **97.4%** |
| Naive Bayes | 96.5% |
| XGBoost | 95.6% |

After projecting the 30 features onto a **single LDA component**, even simple linear models reach the same accuracy as gradient boosting. The classes become almost linearly separable.

## Exploration

<p align="center">
  <img src="assets/breast_cancer_classification_c021.png" width="45%" alt="Count of benign and malignant tumours">
  <img src="assets/breast_cancer_classification_c022.png" width="35%" alt="Feature importance from an extra-trees classifier">
</p>
<p align="center"><sub>Class balance · feature importance from an extra-trees classifier</sub></p>

<p align="center">
  <img src="assets/breast_cancer_classification_c011.png" width="45%" alt="Box plots before outlier treatment">
  <img src="assets/breast_cancer_classification_c017.png" width="45%" alt="Box plots after outlier treatment">
</p>
<p align="center"><sub>Before and after outlier treatment</sub></p>

## How to run

```bash
git clone https://github.com/nourhanshaaban233-hub/breast-cancer-classification.git
cd breast-cancer-classification
pip install -r requirements.txt
jupyter lab notebooks/breast_cancer_classification.ipynb
```

Data: the [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) dataset. Save it as `Cancer.csv` and update the path in the first cell.

---

**Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221)
