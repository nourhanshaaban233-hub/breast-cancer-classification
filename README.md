# 🎗️ Breast Cancer Diagnosis: Comparing 6 Models

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
  <img src="assets/overview-light.svg" width="480" alt="Six models compared on 30 cell measurements. 114 circles, one per test tumour. 111 are right and 3 are wrong. 97.4% of 114 test tumours correct. 96.7% average over 200 repeat tests.">
</picture>
</p>

From 30 measurements of the cells in a tumour, a model predicts whether it is cancer (malignant) or not (benign).

- **Problem:** Many of the 30 measurements say almost the same thing, which makes models harder to explain.
- **Approach:** Limited extreme values, combined the 30 measurements into one score, then compared six models on it.
- **Result:** Four of the six models get 111 of 114 test tumours right (97.4%). Repeating the test 200 times with other splits gives 96.7% on average, so the result is not luck.

**[Open the notebook](notebooks/breast_cancer_classification.ipynb)** · **[See the repeat test](repeat_test.py)** · [Run it yourself](#how-to-run)

*Python, scikit-learn, XGBoost, LightGBM · Public Wisconsin Diagnostic dataset, 569 tumours*

---

## Results in detail

| Model | Test accuracy |
|---|---|
| SVM | **97.4%** |
| LightGBM | **97.4%** |
| Logistic Regression | **97.4%** |
| SGD Classifier | **97.4%** |
| Naive Bayes | 96.5% |
| XGBoost | 95.6% |

The three mistakes matter as much as the accuracy. In the repeated run with logistic regression, two of them are cancers the model missed, so this is a study project and not a medical tool.

After projecting the 30 features onto a **single LDA component**, even simple linear models reach the same accuracy as gradient boosting. The classes become almost linearly separable.

## How it works

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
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
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class A,G2 c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class B,G3 c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class C,G4 c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class D,G5 c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class E,G6 c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class F,H c5
    classDef c6 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class G1 c6
```

## What the data says

<p align="center">
  <img src="assets/class-balance.png" width="42%" alt="357 benign and 212 malignant tumours">
  <img src="assets/feature-importance-top10.png" width="52%" alt="Top 10 features by Extra Trees importance">
</p>
<p align="center"><sub>Classes are moderately imbalanced (63 / 37) · size and concavity features carry most of the signal</sub></p>

<p align="center">
  <img src="assets/key-features-by-diagnosis.png" width="95%" alt="Box plots of the four strongest features by diagnosis">
</p>
<p align="center"><sub>Malignant tumours are larger, with more concave points. The boxes barely overlap, which is why a single linear projection works so well.</sub></p>

## Why one score instead of 30 measurements?

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    X[30 correlated features<br/>radius · perimeter · area ·<br/>concavity · texture …] --> L[Linear Discriminant Analysis<br/>maximise between-class /<br/>within-class variance]
    L --> Z[1 discriminant axis]
    Z --> M[Any classifier<br/>separates two clusters<br/>with a threshold]
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class X c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class L c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class Z c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class M c3
```

Many of the 30 features are near-duplicates (radius, perimeter and area are almost perfectly correlated). LDA turns them into **one axis that best separates the two classes**. It removes the redundancy and makes the models simpler and easier to explain.

## How to run

```bash
git clone https://github.com/nourhanshaaban233-hub/breast-cancer-diagnosis-ml.git
cd breast-cancer-diagnosis-ml
pip install -r requirements.txt
jupyter lab notebooks/breast_cancer_classification.ipynb
```

Data: the [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) dataset. Save it as `Cancer.csv` and update the path in the first cell.

---

**Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221) · [More projects](https://github.com/nourhanshaaban233-hub)
