# How the tumour model works

This guide shows how 30 measurements of a tumour become one answer: benign or malignant. There is no code here, only diagrams and tables.

[Back to the project](README.md)

---

## 1. Architecture

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Input</b><br/>569 tumours<br/>30 measurements"]
    S1["<b>Clean</b><br/>Limit extreme values<br/>Diagnosis to 0 or 1"]
    S2["<b>Combine</b><br/>30 measurements<br/>become 1 score"]
    S3["<b>Decide</b><br/>6 models<br/>learn the limit"]
    S4["<b>Output</b><br/>Benign or malignant<br/>and the accuracy"]
    S0 --> S1 --> S2 --> S3 --> S4
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k1 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class S1 k1
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S2 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S3 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S4 k4
```

## 2. Steps

| Step | Input | What happens | Rule | Output |
|---|---|---|---|---|
| **1. Load** | CSV file | The ID column is removed. Empty and repeated rows are counted | An ID must never help the model | Clean table |
| **2. Limit extremes** | 30 measurements | Very high and very low values are moved to a limit | 1.5 × the distance between the lower and upper quarter | Same rows, no extreme values |
| **3. Label** | Diagnosis | The letters become numbers | Malignant = 1, benign = 0 | Target column |
| **4. Explore** | Clean table | Class balance, correlation and the most important measurements | Only to understand the data | Charts |
| **5. Split** | All rows | Rows are divided at random | 80% to learn, 20% to test | 455 and 114 tumours |
| **6. Scale** | Measurements | All measurements get the same scale | Mean 0, spread 1 | Scaled values |
| **7. Combine** | 30 scaled values | LDA finds the one line that separates the two groups best | 2 classes give 1 score at most | 1 score for each tumour |
| **8. Learn and test** | The score | Six models learn, then answer for the test rows | Same split for all | Accuracy of each model |

## 3. Why one score is enough

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>30 measurements</b><br/>Size, shape, texture<br/>Many say the same"]
    S1["<b>LDA</b><br/>Groups far apart<br/>Each group close together"]
    S2["<b>1 score</b><br/>Easy to explain<br/>Fast to learn"]
    S0 --> S1 --> S2
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1 k2
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S2 k4
```

After this step, a simple model does as well as a heavy one.

## 4. The repeat test

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>All rows</b><br/>569 tumours"]
    S1["<b>Split again</b><br/>10 parts<br/>20 times"]
    S2["<b>Learn and test</b><br/>Limits come from<br/>the learning part only"]
    S3["<b>Average</b><br/>200 results<br/>96.7%"]
    S0 --> S1 --> S2 --> S3
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S2 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S3 k4
```

One split can be lucky. 200 splits show the real level.

## 5. Libraries and functions

| Library | Functions | Used here for |
|---|---|---|
| pandas | `read_csv` `drop` `duplicated` `isnull` `quantile` | Load, check and clean the table |
| scikit-learn | `train_test_split` `StandardScaler` | Split and scale |
| scikit-learn | `ExtraTreesClassifier` | Rank the measurements by importance |
| scikit-learn | `LinearDiscriminantAnalysis` | Make one score from 30 measurements |
| scikit-learn | `SVC` `LogisticRegression` `SGDClassifier` `GaussianNB` | Four of the six models |
| LightGBM, XGBoost | `LGBMClassifier` `XGBClassifier` | Two models built from many small trees |
| scikit-learn | `accuracy_score` `confusion_matrix` `RepeatedStratifiedKFold` | Measure and repeat the test |

## 6. Limits

- Accuracy hides the type of mistake. A missed cancer is worse than a false alarm, so the repeat test also counts both.
- In the notebook, the limits for extreme values come from all rows. The repeat test takes them from the learning part only, which is the correct way.
- This is a study project, not a medical tool.

---

[Back to the project](README.md)
