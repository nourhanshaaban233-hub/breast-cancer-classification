"""Repeats the notebook's test 200 times, to check that 97.4% was not a lucky split.

No download needed: scikit-learn includes the same Wisconsin Diagnostic dataset.
    python repeat_test.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # 1 = malignant (cancer)


def limit_extremes(train, test):
    q1, q3 = np.percentile(train, [25, 75], axis=0)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return np.clip(train, low, high), np.clip(test, low, high)


def predict(train_x, train_y, test_x):
    train_x, test_x = limit_extremes(train_x, test_x)
    lda = LinearDiscriminantAnalysis(n_components=1).fit(train_x, train_y)
    return LogisticRegression().fit(lda.transform(train_x), train_y).predict(lda.transform(test_x))


# Limits come from the training data only here. The notebook takes them from all rows.
a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=0)
guess = predict(a, ya, b)
(_, false_alarm), (missed, _) = confusion_matrix(yb, guess)
print(f"One split, as in the notebook: {np.mean(guess == yb):.1%} of {len(yb)} "
      f"({missed} cancers missed, {false_alarm} false alarms)")

folds = RepeatedStratifiedKFold(n_splits=10, n_repeats=20, random_state=0)
scores = [np.mean(predict(X[t], y[t], X[v]) == y[v]) for t, v in folds.split(X, y)]
print(f"Average over {len(scores)} tests: {np.mean(scores):.1%}")
