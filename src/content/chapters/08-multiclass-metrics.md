---
n: 8
title: "Many classes, and how to judge a classifier"
blurb: "Building ten-class models out of two-class ones, and why 99% accuracy can be worthless."
part: Classification
source: week 5, parts 2 and 3
---
## The problem

A test for a disease that 1 in 100 people has. Here is a model with 99% accuracy: always say "healthy". It has never found a single patient.

And a second problem. Many classifiers can only draw one border between *two* classes. Handwritten digits have ten. A photo can even have several labels at once, or none.

:::idea
Many-class problems can be built from two-class ones. And one number can't judge a classifier. Ask two questions: how many of its alarms are right, and how many real cases does it find?
:::

:::intuition[A smoke detector]
One that beeps at every slice of toast finds every fire, but soon you'll take the battery out (high recall, low precision). One that beeps only at open flames is always right, but too late for some fires (high precision, low recall). There is one knob, the sensitivity. Turning it trades one for the other.

**Where the picture breaks down**
- With a smoke detector you know which error is worse. In a machine learning project you have to *ask*. The metric won't tell you.
:::

## Kinds of targets

| Problem | One row gets | Example | `type_of_target` |
|---|---|---|---|
| Binary | one of 2 classes | spam? | `'binary'` |
| Multiclass | exactly one of $K>2$ | digit 0 to 9 | `'multiclass'` |
| Multilabel | any number of labels | tags of a photo | `'multilabel-indicator'` |
| Multiclass-multioutput | several answers with several classes each | kind of fruit *and* colour | `'multiclass-multioutput'` |

Regression targets give `'continuous'` or `'continuous-multioutput'`. `LabelBinarizer` turns `apple, pear, apple, orange` into rows of zeros with a single 1.

## Many classes from two

::viz{name=multi-split}

:::formula[Number of models for $K$ classes]
$$
\text{one-vs-rest (OvR): }K\qquad\text{one-vs-one (OvO): }\binom K2=\frac{K(K-1)}2
$$
:::

:::example[Ten digits, 1000 images each]
OvR: 10 models, each trained on 10,000 images. OvO: 45 models, each on only 2,000. For methods whose training time grows with the square of the rows (kernel SVMs), OvO is faster: $45\cdot2^2=180$ against $10\cdot10^2=1000$ units.
:::

OvR takes the highest score, OvO the most votes, and scores break ties. `OutputCodeClassifier` goes further. Each class gets a code of bits, one classifier learns each bit, and the class with the closest code wins. Extra bits can repair single mistakes.

All scikit-learn classifiers handle many classes without help. Trees, k-NN, naive Bayes and logistic regression do it directly. `SGDClassifier` and `LinearSVC` use OvR, `SVC` uses OvO inside. You need `OneVsRestClassifier` and `OneVsOneClassifier` only to choose another strategy.

## Several labels at once

::viz{name=multi-chain}

`MultiOutputClassifier` trains one independent model per label. `ClassifierChain` lines them up, and each sees the earlier answers. That helps when labels go together, but the order matters, and an early mistake travels along.

## The confusion matrix

:::key[Four boxes]
| | predicted 0 | predicted 1 |
|---|---|---|
| **true 0** | TN | FP (false alarm) |
| **true 1** | FN (missed) | TP |

In scikit-learn **rows are the truth** and columns the predictions.
:::

:::formula[Metrics]
$$
\text{accuracy}=\frac{TP+TN}{\text{all}}\qquad\text{precision}=\frac{TP}{TP+FP}\qquad\text{recall}=\frac{TP}{TP+FN}
$$
$$
F_1=\frac{2PR}{P+R}\qquad F_\beta=\frac{(1+\beta^2)PR}{\beta^2P+R}
$$
:::

$P$ is precision, $R$ is recall. $F_1$ is their harmonic mean: it is only high if *both* are. $\beta>1$ gives recall more weight, $\beta<1$ precision. (The film puts class 1 first, so there the boxes are mirrored.)

::viz{name=metric-cut}

:::example[By hand]
TN 50, FP 10, FN 5, TP 35. Accuracy $\frac{85}{100}=0.85$. Precision $\frac{35}{45}=0.778$. Recall $\frac{35}{40}=0.875$. $F_1=0.824$, $F_2=0.854$.

Why harmonic? Precision 1 and recall 0 have the ordinary mean 0.5, but $F_1=0$.
:::

`balanced_accuracy_score` is the mean of the recalls of all classes. "Always healthy" gets 0.5 there, not 0.99. `top_k_accuracy_score` counts a hit if the right class is among the $k$ best.

## All thresholds at once

`predict` cuts at 0.5, but nothing forces you to. Slide the threshold from strict to lenient and note each point.

- **ROC curve**: recall (true positive rate) against the false positive rate $\frac{FP}{FP+TN}$.
- **Precision–recall curve**: precision against recall.

::viz{name=metric-roc}

:::formula[Meaning of the area under the ROC curve]
$$
\text{AUC}=P(\text{score of a random positive}>\text{score of a random negative})
$$
:::

:::example[Count the pairs]
Positives 0.9, 0.6, 0.4. Negatives 0.7, 0.3, 0.2, 0.1. There are 12 pairs. 0.9 beats 4, 0.6 beats 3, 0.4 beats 3. AUC $=\frac{10}{12}=0.83$.
:::

:::trap[ROC looks rosy for rare classes]
With 10 patients and 10,000 healthy people, 100 false alarms are a false positive rate of just 1%. Yet at most 1 alarm in 11 is right. The precision–recall curve shows that, the ROC curve hides it.
:::

The functions are `roc_curve`, `precision_recall_curve` and `roc_auc_score`. Pass *scores* or probabilities to them, not predicted labels. Otherwise the curve has only one corner.

## Averages over classes

::viz{name=metric-avg}

| `average=` | How | Says |
|---|---|---|
| `'macro'` | mean over classes | every *class* counts the same |
| `'weighted'` | mean weighted by class size | large classes dominate |
| `'micro'` | add up all TP, FP, FN first | every *decision* counts the same |
| `'samples'` | mean over rows | only for multilabel |
| `None` | one value per class | look at this first |

:::example[Three classes]
Confusion matrix with rows $(8,2,0),(1,3,1),(0,1,4)$. Recalls $0.8,\,0.6,\,0.8$. Macro $0.733$. Weighted $\frac{10\cdot0.8+5\cdot0.6+5\cdot0.8}{20}=0.75$. Micro $\frac{15}{20}=0.75$, the same as the accuracy. That is always so when each row has exactly one label.
:::

`classification_report` prints all of it. `ConfusionMatrixDisplay.from_estimator(clf, X_test, y_test)` draws the matrix.

## Fair splits

With classes, use **stratified** folds: `StratifiedKFold`, `RepeatedStratifiedKFold`, `StratifiedShuffleSplit`. `cross_val_score` does so by itself when you pass `cv=5` with a classifier.

## In code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.utils.multiclass import type_of_target
y = np.repeat([0, 0, 1, 1], [50, 10, 5, 35]); p = np.repeat([0, 1, 0, 1], [50, 10, 5, 35])
assert confusion_matrix(y, p).tolist() == [[50, 10], [5, 35]]
print(np.round([precision_score(y, p), recall_score(y, p), f1_score(y, p), fbeta_score(y, p, beta=2)], 3))
assert np.isclose(roc_auc_score([1, 1, 1, 0, 0, 0, 0], [.9, .6, .4, .7, .3, .2, .1]), 10 / 12)
t = np.repeat([0, 0, 1, 1, 1, 2, 2], [8, 2, 1, 3, 1, 1, 4]); q = np.repeat([0, 1, 0, 1, 2, 1, 2], [8, 2, 1, 3, 1, 1, 4])
assert np.allclose([recall_score(t, q, average=a) for a in ('macro', 'weighted', 'micro')], [2.2 / 3, .75, .75])
assert type_of_target([1, 0, 2]) == 'multiclass' and type_of_target([[0, 1], [1, 1]]) == 'multilabel-indicator'
X, d = load_digits(return_X_y=True); X = X / 16
for M in (OneVsRestClassifier, OneVsOneClassifier):
    print(M.__name__, len(M(LinearSVC()).fit(X, d).estimators_))
z = cross_val_predict(LogisticRegression(), X, d, cv=StratifiedKFold(5))
print(classification_report(d, z, digits=3)); assert balanced_accuracy_score(d, z) > 0.9
rare = np.arange(1000) < 10
assert accuracy_score(rare, np.zeros(1000)) == 0.99 and recall_score(rare, np.zeros(1000)) == 0
```

## Compare

| Situation | Look at |
|---|---|
| Classes about equal, errors equally bad | accuracy |
| Missing a case is worse (disease) | recall, $F_2$ |
| A false alarm is worse (spam filter) | precision, $F_{0.5}$ |
| Ranking matters, threshold comes later | ROC AUC |
| The positive class is rare | precision–recall curve |
| Many classes, small ones matter | macro average |

## Common mistakes

- **Swapping rows and columns.** Other books put the truth in the columns.
- **`roc_auc_score(y, clf.predict(X))`.** Use `predict_proba(X)[:, 1]` or `decision_function(X)`.
- **Choosing the threshold on the test set.**
- **Quoting $F_1$ without saying which class is "positive".**

:::wrong[one-vs-one is not OVA]
The slides shorten one-vs-one to "OVA". Elsewhere OVA means one-vs-*all*, which is OvR, the opposite. This site writes OvR and OvO.
:::

:::summary
- OvR: $K$ models. OvO: $K(K-1)/2$ smaller ones.
- Precision: are the alarms right? Recall: are the cases found?
- The threshold trades one for the other. ROC and PR curves show all trades.
- Macro average for small classes, micro equals accuracy.
:::
