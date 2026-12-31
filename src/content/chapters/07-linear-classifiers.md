---
n: 7
title: "Linear classifiers"
blurb: "One straight cut, many ways to place it. Least squares, perceptron, logistic regression, and one class that can be all of them."
part: Classification
source: week 5, part 1
---
## The problem

Now the answer is a *class*: spam or not, cat or dog. The simplest border between two classes is a straight line (or a flat surface when there are more features). But there are endless lines that separate the same points. `RidgeClassifier`, `Perceptron`, `LogisticRegression` and `SGDClassifier` all draw a straight line, and they draw different ones. What sets them apart?

:::idea
All linear classifiers compute the same score $w^\top x+w_0$ and look at its sign. They differ in **how much a mistake costs during training**.
:::

:::intuition[Four strict teachers]
One marks only wrong answers and doesn't care by how much (perceptron). One also wants you to be *sure* of right answers (hinge, SVM). One never quite stops improving you, but asks less and less (logistic). And one takes points off for answers that are *too* right (least squares). The same pupils, four different kinds of pupils at the end.

**Where the picture breaks down**
- A teacher judges you alone. Here the line has to please all points together. A point that shouts loudly moves the line for everybody.
:::

## One score

:::formula[Linear classifier]
$$
f(x)=w^\top x+w_0,\qquad\hat y=\begin{cases}\text{class }1&f(x)>0\\\text{class }0&\text{otherwise}\end{cases}
$$
:::

$w$ holds one weight per feature, $w_0$ shifts the border. In scikit-learn $f(x)$ is `decision_function(X)`, and `predict(X)` looks at its sign. The larger $|f(x)|$, the further the point is from the border. `score(X, y)` is the accuracy.

::viz{name=net-losses}

The horizontal axis is the **margin** $u=y\,f(x)$ with $y=\pm1$: positive if the sign is right.

| Loss | Formula | Estimator | `SGDClassifier(loss=…)` |
|---|---|---|---|
| squared | $(1-u)^2$ | `RidgeClassifier` | `'squared_error'` |
| perceptron | $\max(0,-u)$ | `Perceptron` | `'perceptron'` |
| logistic | $\ln(1+e^{-u})$ | `LogisticRegression` | `'log_loss'` |
| hinge | $\max(0,1-u)$ | `LinearSVC(loss='hinge')` | `'hinge'` (default) |

:::example[Four losses for one point]
$u=2$ (right, and sure): squared $1$, perceptron $0$, logistic $0.13$, hinge $0$.

$u=-1$ (wrong): squared $4$, perceptron $1$, logistic $1.31$, hinge $2$.
:::

## Least squares: `RidgeClassifier`

Turn the classes into $-1$ and $+1$ and run ridge regression:

$$
\min_w\ \lVert Xw-y\rVert^2+\alpha\lVert w\rVert^2
$$

Fast, and there is even a formula. The weak spot: points far on the *right* side count as big errors and pull the line.

::viz{name=linear-outlier}

Solvers: `'cholesky'` and `'svd'` use the formula. `'sparse_cg'`, `'lsqr'` and `'lbfgs'` go step by step. `'sag'` and `'saga'` are for many rows *and* many features (scale first). `'auto'` picks one for you. `RidgeClassifierCV` finds $\alpha$ too.

## Perceptron

Go through the points. If one is on the wrong side, add it to the weights (or subtract it). If not, do nothing.

::viz{name=linear-perceptron}

`Perceptron()` is the same as `SGDClassifier(loss='perceptron', eta0=1, learning_rate='constant', penalty=None)`. It is quick and needs no learning rate. If the classes overlap, it never comes to rest, and it gives no probabilities.

`partial_fit` learns from one batch at a time, for data that arrive in a stream. To start from known weights, pass `coef_init` and `intercept_init` to `fit`, or set `warm_start=True`.

## Logistic regression

Squash the score to a probability:

:::formula[Logistic regression]
$$
P(y=1\mid x)=\sigma(f(x))=\frac1{1+e^{-f(x)}}
$$
$$
\min_w\ \underbrace{\tfrac12\lVert w\rVert^2}_{\text{penalty}}+C\underbrace{\sum_i\ln\!\big(1+e^{-y_if(x_i)}\big)}_{\text{cross-entropy}}
$$
:::

$y_i=\pm1$ here. $C$ is the *inverse* of the penalty strength: small $C$ means strong regularisation.

::viz{name=linear-logistic}

:::example[From score to probability]
$w=(1.2,-0.8)$, $w_0=-0.5$, $x=(2,1)$: $f=2.4-0.8-0.5=1.1$ and $\sigma(1.1)=0.75$. Class 1 with 75%. A weight of 1.2 means: one more unit of $x_1$ multiplies the *odds* by $e^{1.2}=3.3$.
:::

### Which solver, which penalty?

| Solver | L2 | L1 | Elastic net | Many classes at once |
|---|---|---|---|---|
| `lbfgs` (default) | ✓ | – | – | ✓ |
| `newton-cg` | ✓ | – | – | ✓ |
| `sag` | ✓ | – | – | ✓ |
| `saga` | ✓ | ✓ | ✓ | ✓ |
| `liblinear` | ✓ | ✓ | – | – |

Small data: `liblinear`. Large data: `sag` or `saga`, which need scaled features. `lbfgs`, `newton-cg` and `liblinear` cope better with unscaled ones.

:::note[Newer versions]
Since scikit-learn 1.8 you say *what* you want with `l1_ratio` (0 for L2, 1 for L1), and `C=np.inf` switches the penalty off. The parameter `penalty` from the slides is being phased out, and `multi_class` is gone. One model per class now goes through `OneVsRestClassifier`.
:::

`LogisticRegressionCV` searches for $C$ by itself (`Cs` is the list of values).

### Rare classes

If 1% of the payments are fraud, "never fraud" is 99% accurate. `class_weight='balanced'` makes errors on rare classes more expensive:

$$
\text{weight of class }c=\frac n{K\,n_c}
$$

with $n$ rows, $K$ classes and $n_c$ rows in class $c$. For 990 to 10: weights $0.505$ and $50$. The model then finds more frauds and raises more false alarms. To weight single *rows* instead, pass `sample_weight` to `fit`.

## One class for all: `SGDClassifier`

It takes one example at a time and corrects the weights. The `loss` decides which model you get. The settings are the same as for `SGDRegressor`, with two differences: the default schedule is `'optimal'`, and `alpha` (default 0.0001) is the penalty.

There are more losses: `'modified_huber'` tolerates outliers and gives probabilities. `'squared_hinge'` punishes violations with their square.

:::trap[Two conditions]
SGD needs **scaled features** and **shuffled rows** (`shuffle=True` is the default). With rows sorted by class it would first learn only class 0 and then forget it.
:::

## In code

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import *
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
u = np.array([2., -1.])
print((1 - u)**2, np.maximum(0, -u), np.log1p(np.exp(-u)).round(2), np.maximum(0, 1 - u))
X, y = load_breast_cancer(return_X_y=True)
for m in [RidgeClassifier(), Perceptron(random_state=0), LogisticRegression(),
          SGDClassifier(loss='log_loss', random_state=0), SGDClassifier(random_state=0)]:
    s = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=5).mean()
    print(f'{type(m).__name__:20s}{s:.3f}'); assert s > 0.93
Z = StandardScaler().fit_transform(X)
clf = LogisticRegression().fit(Z, y); f = clf.decision_function(Z)
assert np.allclose(clf.predict_proba(Z)[:, 1], 1 / (1 + np.exp(-f)))
assert ((f > 0) == clf.predict(Z)).all()
a = Perceptron(random_state=0).fit(Z, y)
b = SGDClassifier(loss='perceptron', eta0=1, learning_rate='constant', penalty=None, random_state=0).fit(Z, y)
assert np.allclose(a.coef_, b.coef_)
sparse = LogisticRegression(l1_ratio=1, solver='liblinear', C=0.1).fit(Z, y)
print((sparse.coef_ == 0).sum(), 'of 30 weights are 0'); assert (sparse.coef_ == 0).sum() > 10
```

## Compare

| | Probabilities | Outliers on the right side | Overlapping classes |
|---|---|---|---|
| `RidgeClassifier` | no | pull the line | fine |
| `Perceptron` | no | ignored | never settles |
| `LogisticRegression` | **yes** | hardly matter | fine |
| `SGDClassifier(hinge)` | no | ignored | fine |

## Common mistakes

- **Turning `C` the wrong way.** Large $C$: *weak* regularisation.
- **`ConvergenceWarning`**: scale the features first, only then raise `max_iter`.
- **Accuracy with rare classes.** See chapter 8.
- **Reading weights of unscaled features as importance.**

:::wrong[defaults and names]
- `RidgeClassifier` has the default `alpha=1.0`, not 0.1.
- `Perceptron` has `penalty=None` by default, not `'l2'`.
- The loss is now called `'log_loss'`. `'log'` was removed.
- `LogisticRegression(solver='sgd')` doesn't exist. The slide uses it to say "logistic regression trained by SGD", which is `SGDClassifier(loss='log_loss')`.
:::

:::summary
- Same score, different loss, different line.
- Logistic regression is the first choice: probabilities and a clear penalty.
- `SGDClassifier` for large data. The loss decides the model.
- `class_weight='balanced'` for rare classes.
:::
