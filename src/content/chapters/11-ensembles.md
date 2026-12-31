---
n: 11
title: "Many models together"
blurb: "Voting, bagging, random forests, AdaBoost, gradient boosting and XGBoost. How weak or shaky models become strong together."
part: Strong models
source: week 10
---
## The problem

A full tree is accurate on average but shaky: change ten rows and it looks different. A tree with a single question is steady but too simple. In the wine project a single tree reached a mean squared error of 0.69 in cross-validation, and a hundred of them together 0.35. How can a crowd of the same kind of model be so much better than one?

:::idea
Averaging removes the *shaking* (bagging, forests). Correcting each other step by step removes the *simplicity* (boosting).
:::

:::intuition[A crowd and a relay]
Ask 100 people to guess the weight of an ox and average: too high and too low cancel out. That is bagging. Or let one person carve a rough statue, a second fix the worst flaws, a third the rest. That is boosting.

**Where the picture breaks down**
- A crowd only helps if its members err *differently*. If all copied from the same neighbour, the average is as wrong as the neighbour. Forests go to some length to make the trees different.
:::

## Voting

`VotingClassifier` takes *different* models trained on the same data.

- `voting='hard'`: the most common class wins.
- `voting='soft'`: average the probabilities, then decide. It needs `predict_proba`.

`weights=[2, 1, 1]` lets some models count more. `VotingRegressor` averages numbers.

:::example[Hard and soft disagree]
Probabilities for class 1: $0.9,\ 0.4,\ 0.4$. Hard: two of three say 0. Soft: the average is $0.57$, so class 1. One model was very sure, and soft voting listens to that.
:::

## Bagging

**B**ootstrap **agg**regat**ing**: train the *same* kind of model on many random samples of the rows, drawn with replacement, and let them vote.

::viz{name=ens-bag}

:::formula[What averaging does to the variance]
For $B$ models with variance $\sigma^2$ each and correlation $\rho$ between them:
$$
\operatorname{Var}(\text{average})=\rho\sigma^2+\frac{1-\rho}B\sigma^2
$$
:::

More models make the second part vanish. The first stays. So the goal is a low $\rho$: *different* trees.

`BaggingClassifier` settings:

| Setting | Meaning | Default |
|---|---|---|
| `estimator` | what to copy | a decision tree |
| `n_estimators` | how many | 10 |
| `max_samples` | rows for each | as many as there are |
| `bootstrap` | draw rows with replacement | `True` |
| `max_features` | *columns* for each | all |
| `bootstrap_features` | draw columns with replacement | `False` |
| `oob_score` | test each model on the rows it didn't see | `False` |

**Out-of-bag.** A bootstrap sample misses each row with probability $(1-\frac1n)^n\approx37\%$. These rows are a free test set for that model.

## Random forest

Bagging of trees plus one trick: at *every cut* the tree may look only at a random part of the columns (`max_features`). Otherwise all trees would start with the same strong feature.

| `max_features` | Columns per cut |
|---|---|
| `'sqrt'` | $\sqrt m$, default for classification |
| `1.0` or `None` | all $m$, default for regression |
| `'log2'` | $\log_2m$ |
| whole number, fraction | that many, that share |

The other settings are those of the trees (`criterion`, `max_depth`, `min_samples_leaf`, `ccp_alpha`). Defaults: 100 trees, no depth limit. More trees never overfit more. They just take longer.

`feature_importances_` adds up how much impurity each feature removed.

:::trap[Importances]
They favour columns with many different values, even random ones. And they are computed on training data. `permutation_importance` on validation data is more trustworthy: shuffle one column and see how much the score drops.
:::

## AdaBoost

Train a weak model, usually a tree with one question. Raise the weight of the rows it got wrong. Train the next on the new weights. In the end all vote, and better models have more say.

::viz{name=ens-ada}

:::formula[AdaBoost for $K$ classes]
$$
\varepsilon=\sum_{\text{wrong}}w_i,\qquad\alpha=\eta\Big(\ln\frac{1-\varepsilon}\varepsilon+\ln(K-1)\Big),\qquad w_i\leftarrow w_ie^{\alpha}\ \text{ if wrong}
$$
:::

$w_i$ are the weights of the rows (sum 1), $\varepsilon$ the weighted error, $\alpha$ the say of the model and $\eta$ the `learning_rate`. Then the weights are scaled back to sum 1. Many books, and the film above, use $\frac12\ln\frac{1-\varepsilon}\varepsilon$ and also shrink the weights of the right rows. After scaling that is the same: all $\alpha$ are halved, so the vote doesn't change.

:::example[One round]
Two classes, $\eta=1$, error $\varepsilon=0.2$: $\alpha=\ln4=1.39$. The wrong rows are multiplied by 4. Their share grows from $0.2$ to $\frac{0.8}{0.8+0.8}=0.5$. The last model is now no better than a coin on the new weights, so the next one has to find something new.
:::

`AdaBoostClassifier` uses trees of depth 1 by default, `AdaBoostRegressor` depth 3, both with 50 rounds. Look at `estimator_weights_` and `estimator_errors_`.

## Gradient boosting

Don't change weights. Let each new tree predict what is still *missing*.

::viz{name=ens-grad}

:::formula[Gradient boosting with squared error]
$$
F_0=\bar y,\qquad r_i=y_i-F_{t-1}(x_i),\qquad F_t=F_{t-1}+\eta\,h_t
$$
:::

$h_t$ is a small tree trained on the residuals $r_i$. For other losses the residual is replaced by the negative slope of the loss. Hence "gradient".

:::example[One step]
$y=(1,2,6)$. $F_0=3$, residuals $(-2,-1,3)$. If the tree hits them exactly and $\eta=0.1$: $F_1=(2.8,\,2.9,\,3.3)$. A small step in the right direction.
:::

`GradientBoostingClassifier` and `…Regressor`: 100 trees of depth 3, `learning_rate=0.1`. The two settings belong together: half the rate needs about twice the trees. Unlike in a forest, *too many trees can overfit*.

### XGBoost

The slides show **XGBoost** in a notebook. It is a separate library with the same basic idea and these additions:

- a penalty for the number of leaves and for large leaf values,
- the curvature of the loss as well as its slope,
- fast search for cuts and built-in handling of missing values.

For squared error the value of a leaf is $\dfrac{\sum r_i}{n_{\text{leaf}}+\lambda}$ instead of the mean: $\lambda$ pulls small leaves towards 0.

:::beyond[Source and an alternative]
Details are in the paper by Chen and Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). Inside scikit-learn, `HistGradientBoostingClassifier` uses similar ideas (it sorts values into bins) and is much faster than the classic version for more than about 10,000 rows.
:::

## In code

```python
import numpy as np
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
X, y = load_breast_cancer(return_X_y=True)
tree = DecisionTreeClassifier(random_state=0)
vote = VotingClassifier([('lr', make_pipeline(StandardScaler(), LogisticRegression())), ('nb', GaussianNB()), ('t', tree)], voting='soft')
score = {type(m).__name__: cross_val_score(m, X, y, cv=5).mean().round(3) for m in [
    tree, vote, BaggingClassifier(n_estimators=50, random_state=0), RandomForestClassifier(random_state=0),
    AdaBoostClassifier(random_state=0), GradientBoostingClassifier(random_state=0)]}
print(score); assert all(v > score['DecisionTreeClassifier'] for k, v in score.items() if k[0] != 'D')
f = RandomForestClassifier(oob_score=True, random_state=0).fit(X, y); print('out-of-bag', round(f.oob_score_, 3))
assert abs(f.oob_score_ - score['RandomForestClassifier']) < 0.02
a = AdaBoostClassifier(n_estimators=5, random_state=0).fit(X, y)
assert np.allclose(a.estimator_weights_, np.log((1 - a.estimator_errors_) / a.estimator_errors_))
A, b = make_friedman1(400, noise=1.0, random_state=0); Atr, Ate, btr, bte = train_test_split(A, b, random_state=0)
g = GradientBoostingRegressor(n_estimators=500, random_state=0).fit(Atr, btr)
e = [np.mean((p - bte)**2) for p in g.staged_predict(Ate)]
print('best number of trees:', np.argmin(e) + 1, ' error', round(min(e), 2), ' with 1 tree', round(e[0], 2)); assert min(e) < e[0] / 3
```

## Compare

| | Bagging, forest | Boosting |
|---|---|---|
| Models are trained | independently, in parallel | one after another |
| Base model | deep trees | small trees |
| Reduces mainly | variance | bias |
| More models | never hurts | can overfit |
| Tuning effort | little | more |
| Noisy labels | robust | AdaBoost suffers |

## Common mistakes

- **Tuning the number of trees in a forest.** Take as many as you have time for.
- **Changing `n_estimators` without `learning_rate`** in boosting.
- **Soft voting with badly calibrated models.**
- **Five nearly equal models in a vote.** They make the same mistakes.

:::wrong[old names and defaults]
- `base_estimator` is now `estimator`.
- A random forest has 100 trees by default for classification too, not 10 (since version 0.22).
- `max_features='auto'` no longer exists.
- The table for bagging describes `max_features` as "number of *samples*". It is the number of columns.
:::

:::summary
- Voting: different models. Bagging: the same model on different samples.
- Forest: bagging plus random columns at every cut.
- AdaBoost: more weight on errors. Gradient boosting: fit what is missing.
- Forest first, since it works without tuning. Boosting for the last few points.
:::
