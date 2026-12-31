---
n: 5
title: "Linear regression and honest evaluation"
blurb: "Two ways to fit a line, the knobs of stochastic gradient descent, what each error measure punishes, and how to test fairly."
part: Regression
source: week 3
---
## The problem

You want to predict a number: a price, a temperature, a wine score. The simplest model gives every feature a weight and adds up. scikit-learn offers two classes for it, `LinearRegression` and `SGDRegressor`. The first has almost no settings. The second has more than twenty. Why would anyone use the second? And once it is trained, is an error of 0.4 good?

:::idea
Both find the weights with the smallest squared error. One calculates them in one go, the other walks there in small steps. Whether the result is any good can only be judged against a baseline and on data the model hasn't seen.
:::

:::intuition[Finding the lowest point of a valley]
With a complete map you can read off the lowest point (`LinearRegression`). If the map is too big to unfold, you walk downhill, looking only at the ground around your feet (`SGDRegressor`). It takes some skill: with strides that are too long you jump from side to side, with tiny ones you're still walking at midnight.

**Where the picture breaks down**
- A real walker feels the true slope. SGD judges the slope from *one* data point, so many steps go in a slightly wrong direction. Only on average do they lead down.
:::

## The model

:::formula[Linear model]
$$
\hat y=w_0+w_1x_1+\dots+w_mx_m,\qquad J(w)=\sum_{i=1}^n\big(\hat y^{(i)}-y^{(i)}\big)^2
$$
:::

$x_1,\dots,x_m$ are the features of one example, $w_1,\dots,w_m$ the weights (`coef_`), $w_0$ the intercept (`intercept_`), and $J$ adds the squared errors of all $n$ training examples.

::viz{name=reg-fit}

## Start with a baseline

`DummyRegressor` ignores the features. With `strategy='mean'` it always predicts the average of the training labels (others: `median`, `quantile`, `constant`). If your model isn't clearly better, it has learned nothing.

## Way 1: calculate

`LinearRegression` solves the least-squares problem directly, using a singular value decomposition. For $n$ rows and $m$ features with $n\ge m$, the time grows like $n\,m^2$. Twice the rows: twice the time. Twice the features: *four* times.

## Way 2: walk

`SGDRegressor` takes one example, computes the error and corrects the weights a little:

:::formula[One SGD step for the squared error]
$$
w\leftarrow w-\eta_t\,\big(\hat y^{(i)}-y^{(i)}\big)\,x^{(i)}
$$
:::

$\eta_t$ is the learning rate at step $t$. (The 2 from the derivative is dropped, since scikit-learn uses half the squared error.)

:::example[One step]
$w=1$, no intercept, example $x=2,\ y=6$, $\eta=0.1$. Prediction 2, error $-4$. New weight: $1-0.1\cdot(-4)\cdot2=1.8$. The prediction for this example is now 3.6. Closer, not perfect, and that's intended: the next example has a say too.
:::

::viz{name=reg-sgd}

It pays off from about 10,000 rows on. **Scale the features first.** Otherwise a feature with large values forces tiny steps on all the others.

### Learning rate

| `learning_rate` | Step size | |
|---|---|---|
| `'constant'` | $\eta_0$ | never comes to rest |
| `'invscaling'` | $\eta_0/t^{0.25}$ | the default here, $\eta_0=0.01$ |
| `'adaptive'` | $\eta_0$, divided by 5 whenever there is no more progress | ends below $10^{-6}$ |
| `'optimal'` | $\dfrac1{\alpha(t+t_0)}$ | the default for `SGDClassifier` |

$t$ counts single updates, $\alpha$ is the strength of the penalty (next chapter), and $t_0$ is chosen by a rule of thumb.

:::example[invscaling]
$\eta_0=0.01$, after $t=10{,}000$ updates: $10{,}000^{0.25}=10$, so the step is $0.001$.
:::

::viz{name=sched-rates}

`average=True` returns the average of all weights along the way instead of the last ones. `average=10` starts averaging after 10 examples. It works best with many features and a larger $\eta_0$.

### When to stop

One **epoch** is one pass over the data. `max_iter` limits the epochs (default 1000). A rule of thumb from the slides: SGD needs to see about a million examples, so start with

$$
\text{max\_iter}=\lceil10^6/n\rceil
$$

There are two ways to stop earlier:

- **Default**: stop when the *training loss* hasn't improved by at least `tol` for `n_iter_no_change` epochs in a row (5 by default).
- **`early_stopping=True`**: keep `validation_fraction` of the training rows aside and watch the score on *them*.

::viz{name=sched-stop}

`warm_start=True` makes `fit` continue from the last weights. With `max_iter=1` you can then look at the error after each epoch yourself.

`loss='huber'` treats large errors linearly instead of squaring them. Then a few outliers can't pull the line so far.

## How good is it?

`score` returns $R^2$, the coefficient of determination:

:::formula[R²]
$$
R^2=1-\frac uv,\qquad u=\sum_i(y_i-\hat y_i)^2,\qquad v=\sum_i(y_i-\bar y)^2
$$
:::

$u$ is your squared error, $v$ is that of a model that always says the mean $\bar y$. So $R^2=1$ is perfect, $0$ is no better than the mean, and *below* $0$ is worse than the mean. That is possible!

:::example[All measures on four points]
True $2,4,6,8$, predicted $3,4,5,10$. Errors $1,0,-1,2$.

| Measure | Calculation | Value |
|---|---|---|
| MSE | $(1+0+1+4)/4$ | 1.5 |
| RMSE | $\sqrt{1.5}$ | 1.22 |
| MAE | $(1+0+1+2)/4$ | 1.0 |
| Median absolute error | middle of $0,1,1,2$ | 1.0 |
| Max error | | 2 |
| MAPE | $(\frac12+0+\frac16+\frac28)/4$ | 0.23 |
| $R^2$ | $1-\frac6{20}$ | 0.7 |
:::

| Measure | Use it when |
|---|---|
| `mean_squared_error` | large errors are especially bad |
| `mean_absolute_error` | an error of 10 is just twice as bad as one of 5 |
| `median_absolute_error` | outliers shouldn't count |
| `max_error` | the worst case matters (single output only) |
| `mean_absolute_percentage_error` | relative errors matter. Explodes when true values are near 0 |
| `mean_squared_log_error` | targets grow exponentially. Punishes predicting too *little* more than too much |

:::key[Scores and errors]
In scikit-learn a **score** is always "higher is better". So errors are used with a minus sign: `scoring='neg_mean_absolute_error'`. A result of $-3.2$ means an error of 3.2.
:::

## One split isn't enough

Perhaps the easy rows happened to land in your test set. Cross-validation repeats the split and gives you a *spread*.

::viz{name=reg-folds}

| Iterator | Splits | Remark |
|---|---|---|
| `KFold(5)` | 5 parts, each is tested once | doesn't shuffle by default |
| `RepeatedKFold` | k-fold several times with new shuffles | steadier |
| `LeaveOneOut` | $n$ splits, one test row each | the same as `KFold(n_splits=n)`. Expensive |
| `ShuffleSplit` | any number of random splits | a row can be tested several times, or never |

`cross_val_score` returns one score per split. `cross_validate` can do more: several measures at once, training scores (`return_train_score=True`), the fitted models (`return_estimator=True`) and times.

:::wrong[three small slips]
- `KFold(..., random_state=42)` alone raises an error. It needs `shuffle=True` as well.
- The slides speak of a "neg_ suffix". It is a prefix.
- They say random splits keep the class ratios. `ShuffleSplit` doesn't. `StratifiedShuffleSplit` does.
:::

### Would more data help?

A **learning curve** (`learning_curve`) trains on growing parts of the data:

::viz{name=search-curve}

A large gap between the two curves means overfitting, and more data will help. Two curves that meet at a high error mean underfitting. Then more data is wasted money, and you need a better model or better features.

## In code

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import *
from sklearn.model_selection import KFold, ShuffleSplit, cross_validate, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
y, p = [2, 4, 6, 8], [3, 4, 5, 10]
assert np.isclose(r2_score(y, p), 0.7) and mean_squared_error(y, p) == 1.5 and max_error(y, p) == 2
assert np.isclose(mean_absolute_percentage_error(y, p), 0.2292, atol=1e-4)
X, t, w = make_regression(20000, 5, noise=10, coef=True, random_state=0)
X[:, 0] *= 1000                                             # one feature in other units
exact = LinearRegression().fit(X, t)
sgd = make_pipeline(StandardScaler(), SGDRegressor(random_state=0)).fit(X, t)
print(round(exact.score(X, t), 4), round(sgd.score(X, t), 4))
assert abs(exact.score(X, t) - sgd.score(X, t)) < 1e-3
assert abs(DummyRegressor().fit(X, t).score(X, t)) < 1e-9     # always the mean: R² = 0
r = cross_validate(exact, X, t, cv=ShuffleSplit(10, test_size=0.3, random_state=0),
                   scoring=['r2', 'neg_mean_absolute_error'], return_train_score=True)
print(r['test_r2'].mean().round(3), -r['test_neg_mean_absolute_error'].mean().round(2))
n, tr, te = learning_curve(exact, X, t, train_sizes=[8, 50, 1000], cv=KFold(5, shuffle=True, random_state=0))[:3]
assert tr.mean(1)[0] - te.mean(1)[0] > tr.mean(1)[2] - te.mean(1)[2]     # the gap closes
```

## Compare

| | `LinearRegression` | `SGDRegressor` |
|---|---|---|
| Result | exact | approximate |
| Settings | hardly any | learning rate, epochs, penalty, … |
| Scaling needed | no | yes |
| Many features | slow | fast |
| Data larger than memory | no | yes, with `partial_fit` |

## Common mistakes

- **Reading `score` as accuracy.** For regression it is $R^2$.
- **Being pleased about an MSE without a baseline.**
- **SGD on unscaled data.** The weights often explode.
- **Comparing MSE values of different targets.** The unit is squared: rupees².
- **Trusting one lucky split.**

:::wrong[the cost of the exact solution]
The slide gives $O(m^2)$ for `LinearRegression`. It leaves out the number of rows: $O(n\,m^2)$. The option `normalize=True` that is shown there no longer exists. Use a `StandardScaler` in a pipeline.
:::

:::summary
- Exact solution for small and medium data, SGD for large data.
- SGD: scale, choose a schedule, stop early, set `random_state`.
- $R^2=0$ is "always the mean". Negative is worse.
- Cross-validate, and look at the spread as well as the mean.
- The learning curve tells you whether more data is worth it.
:::
