---
n: 6
title: "Curves, penalties and finding good settings"
blurb: "Polynomial features let a line bend. Penalties stop it from bending too much. Searching finds out how much is right."
part: Regression
source: week 4
---
## The problem

A straight line can't follow a curved relation. Give the linear model extra features $x^2,x^3,\dots$ and it can. But with degree 9 and ten points it goes through *every* point and swings wildly in between.

So there are settings to choose: which degree, how strong a penalty, which learning rate. Training can't choose them. It would always pick the most flexible model.

:::idea
First give the model more freedom than it needs. Then charge a price for using it. Find the right price by trying several and comparing them on data that wasn't used for training.
:::

:::intuition[Seasoning a soup]
You can't calculate how much salt a soup needs. You take a few small bowls, season each differently, taste, and then season the whole pot like the best bowl. Search over settings is exactly that. The "whole pot" is the final training on all training data.

**Where the picture breaks down**
- After a hundred bowls you'll find one that tasted best *by luck*. Its score is a little too good. That is why the test set stays locked until the very end.
:::

## Polynomial regression

:::key[Still linear]
$\hat y=w_0+w_1x+w_2x^2$ is a curve in $x$, but the *weights* only get multiplied and added. For the computer $x^2$ is just another column.
:::

```text
make_pipeline(PolynomialFeatures(degree=3), StandardScaler(), LinearRegression())
```

From two features of degree 2 you get $1,x_1,x_2,x_1^2,x_1x_2,x_2^2$. With `interaction_only=True` the squares are dropped: $1,x_1,x_2,x_1x_2$.

:::formula[Number of columns]
For $m$ features and degree $d$ there are $\binom{m+d}d$ columns, including the 1.
:::

:::example[It explodes]
10 features, degree 3: $\binom{13}3=286$ columns. 100 features, degree 3: $176{,}851$.
:::

::viz{name=reg-degree}

Training error only ever falls with the degree. The error on new points falls and then rises. The best degree is at the bottom of *that* curve.

## Penalties

:::formula[As in scikit-learn]
$$
\begin{aligned}
\texttt{Ridge}:&\quad\lVert Xw-y\rVert^2+\alpha\lVert w\rVert_2^2\\
\texttt{Lasso}:&\quad\tfrac1{2n}\lVert Xw-y\rVert^2+\alpha\lVert w\rVert_1\\
\texttt{ElasticNet}:&\quad\tfrac1{2n}\lVert Xw-y\rVert^2+\alpha\rho\lVert w\rVert_1+\tfrac{\alpha(1-\rho)}2\lVert w\rVert_2^2
\end{aligned}
$$
:::

$\alpha\ge0$ is the price for large weights, $\lVert w\rVert_2^2$ the sum of the squares, $\lVert w\rVert_1$ the sum of the absolute values and $\rho$ is `l1_ratio`. The intercept isn't charged.

::viz{name=reg-path}

:::example[One feature, by hand]
$x=(1,2,3)$, $y=(2,4,6)$, no intercept. Without a penalty $w=\frac{28}{14}=2$.

**Ridge**: $w=\dfrac{\sum xy}{\sum x^2+\alpha}=\dfrac{28}{14+\alpha}$. With $\alpha=14$: $w=1$. It gets small, but never 0.

**Lasso**: $w=\dfrac{\frac{28}3-\alpha}{\frac{14}3}$ as long as the top is positive, otherwise 0. With $\alpha=\frac{14}3$: $w=1$. From $\alpha=\frac{28}3$ on: *exactly* 0.
:::

:::trap[The same alpha means different things]
`Ridge` adds the errors up, `Lasso` and `SGDRegressor` average them. To match `Ridge(alpha=a)`, `SGDRegressor` needs `alpha = a / n`. The slides use `1e-3` for all of them, which isn't the same strength.
:::

`Lasso` works by coordinate descent, `LassoLars` by least angle regression, which computes the whole path of solutions. With `SGDRegressor` you pick `penalty='l2'`, `'l1'` or `'elasticnet'` (its default `l1_ratio` is 0.15).

**Always scale before a penalty.** Otherwise a feature in metres is charged a thousand times more per effect than the same one in millimetres.

## Finding good settings

A search needs five things: a model, a space of settings, a way to pick candidates, a way to split, and a score.

**`GridSearchCV`** tries every combination of the values you list. **`RandomizedSearchCV`** draws `n_iter` combinations from distributions you give.

::viz{name=search-grid}

:::key[Why random often wins]
If only one of two settings matters, a $3\times3$ grid tests just 3 values of it, with each one repeated three times. Nine random draws test 9 different values. And you choose the budget, no matter how many settings there are.
:::

### The five steps

1. Put the test set aside. Split the rest into training and validation parts (or use folds).
2. Train one model per candidate. Use `n_jobs=-1` to run on all cores.
3. Score each one on validation data.
4. Take the best settings and train again on *all* training data (`refit=True`, the default).
5. Score this one model on the test set. Once.

Results: `best_params_`, `best_score_`, `best_estimator_`, and the full table in `cv_results_`.

If a combination can't be trained, scikit-learn notes `nan` and goes on. With `error_score='raise'` it stops.

:::formula[Work]
$$
\text{fits}=(\text{number of combinations})\times(\text{folds})+1
$$
:::

**Shortcuts.** `RidgeCV`, `LassoCV` and `ElasticNetCV` try many values of $\alpha$ for little more than the cost of one, because the solutions are related. `RidgeCV` uses leave-one-out by default and stores the winner in `alpha_`.

:::trap[Search on a sensible scale]
For $\alpha$, $C$ and learning rates use powers: $0.001,0.01,0.1,1,\dots$ (`np.logspace`, `scipy.stats.loguniform`). The step from 0.001 to 0.01 matters as much as that from 1 to 10. And if the winner lies at the *edge* of your grid, extend it.
:::

:::beyond[Nested cross-validation and halving]
`best_score_` is slightly too good, because it is the maximum of many noisy numbers. For an honest estimate without a test set, run the whole search inside an outer cross-validation: `cross_val_score(GridSearchCV(...), X, y)`. For large spaces [successive halving](https://scikit-learn.org/stable/modules/grid_search.html#searching-for-optimal-parameters-with-successive-halving) gives all candidates a little data and only the good ones more.
:::

## In code

```python
import numpy as np
from math import comb
from scipy.stats import loguniform
from sklearn.linear_model import Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
x, y = np.array([[1.], [2.], [3.]]), np.array([2., 4., 6.])
assert np.isclose(Ridge(alpha=14, fit_intercept=False).fit(x, y).coef_[0], 1)
assert np.isclose(Lasso(alpha=14/3, fit_intercept=False).fit(x, y).coef_[0], 1)
assert Lasso(alpha=28/3, fit_intercept=False).fit(x, y).coef_[0] == 0
assert PolynomialFeatures(3).fit(np.zeros((1, 10))).n_output_features_ == comb(13, 3) == 286
rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, (80, 1)); t = X[:, 0]**3 - 4*X[:, 0] + rng.normal(0, 2, 80)
pipe = Pipeline([('poly', PolynomialFeatures(include_bias=False)), ('scale', StandardScaler()), ('ridge', Ridge())])
g = GridSearchCV(pipe, {'poly__degree': range(1, 10), 'ridge__alpha': [0.01, 0.1, 1, 10]},
                 cv=5, scoring='neg_mean_squared_error').fit(X, t)
print(g.best_params_, -g.best_score_)
assert g.best_params_['poly__degree'] >= 3 and len(g.cv_results_['params']) == 36
r = RandomizedSearchCV(pipe, {'poly__degree': range(1, 10), 'ridge__alpha': loguniform(1e-3, 1e2)},
                       n_iter=15, cv=5, random_state=0).fit(X, t)
print(r.best_params_, RidgeCV(alphas=np.logspace(-3, 2, 20)).fit(X, t).alpha_)
```

## Compare

| | Ridge | Lasso | Elastic net |
|---|---|---|---|
| Weights | all small | some exactly 0 | some exactly 0 |
| Two nearly equal features | shares the weight | keeps one, more or less by chance | keeps both |
| Good when | most features help a little | few features matter | many related features, few useful groups |

| | Grid | Random |
|---|---|---|
| You give | lists | lists or distributions |
| Cost | product of the lengths | you decide |
| Good for | 1 or 2 settings | 3 or more |

## Common mistakes

- **Choosing the degree by training error.**
- **Tuning on the test set.**
- **Turning $\alpha$ the wrong way.** Larger $\alpha$ means simpler. In `LogisticRegression` and `SVC` it is $C$, and *smaller* means simpler.
- **Penalising unscaled features.**
- **Tuning the scaler outside the pipeline.**

:::summary
- Polynomial features turn a linear model into a curve, at a price in columns.
- Ridge shrinks, lasso also removes, elastic net does both.
- Compare settings by cross-validation, then refit, then test once.
- Random search for many settings, a grid for few, powers of ten for strengths.
:::
