---
n: 4
title: "Choosing features and chaining steps"
blurb: "Which columns to keep, and how pipelines stop test data from leaking into training without your noticing."
part: Preparing data
source: week 2, parts 2 to 4
---
## The problem

Take 40 patients, 1000 random numbers for each, and labels from a coin. There's nothing to learn. Pick the five "best" columns, cross-validate a simple classifier, and you usually get more than 80% accuracy.

Nothing in the code looks wrong. Yet the result is worthless. The error lies in the *order* of the steps.

:::idea
Everything that learns from data belongs inside the cross-validation, also the choice of features. A pipeline makes that automatic.
:::

:::intuition[A sealed exam]
A teacher picks the five topics on which last year's class did best and then tests the same class on them. Great marks! The marks say nothing about next year's class. The topics have to be chosen by looking at *one* group and the marks must come from *another*.

**Where the picture breaks down**
- A teacher would notice the trick. Leaks in code are silent. The only symptom is a number that is too good.
:::

::viz{name=pipe-leak}

## Fewer features

Useless columns cost time and give the model more chances to fit noise. There are three ways to choose.

### Filters: score each column alone

`VarianceThreshold` drops columns that hardly change. By default only constant ones.

`SelectKBest(score, k=20)` and `SelectPercentile(score, percentile=20)` keep the columns with the best score with respect to `y`:

| Score | Measures | For | Note |
|---|---|---|---|
| `f_regression`, `f_classif` | linear relation, difference of means | regression, classification | fast |
| `mutual_info_regression`, `mutual_info_classif` | any relation. 0 means independent | both | slower |
| `chi2` | dependence of counts | classification | needs values $\ge0$ |

`SelectFpr`, `SelectFdr` and `SelectFwe` keep columns by statistical tests: they limit the rate of false positives, the share of false discoveries, or the chance of even one false choice. `GenericUnivariateSelect` offers all of these through `mode=`.

:::trap[Wrong kind of score]
A regression score for a classification target (or the reverse) runs without an error and returns nonsense.
:::

Filters are quick but judge each column alone. Two columns that only help *together* are both thrown out.

### Wrappers: ask a model

::viz{name=prep-rfe}

- **`RFE`** (recursive feature elimination): fit, drop the column with the smallest weight, repeat until `n_features_to_select` are left. `RFECV` finds the number by cross-validation.
- **`SelectFromModel`**: fit once and keep all columns whose importance is above a threshold. With an L1 penalty many weights are exactly 0, so the choice comes for free.
- **`SequentialFeatureSelector`** (SFS): add (forward) or remove (backward) one column at a time, whichever changes the *cross-validated score* best. It doesn't need weights, so it works with any model. But it is slow.

:::formula[Work for sequential selection]
Going from $m$ to $m-1$ features backwards with $k$ folds takes $m\cdot k$ fits.
:::

:::example[Forward or backward?]
Choose 7 of 10 features with 5 folds. Forward: $10+9+8+7+6+5+4=49$ candidate sets, 245 fits. Backward: $10+9+8=27$ sets, 135 fits. So go from the side that is closer to the goal. The two ways may end with different sets.
:::

For weights to be comparable, scale the columns first.

### Extraction: mix columns

**PCA** builds new columns, each a mix of all old ones, ordered by how much of the spread they capture. It doesn't look at `y`.

::viz{name=pca-spin}

`PCA(n_components=2)` keeps two, `PCA(n_components=0.95)` as many as are needed for 95% of the variance.

## Different columns, different treatment

**`ColumnTransformer`** sends each group of columns through its own steps and puts the results side by side:

```text
ColumnTransformer([('num', num_pipeline, ['age', 'income']),
                   ('cat', OneHotEncoder(), ['city'])], remainder='drop')
```

`remainder='passthrough'` keeps the columns you didn't name.

**`TransformedTargetRegressor`** does the same for `y`: train on $\log y$, and predictions are turned back with $\exp$ automatically.

## Pipelines

**`Pipeline`** runs steps in order. All but the last must be transformers.

:::key[What the pipeline does for you]
`pipe.fit(X, y)` calls `fit_transform` on every step but the last, then `fit` on the last. `pipe.predict(X)` calls only `transform` on the way. So `fit` never sees test data.
:::

- **Name the steps**: `Pipeline([('scale', StandardScaler()), ('clf', SVC())])`. `make_pipeline` picks names for you.
- **Get a step**: `pipe.named_steps['scale']`, `pipe['scale']`, `pipe[0]` or `pipe.steps[0][1]`.
- **Reach a setting**: step name, *two* underscores, setting: `pipe.set_params(clf__C=10)`.
- **Search over everything**: `GridSearchCV(pipe, {'clf__C': [0.1, 1, 10], 'scale': [StandardScaler(), 'passthrough']})`. Even whole steps can be exchanged.
- **Save time**: `memory='some_folder'` stores fitted transformers, so that a grid search doesn't repeat the same preparation.
- **Look at it**: in a notebook a pipeline is drawn as a diagram. `sklearn.set_config(display='diagram')` switches this on in older versions.

**`FeatureUnion`** runs transformers *in parallel* on the same input and joins the outputs.

| | Input of each part | Order |
|---|---|---|
| `Pipeline` | output of the previous step | one after another |
| `FeatureUnion` | the same `X` | side by side |
| `ColumnTransformer` | its own columns of `X` | side by side |

## In code

```python
import numpy as np, pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
rng, y, wrong, right = np.random.default_rng(0), np.arange(40) % 2, [], []
for _ in range(10):                                             # ten tables of pure noise
    X, pick = rng.normal(size=(40, 1000)), SelectKBest(f_classif, k=5)
    wrong.append(cross_val_score(LogisticRegression(), pick.fit_transform(X, y), y, cv=5).mean())
    right.append(cross_val_score(make_pipeline(pick, LogisticRegression()), X, y, cv=5).mean())
print(np.mean(wrong).round(2), np.mean(right).round(2)); assert np.mean(wrong) > 0.75 and np.mean(right) < 0.62
A = rng.normal(size=(200, 6)); b = 3*A[:, 0] + 2*A[:, 1] + A[:, 2] + rng.normal(size=200)
assert RFE(LinearRegression(), n_features_to_select=3).fit(A, b).support_.tolist() == [True]*3 + [False]*3
df = pd.DataFrame({'w': [20, None, 13, 18, 16, 11], 'city': list('GDPGDG')}); t = [1, 0, 0, 1, 1, 0]
prep = make_column_transformer((make_pipeline(SimpleImputer(), StandardScaler()), ['w']),
                               (OneHotEncoder(handle_unknown='ignore'), ['city']))
pipe = make_pipeline(prep, LogisticRegression())
g = GridSearchCV(pipe, {'logisticregression__C': [0.1, 1, 10]}, cv=3).fit(df, t)
assert g.best_estimator_[0].transform(df).shape == (6, 4)       # 1 number + 3 cities
```

## Compare

| Method | Looks at `y` | Sees combinations | Cost |
|---|---|---|---|
| Filter | yes (variance: no) | no | very low |
| RFE, SelectFromModel | yes | yes, through the model | low to medium |
| SFS | yes | yes | high |
| PCA | no | mixes the columns | low |

## Common mistakes

- **Selecting, scaling or filling before splitting.**
- **One underscore** in `clf_C`. It must be two.
- **RFE on unscaled columns.** A weight is small if the column has large numbers.
- **Confusing PCA with selection.** Every component still needs *all* original columns.
- **`chi2` after `StandardScaler`.** It needs values that aren't negative.

:::summary
- Filters judge columns alone, wrappers ask a model, PCA mixes.
- Feature selection learns from `y`, so it must happen inside each fold.
- `Pipeline`: in sequence. `ColumnTransformer` and `FeatureUnion`: side by side.
- `step__setting` reaches into a pipeline, also in a grid search.
:::
