---
n: 2
title: "How scikit-learn thinks"
blurb: "Three kinds of objects, three verbs, and one place where every learned number is stored."
part: The way of working
source: week 1, lectures 6 and 7
---
## The problem

scikit-learn has hundreds of classes. Nobody can remember them all. Fortunately you don't have to. They all follow the same few rules, and once you know those, a new class takes a minute to learn.

:::idea
`fit` looks at data and remembers something. `transform` and `predict` *use* what was remembered and learn nothing.
:::

:::intuition[A tailor]
On your first visit the tailor takes your measurements and writes them down (`fit`). After that they can make any number of suits from the notes (`transform`, `predict`), without measuring you again. If they measured each new cloth instead of you, no suit would fit.

**Where the picture breaks down**
- Your tailor notices when you've gained weight. A fitted object doesn't. It goes on using old numbers until you call `fit` again, and then it *forgets everything* from before.
:::

## Three kinds of objects

| Kind | Methods | Example |
|---|---|---|
| **Estimator** | `fit(X, y)` | everything that learns |
| **Transformer** | `fit(X)`, `transform(X)`, `fit_transform(X)` | `StandardScaler`, `SimpleImputer`, `PCA` |
| **Predictor** | `fit(X, y)`, `predict(X)`, `score(X, y)` | `LinearRegression`, `SVC` |

Every transformer and every predictor is an estimator too. **Meta-estimators** take other estimators as arguments: `Pipeline`, `GridSearchCV`, `OneVsRestClassifier`, `BaggingClassifier`.

`X` is a matrix with one row per example and one column per feature, shape $(n, m)$. `y` has $n$ entries.

::viz{name=pipe-flow}

:::key[Settings and learned numbers]
**Hyperparameters** are what *you* set. They go into the constructor: `Ridge(alpha=0.5)`. **Parameters** are what `fit` finds. Their names end with an underscore: `coef_`, `mean_`, `classes_`.
:::

An underscore attribute doesn't exist before `fit`.

### Design principles

The slides name the ideas behind the interface:

- **Consistency**: the same few methods everywhere.
- **Inspection**: all settings and all learned numbers are public attributes.
- **Few new types**: data are NumPy arrays, pandas tables or sparse matrices. Settings are ordinary strings and numbers.
- **Composition**: small blocks combine into bigger ones.
- **Sensible defaults**: a first model works without any settings.

### `fit_transform`

`fit_transform(X)` does the same as `fit(X).transform(X)`, sometimes faster. It is for *training* data. On validation, test and new data call only `transform`.

## The map

| Module | For |
|---|---|
| `datasets` | loading and generating data |
| `impute`, `preprocessing`, `feature_extraction` | cleaning and shaping features |
| `feature_selection`, `decomposition` | fewer features |
| `compose`, `pipeline` | putting steps together |
| `linear_model`, `svm`, `tree`, `neighbors`, `naive_bayes`, `ensemble`, `neural_network` | models |
| `multiclass`, `multioutput` | many classes, many outputs |
| `model_selection` | splitting, cross-validation, searching |
| `metrics` | scores and errors |
| `inspection` | looking into a trained model |

## Getting data

| Kind | Name starts with | Does | Examples |
|---|---|---|---|
| Loader | `load_` | small sets, included | `load_iris` (150 × 4), `load_diabetes` (442 × 10), `load_digits` (1797 × 64), `load_wine` (178 × 13), `load_breast_cancer` (569 × 30), `load_linnerud` (20 × 3, three outputs) |
| Fetcher | `fetch_` | larger sets, downloaded | `fetch_20newsgroups`, `fetch_olivetti_faces`, `fetch_california_housing`, `fetch_openml` |
| Generator | `make_` | artificial data to order | `make_regression`, `make_classification`, `make_blobs`, `make_multilabel_classification` |

Loaders and fetchers return a **Bunch**, a dictionary with `data`, `target`, `feature_names` and `DESCR`. With `return_X_y=True` you get only the pair $(X,y)$.

Generators are underrated. You know the truth, so you can check whether your code finds it.

**Your own files**: `pandas.read_csv` (also Excel, JSON, SQL), `load_svmlight_file` for sparse text formats, `load_files` for folders of texts, `scipy.io` for MATLAB files, `skimage.io` for images, `scipy.io.wavfile` for sound. For large numeric tables the slides recommend a binary format such as HDF5.

## In code

```python
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
b = load_iris()
assert b.data.shape == (150, 4) and list(b.target_names) == ['setosa', 'versicolor', 'virginica']
s = StandardScaler()
assert not hasattr(s, 'mean_')                              # nothing learned yet
Z = s.fit_transform(b.data)
assert np.allclose(Z, (b.data - s.mean_) / s.scale_)
clf = LogisticRegression(C=10).fit(Z, b.target)
print(clf.get_params()['C'], clf.coef_.shape)               # a setting, and what was learned
X, y, w = make_regression(n_samples=200, n_features=3, noise=0.0, coef=True, random_state=1)
assert np.allclose(LinearRegression().fit(X, y).coef_, w)   # finds the truth
fresh = clone(clf)                                          # same settings, nothing learned
assert fresh.C == 10 and not hasattr(fresh, 'coef_')
```

## Compare

| | `fit` | `transform` | `predict` |
|---|---|---|---|
| Learns | yes | no | no |
| Returns | the object itself | a new `X` | labels or numbers |
| Call it on | training data | any data | any data |

## Common mistakes

- **Calling `fit` twice to "continue".** The second call starts from zero, unless `warm_start=True` or you use `partial_fit`.
- **Passing a single feature as a flat list.** `X` must have two dimensions: `x.reshape(-1, 1)`.
- **Forgetting `random_state`.** Then every run gives different numbers.
- **Writing `import sklearn.linear_model import …`** as on one of the slides. It is `from sklearn.linear_model import …`.

:::beyond[Interface paper]
The reasons for this design are described by its authors in [API design for machine learning software: experiences from the scikit-learn project](https://arxiv.org/abs/1309.0238).
:::

:::summary
- Estimators learn, transformers change `X`, predictors answer.
- `fit` learns. `transform` and `predict` only use.
- No underscore: you set it. Underscore at the end: it was learned.
- `load_`, `fetch_`, `make_` for data.
:::
