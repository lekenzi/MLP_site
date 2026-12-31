---
n: 3
title: "Cleaning, scaling and encoding"
blurb: "Holes, different units and words. How each becomes a clean column of numbers, and what is lost on the way."
part: Preparing data
source: week 2, parts 1 and 2
---
## The problem

A row of real data: *age 34, income 52,000, city "Pune", rent (missing)*. No model can multiply a city by a weight. Hardly any can handle the hole. And in a distance, 1,000 rupees more income would count far more than 40 years of age.

:::idea
Give the model a table without holes, with comparable scales and only numbers, and don't sneak in facts that aren't in the data.
:::

:::intuition[Subtitles for a film]
The translator changes the words, but the story must stay the same. If a joke can't be translated, a note is better than an invented one. Preprocessing is translation too: a hole may be filled, but it is good to note that it was one.

**Where the picture breaks down**
- A translation is read once. Preprocessing has to translate *new* rows the same way for years, with the numbers it learned at the start.
:::

## Features from dictionaries and text

**`DictVectorizer`** turns a list of dictionaries into a matrix with one column per key. Words get one column per value.

**`FeatureHasher`** doesn't keep a list of names. A hash function computes the column number from the name itself. This is fast, needs little memory and works for endless new names. In return two names can land in the same column, and you can't look up what a column means.

Text and images have their own tools in `feature_extraction.text` (`CountVectorizer` counts words) and `feature_extraction.image`.

## Missing values

You can drop rows with holes, but that throws away good values too. Or fill them in.

**`SimpleImputer`** writes the `mean`, `median`, `most_frequent` value or a `constant` (you give it as `fill_value`) into every hole of a column. The median isn't pulled away by outliers, and `most_frequent` also works for words.

**`KNNImputer`** asks similar rows.

:::formula[Distance with holes]
$$
d(x,z)=\sqrt{\frac{\text{number of features}}{\text{number of features both have}}\sum_{j\text{ in both}}(x_j-z_j)^2}
$$
:::

The factor makes up for what is missing. Without it, rows with many holes would look close to everybody.

::viz{name=prep-impute}

:::example[The first hole]
Row 1 is $(1,2,?)$. To row 2, $(3,4,3)$: $\sqrt{\frac32(4+4)}=3.46$. To row 3, $(?,6,5)$: $\sqrt{\frac31\cdot16}=6.93$. To row 4: $\sqrt{\frac32(49+36)}=11.29$. The two nearest have 3 and 5 in the third column, so the hole becomes 4.
:::

:::wrong[a distance]
The slide's second example, between $(3,?,?,6)$ and $(1,?,4,5)$, prints 3.3. It should be $\sqrt{\frac42(2^2+1^2)}=\sqrt{10}=3.16$.
:::

**`MissingIndicator`** (or `add_indicator=True` in the imputers) adds a yes/no column "was missing". Use it when missing means something: people who leave "income" empty may differ from those who don't.

## Scaling

:::formula[Three scalers]
$$
\text{StandardScaler: }\ \frac{x-\mu}\sigma\qquad\text{MinMaxScaler: }\ \frac{x-x_{\min}}{x_{\max}-x_{\min}}\qquad\text{MaxAbsScaler: }\ \frac x{\max|x|}
$$
:::

::viz{name=prep-scale}

| Scaler | Result | Good for | Beware |
|---|---|---|---|
| `StandardScaler` | mean 0, standard deviation 1 | the usual first choice | outliers move $\mu$ and $\sigma$ |
| `MinMaxScaler` | training values in $[0,1]$ | when a fixed range is needed | one outlier squeezes the rest. New values can leave the range |
| `MaxAbsScaler` | training values in $[-1,1]$ | sparse data, since 0 stays 0 | outliers |
| `RobustScaler` | median 0, middle half has width 1 | outliers | not on the slides |

:::example[By hand]
$4,3,2,5,6$: $\mu=4$, $\sigma=\sqrt2$, result $0,-0.71,-1.41,0.71,1.41$.

$15,2,5,7,-5$ with min-max: $\frac{x+5}{20}$ gives $1,0.35,0.5,0.6,0$.

`feature_range=(0, 10)` stretches the result to another range, and `inverse_transform` brings back the original values.

$4,2,5,-2,-100$ with max-abs: divide by 100. Four ordinary values end up between $-0.02$ and $0.05$.
:::

**Who needs it?** Methods based on distances (k-NN, SVM with RBF kernel, k-means), on gradient steps (SGD, neural networks) and with penalties (ridge, lasso). Decision trees don't care: a cut at income 50,000 and a cut at the scaled value separate the same rows.

## Other numeric transformations

**`FunctionTransformer`** applies any function, such as $\log_2$: $128\mapsto7$. Logs help when values spread over many orders of magnitude.

**`PolynomialFeatures(degree=2)`** turns $(x_1,x_2)$ into $(1,x_1,x_2,x_1^2,x_1x_2,x_2^2)$, so that a linear model can draw curves (chapter 6).

**`KBinsDiscretizer`** cuts a number into bins. With 5 uniform bins on $[0,1]$, $0.25$ goes to bin 1 and $0.675$ to bin 3. A linear model on one-hot bins can draw steps.

**`add_dummy_feature`** adds a column of ones, for models without an intercept.

## Words

::viz{name=prep-encode}

| Encoder | For | Does |
|---|---|---|
| `OneHotEncoder` | features without an order | one 0/1 column per category |
| `OrdinalEncoder` | features **with** an order (S < M < L) | $0,1,2,\dots$ Give it the order with `categories=` |
| `LabelEncoder` | the target `y` | $0,\dots,K-1$ |
| `LabelBinarizer` | the target, for one-vs-rest | one column per class |
| `MultiLabelBinarizer` | targets with several labels each | $\{\text{action},\text{comedy}\}\mapsto(1,1,0,0)$ |

With thousands of categories (postcodes) one-hot gets huge. Then group rare ones (`min_frequency=`), replace the category by meaningful numbers (postcode → average income), or learn an embedding.

:::trap[One column too many]
The one-hot columns of a feature always add up to 1, the same as the intercept column. For a linear model without a penalty the weights are then not unique. `drop='first'` leaves one out.
:::

## In code

```python
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.preprocessing import *
nan = np.nan
X = np.array([[1, 2, nan], [3, 4, 3], [nan, 6, 5], [8, 8, 7]])
assert np.allclose(KNNImputer(n_neighbors=2).fit_transform(X)[[0, 2], [2, 0]], [4, 5.5])
assert np.isclose(nan_euclidean_distances([[3, nan, nan, 6]], [[1, nan, 4, 5]])[0, 0], 10**.5)
col = lambda *v: np.array(v, float).reshape(-1, 1)
assert np.allclose(StandardScaler().fit_transform(col(4, 3, 2, 5, 6)).ravel() * 2**.5, [0, -1, -2, 1, 2])
assert np.allclose(MinMaxScaler().fit_transform(col(15, 2, 5, 7, -5)).ravel(), [1, .35, .5, .6, 0])
b = KBinsDiscretizer(5, encode='ordinal', strategy='uniform').fit_transform(col(0, .125, .25, .375, .5, .675, .75, .875, 1))
assert b.ravel().tolist() == [0, 0, 1, 1, 2, 3, 3, 4, 4]
print(PolynomialFeatures(2).fit_transform([[2, 3]]))        # [[1. 2. 3. 4. 6. 9.]]
o = OneHotEncoder(handle_unknown='ignore').fit([['Goa'], ['Delhi'], ['Pune']])
assert o.transform([['Pune'], ['Agra']]).toarray().tolist() == [[0, 0, 1], [0, 0, 0]]
print(DictVectorizer(sparse=False).fit_transform([{'age': 4, 'height': 96.0}, {'age': 1, 'height': 73.9}]))
```

## Compare

| Column | First idea |
|---|---|
| number, roughly bell-shaped | `StandardScaler` |
| number, a few huge values | log, then `StandardScaler`, or `RobustScaler` |
| few categories, no order | `OneHotEncoder(handle_unknown='ignore')` |
| categories with an order | `OrdinalEncoder(categories=[…])` |
| holes | median plus an indicator |

## Common mistakes

- **Ordinal numbers for cities.** The model then believes that Pune is "twice Goa".
- **`LabelEncoder` for features.** It is meant for `y`.
- **Fitting the scaler on all data** before splitting.
- **Filling holes with 0** when 0 is a real value.
- **Expecting `MinMaxScaler` to keep new data in $[0,1]$.**

:::wrong[polynomial features]
The slide leaves out the constant column. By default `PolynomialFeatures(degree=2)` also returns the 1. Switch it off with `include_bias=False`.
:::

:::summary
- Holes: median or similar rows, and perhaps a "was missing" column.
- Scale for distances, gradients and penalties. Trees don't need it.
- One-hot for names, ordinal only for real orders.
- All of them learn numbers in `fit`. From the training data.
:::
