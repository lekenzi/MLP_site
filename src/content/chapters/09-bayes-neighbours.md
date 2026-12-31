---
n: 9
title: "Naive Bayes and nearest neighbours"
blurb: "Two methods with almost no training. One counts, the other remembers."
part: Classification
source: weeks 6 and 7
---
## The problem

Sometimes you want a result *now*: a million emails and a laptop, or data where you have no idea what shape the border has. Both methods of this chapter train in seconds. Naive Bayes only counts. Nearest neighbours only stores the data.

:::idea
Naive Bayes asks "which class would produce such a row most often?". Nearest neighbours asks "what were the most similar rows?".
:::

:::intuition[Two ways to guess an accent]
A linguist has a table: how often does each region use each word? They multiply up the evidence (naive Bayes). A waiter has no table. They remember the last five guests who sounded like this and guess the same city (nearest neighbours).

**Where the picture breaks down**
- The linguist treats each word as fresh evidence. But "wee" and "bonnie" come together. Naive Bayes counts them twice, so its probabilities are often far too sure, even when the class is right.
:::

## Naive Bayes

:::formula[Naive Bayes]
$$
P(y\mid x)\ \propto\ P(y)\prod_{j=1}^mP(x_j\mid y)
$$
:::

$P(y)$ is the share of the class, $P(x_j\mid y)$ how common the value of feature $j$ is within it. "Naive" is the assumption that within a class the features don't influence each other. So each can be counted alone. $\propto$ means: scale the results so that they add up to 1.

::viz{name=bayes-words}

### Five versions

They differ only in what $P(x_j\mid y)$ looks like:

| Class | Features | Example |
|---|---|---|
| `GaussianNB` | numbers, bell curve per class | body measurements |
| `BernoulliNB` | yes or no | word present? Absent words count too |
| `MultinomialNB` | counts | how often each word appears |
| `ComplementNB` | counts, uneven classes | learns each class from *all the others* |
| `CategoricalNB` | categories, numbered $0,1,2,\dots$ | city, colour |

**Smoothing.** A word that never appeared in spam would get probability 0 and wipe out everything else. So add $\alpha$ (default 1) to every count:

$$
P(\text{word}\mid y)=\frac{\text{count}+\alpha}{\text{all words in class }y+\alpha V}
$$

$V$ is the size of the vocabulary.

:::example[One word]
Vocabulary of 5. In spam "free" is 3 of 10 words, in good mail 1 of 20. 40% of the mail is spam. With $\alpha=1$: $\frac4{15}=0.267$ and $\frac2{25}=0.08$. Then $0.4\cdot0.267=0.107$ against $0.6\cdot0.08=0.048$. The message "free" is spam with $\frac{0.107}{0.155}=69\%$.
:::

:::note[ComplementNB]
The slides say that it regularly beats `MultinomialNB` on texts, often clearly. That comes from the [scikit-learn guide](https://scikit-learn.org/stable/modules/naive_bayes.html#complement-naive-bayes). It is a good candidate, not a guarantee. Try both.
:::

`partial_fit` works here too, since counts can simply be added.

## Nearest neighbours

No training at all. To answer a question, find the $k$ most similar training rows and let them vote.

::viz{name=knn-vote}

`KNeighborsClassifier(n_neighbors=5)`. Small $k$: ragged border, overfitting. Large $k$: smooth border, details vanish.

### How votes count

`weights='uniform'` gives everybody one vote. `weights='distance'` gives $\frac1{\text{distance}}$.

:::example[Weights change the winner]
Neighbours: one circle at distance 1, two squares at distance 3. Uniform: squares win 2 to 1. By distance: $1$ against $\frac13+\frac13=0.67$. The circle wins.
:::

You can pass your own function from distances to weights. It should *fall* with the distance, e.g. `lambda d: np.exp(-d**2)`.

### Which distance?

`metric='minkowski'` with `p`:

$$
d(x,z)=\Big(\sum_j|x_j-z_j|^p\Big)^{1/p}
$$

$p=2$ is the straight line (Euclid, the default), $p=1$ the walk along streets (Manhattan). Others: `'chebyshev'` (largest difference), `'cosine'`, `'mahalanobis'`. **Scale the features**, or the one with the biggest numbers decides alone.

### A radius instead of a number

`RadiusNeighborsClassifier(radius=1.0)` asks everybody within a fixed distance.

::viz{name=near-radius}

It suits data with uneven density. But in empty regions nobody may answer. Then set `outlier_label`.

### Finding neighbours quickly

Comparing with all $n$ rows is slow (`'brute'`). Trees skip whole groups of points:

::viz{name=near-kd}

| `algorithm=` | Idea | Good for |
|---|---|---|
| `'brute'` | compare with all | few rows, or very many features |
| `'kd_tree'` | cut along the axes | up to about 20 features |
| `'ball_tree'` | nested balls | more features, other distances |
| `'auto'` | decides itself | the default |

`leaf_size` (default 30) says when the tree stops cutting. It changes speed and memory, never the answer.

:::beyond[Curse of dimensionality]
With many features all points are about equally far apart. Draw 1000 random points in a cube with side 1 and measure from the middle. In 3 dimensions the nearest is 0.08 away and the farthest 0.83. In 100 dimensions it is 2.5 and 3.3 (the code below prints these). "Nearest" loses its meaning. So reduce the features first (chapter 4).
:::

## In code

```python
import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
C = np.array([[3, 7, 0, 0, 0], [1, 19, 0, 0, 0]])               # word counts: spam, good
nb = MultinomialNB(class_prior=[0.6, 0.4]).fit(C, ['spam', 'good'])   # classes in alphabetical order
P = dict(zip(nb.classes_, np.exp(nb.feature_log_prob_[:, 0])))
assert np.isclose(P['spam'], 4 / 15) and np.isclose(P['good'], 2 / 25)
print(nb.predict_proba([[1, 0, 0, 0, 0]]).round(2))                    # good 0.31, spam 0.69
X, y = np.array([[1.], [3.], [-3.]]), [1, 0, 0]
assert KNeighborsClassifier(3).fit(X, y).predict([[0.]])[0] == 0
assert KNeighborsClassifier(3, weights='distance').fit(X, y).predict([[0.]])[0] == 1
W, t = load_wine(return_X_y=True); knn = KNeighborsClassifier()
raw, scaled = [cross_val_score(m, W, t, cv=5).mean() for m in (knn, make_pipeline(StandardScaler(), knn))]
print(raw.round(3), scaled.round(3), cross_val_score(GaussianNB(), W, t, cv=5).mean().round(3)); assert scaled > raw + 0.2
D, d = load_digits(return_X_y=True)
same = [KNeighborsClassifier(algorithm=a).fit(D[:1500], d[:1500]).predict(D[1500:]) for a in ('brute', 'kd_tree', 'ball_tree')]
assert (same[0] == same[1]).mean() > 0.99 and (same[0] == same[2]).mean() > 0.99
rng = np.random.default_rng(0)
for m in (3, 100):
    r = np.linalg.norm(rng.random((1000, m)) - 0.5, axis=1); print(m, r.min().round(2), r.max().round(2))
print(RadiusNeighborsClassifier(1.0, outlier_label=-1).fit(X, y).predict([[50.]]))   # [-1]
```

The prior is given by hand here because the table has just one row per class.

## Compare

| | Naive Bayes | k-NN |
|---|---|---|
| Training | counting, very fast | none |
| Prediction | very fast | slow, needs all data |
| Border | simple | any shape |
| Scaling | not needed | essential |
| Many features | works well for text | suffers |
| Probabilities | often too extreme | rough: votes divided by $k$ |

## Common mistakes

- **k-NN without scaling.** On the wine data that costs more than 20 points of accuracy.
- **An even $k$ with two classes.** Ties are possible.
- **`MultinomialNB` with negative values**, for example after `StandardScaler`. It raises an error.
- **Trusting naive Bayes probabilities.** Use `CalibratedClassifierCV` if you need them.

:::wrong[two details]
- The example of a weight function returns the distances themselves. Then *far* neighbours count more. It shows the form, not a useful choice.
- The radius is drawn around the *question*, not around "each training point".
:::

:::summary
- Naive Bayes multiplies simple counts. Choose the version that fits the feature type.
- Smoothing keeps unseen words from vetoing.
- k-NN: scale, choose $k$ by cross-validation, weight by distance if density varies.
- Trees make the search faster, not better.
:::
