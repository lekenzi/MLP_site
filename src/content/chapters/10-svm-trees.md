---
n: 10
title: "Support vector machines and decision trees"
blurb: "The widest street between two classes, and a game of twenty questions. Two very different ways to draw a curved border."
part: Classification
source: weeks 8 and 9
---
## The problem

Linear models draw straight borders. Data often has rings, moons or islands. This chapter has two ways out. A **support vector machine** draws a straight border in a richer space, which looks curved in yours. A **decision tree** cuts the space into boxes.

:::idea
An SVM looks for the border with the most room on both sides. A tree looks for the question that sorts the data best, and then asks again.
:::

:::intuition[Building a road, sorting a wardrobe]
The SVM builds the *widest possible road* between two villages. Only the houses at the kerb decide where it runs. The rest could move freely. The tree sorts clothes: "Is it a shirt?" "Is it white?" Each question splits one pile into two cleaner ones.

**Where the picture breaks down**
- If the villages overlap, no road fits. The soft margin lets some houses stand on the road, for a fee.
- You stop sorting when it's tidy enough. A tree without limits goes on until each shirt has its own drawer.
:::

## Support vector machines

:::formula[Soft-margin SVM]
$$
\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2+C\sum_i\xi_i\quad\text{subject to}\quad y_i(w^\top x_i+b)\ge1-\xi_i,\ \ \xi_i\ge0
$$
:::

$y_i=\pm1$, the street is $\frac2{\lVert w\rVert}$ wide, and $\xi_i$ is what row $i$ pays for standing in the way. $C$ is the price: large $C$ gives a narrow street with few violations, small $C$ a wide one with many.

::viz{name=svm-soft}

### Three classes in scikit-learn

| | Control | Kernels | For |
|---|---|---|---|
| `SVC` | `C` | yes | up to some 10,000 rows |
| `NuSVC` | `nu` in $(0,1]$ | yes | the same, with another knob |
| `LinearSVC` | `C` | no | many rows, choice of penalty and loss |

:::key[What ν means]
$\nu$ is at most the share of support vectors and at least the share of margin errors. $\nu=0.1$: at least 10% of the rows become support vectors, at most 10% violate the margin. That is easier to imagine than $C$.
:::

`LinearSVC` penalises the intercept as well and uses the *squared* hinge loss by default. So it doesn't give exactly the same as `SVC(kernel='linear')`. For many classes it trains one-vs-rest. `multi_class='crammer_singer'` solves one joint problem instead, which is slower and rarely better. `SVC` always trains one-vs-one inside, and `decision_function_shape` only changes how the scores are returned.

After training: `support_` (row numbers), `support_vectors_`, `n_support_` (how many per class).

### Kernels

::viz{name=svm-kernel}

| `kernel=` | $K(x,z)$ | Settings |
|---|---|---|
| `'linear'` | $x^\top z$ | |
| `'poly'` | $(\gamma x^\top z+r)^d$ | `degree`, `gamma`, `coef0` $=r$ |
| `'rbf'` (default) | $e^{-\gamma\lVert x-z\rVert^2}$ | `gamma` |
| `'sigmoid'` | $\tanh(\gamma x^\top z+r)$ | `gamma`, `coef0` |
| `'precomputed'` | you pass the matrix | |

$\gamma$ says how quickly the influence of a point fades. Large $\gamma$: small islands around single points, overfitting. Default: `gamma='scale'`,

$$
\gamma=\frac1{m\cdot\operatorname{Var}(X)}
$$

with $m$ features and the variance over all entries of $X$. `'auto'` is $\frac1m$.

:::example[Influence]
$\gamma=0.5$. A point at distance 1 has influence $e^{-0.5}=0.61$, at distance 3 only $e^{-4.5}=0.011$.
:::

Tune $C$ and $\gamma$ *together*, on powers of ten, with scaled features. For a rough start, 0.1 to 100 for $C$ and 0.001 to 1 for $\gamma$.

## Decision trees

At each node, try every feature and every cut and keep the one that leaves the two sides purest.

:::formula[Impurity and gain]
$$
\text{Gini}=1-\sum_kp_k^2\qquad\text{Entropy}=-\sum_kp_k\log_2p_k
$$
$$
\text{gain}=I(\text{parent})-\frac{n_L}nI(\text{left})-\frac{n_R}nI(\text{right})
$$
:::

$p_k$ is the share of class $k$ in the node, $I$ one of the two impurities, and $n_L,n_R$ the numbers of rows on each side.

::viz{name=tree-scan}

:::example[One split]
10 rows, 5 of each class: Gini $0.5$. Left gets 4 and 1, right 1 and 4: both $1-0.64-0.04=0.32$. Gain $0.5-0.32=0.18$.
:::

For **regression** a leaf predicts the mean of its rows, and the impurity is the variance (`'squared_error'`). There are also `'absolute_error'` (median) and `'poisson'` (counts).

scikit-learn uses a version of CART: always two branches, and it needs numbers. So encode categories first.

::viz{name=tree-grow}

### Keeping it small

**Pre-pruning**: stop early.

| Setting | Meaning | Default |
|---|---|---|
| `max_depth` | number of questions in a row | no limit |
| `min_samples_split` | rows needed to cut a node | 2 |
| `min_samples_leaf` | rows needed on each side | 1 |
| `min_impurity_decrease` | gain needed | 0 |
| `max_leaf_nodes` | number of leaves | no limit |
| `min_weight_fraction_leaf` | share of the total row weight in a leaf | 0 |

A number below 1 for the `min_samples_…` settings is a share of all rows.

**Post-pruning**: grow fully, then cut back what isn't worth its price.

:::formula[Cost-complexity pruning]
$$
R_\alpha(T)=R(T)+\alpha\,|T|
$$
:::

$R(T)$ is the total impurity of the leaves, weighted by their share of rows, and $|T|$ the number of leaves. A branch goes when its gain per extra leaf falls below $\alpha$ (`ccp_alpha`).

::viz{name=prune-path}

:::example[Is the branch worth it?]
A node has $R=0.10$ on its own. The branch below it has 3 leaves with $R=0.04$ in total. Gain per extra leaf: $\frac{0.10-0.04}{3-1}=0.03$. For $\alpha>0.03$ the branch is removed.
:::

`cost_complexity_pruning_path(X, y)` lists all values of $\alpha$ at which the tree changes. Choose among them by cross-validation.

**Tips from the slides**: start with `max_depth=3` and look at the tree (`plot_tree`, `export_text`). With many features, reduce them first. Balance the classes, or use `class_weight`. Try `min_samples_leaf=5` as a start.

## In code

```python
import numpy as np
from sklearn.datasets import load_iris, make_moons
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, export_text
X, y = make_moons(300, noise=0.25, random_state=0)
g = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {'svc__C': [.1, 1, 10, 100], 'svc__gamma': [.01, .1, 1, 10]}).fit(X, y)
lin = cross_val_score(SVC(kernel='linear'), X, y).mean()
print(g.best_params_, g.best_score_.round(3), 'linear', lin.round(3)); assert g.best_score_ > lin
s = SVC().fit(X, y); assert np.isclose(s._gamma, 1 / (2 * X.var()))
for nu in (0.1, 0.3, 0.6):
    share = NuSVC(nu=nu).fit(X, y).n_support_.sum() / 300; print(nu, share.round(3)); assert share >= nu - 1e-9
full = DecisionTreeClassifier(random_state=0).fit(X, y); assert full.score(X, y) == 1
a = full.cost_complexity_pruning_path(X, y).ccp_alphas.clip(0)[:-1]
t = GridSearchCV(DecisionTreeClassifier(random_state=0), {'ccp_alpha': a}).fit(X, y)
print(full.get_n_leaves(), '->', t.best_estimator_.get_n_leaves(), 'leaves,', cross_val_score(full, X, y).mean().round(3), '->', t.best_score_.round(3))
assert t.best_estimator_.get_n_leaves() < full.get_n_leaves()
b = load_iris()
print(export_text(DecisionTreeClassifier(max_depth=2, random_state=0).fit(b.data, b.target), feature_names=b.feature_names))
```

## Compare

| | SVM (RBF) | Decision tree |
|---|---|---|
| Border | smooth | boxes along the axes |
| Scaling | essential | not needed |
| Can you read it? | no | yes, if it is small |
| Many rows | slow | fast |
| Small change in the data | small change | can give a different tree |
| Main settings | `C`, `gamma` | depth, leaf size, `ccp_alpha` |

## Common mistakes

- **SVM without scaling.**
- **Tuning $C$ with a fixed bad $\gamma$.**
- **Hoping for probabilities.** `SVC` gives scores. Wrap it in `CalibratedClassifierCV` for probabilities.
- **A tree without limits.** 100% on the training data is the default behaviour.
- **Reading a tree as truth.** Another sample may give other questions at the top.

:::wrong[gamma]
The slide shows the denominators only: "gamma = number of features × X.var()" and "gamma = number of features". It is *one divided by* that.
:::

:::summary
- SVM: widest street. $C$ is the price of violations, $\gamma$ the reach of each point.
- `LinearSVC` for many rows, `NuSVC` for a knob you can imagine.
- Tree: the best question, again and again.
- Limit trees before (`max_depth`, `min_samples_leaf`) or after (`ccp_alpha`).
:::
