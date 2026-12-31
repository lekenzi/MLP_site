---
n: 12
title: "Neural networks in scikit-learn"
blurb: "Layers of small logistic regressions, trained together. What each setting of MLPClassifier does, and when to use something else."
part: Strong models
source: week 11 (file “Week 9”)
---
## The problem

Polynomial features, kernels and one-hot bins all do the same thing: *you* invent new features so that a simple model can work with them. A neural network learns those features itself.

:::idea
A layer computes new features out of the old ones. The last layer is an ordinary linear model on top. All are trained at the same time.
:::

:::intuition[An assembly line without a manager]
Station 1 turns raw parts into useful pieces, station 2 combines them, the last one says "chair" or "table". Nobody tells station 1 what to make. It only hears, passed back along the line, how much *its* part added to the final mistake, and it changes a little.

**Where the picture breaks down**
- On a real line you can look at the pieces. The numbers inside a network rarely mean anything you could name.
:::

## How it computes

:::formula[A network with one hidden layer]
$$
h=g(W_1^\top x+b_1),\qquad\hat y=o(W_2^\top h+b_2)
$$
:::

$x$ is the row of features, $W_1,W_2$ are weight matrices, $b_1,b_2$ the shifts, $g$ is the activation function of the hidden layer and $o$ that of the output.

::viz{name=net-step}

| `activation=` | $g(z)$ | |
|---|---|---|
| `'relu'` (default) | $\max(0,z)$ | fast, the usual choice |
| `'tanh'` | $\tanh z$ | between $-1$ and 1 |
| `'logistic'` | $\frac1{1+e^{-z}}$ | between 0 and 1 |
| `'identity'` | $z$ | the whole network is then just linear |

The output depends on the task:

| Task | Output $o$ | Loss |
|---|---|---|
| two classes, or multilabel | sigmoid | cross-entropy |
| many classes | softmax | cross-entropy |
| regression (`MLPRegressor`) | identity | squared error |

:::example[Softmax]
Outputs $(2,1,0)$: $e^2=7.39,\ e^1=2.72,\ e^0=1$, sum $11.11$. Probabilities $0.67,\,0.24,\,0.09$. If the first class is right, the loss is $-\ln0.67=0.41$.
:::

## The shape

`hidden_layer_sizes=(15, 10, 5)` means three hidden layers with 15, 10 and 5 units. The sizes of input and output follow from the data. The default is one layer of 100.

:::example[Counting weights]
4 features, layers $(15,10,5)$, 3 classes:
$(4{+}1)\cdot15+(15{+}1)\cdot10+(10{+}1)\cdot5+(5{+}1)\cdot3=75+160+55+18=308$.
:::

:::trap[One layer needs a comma]
`(100,)` is a tuple with one entry. `(100)` is just the number 100. scikit-learn accepts both, but `(100, 100)` is something else: two layers.
:::

::viz{name=net-learn}

`coefs_[i]` is the weight matrix between layer $i$ and $i+1$, `intercepts_[i]` the shifts of layer $i+1$.

## Training

**Backpropagation** computes the slope of the loss for all weights in one pass from back to front. The `solver` uses it:

| `solver=` | Uses | For |
|---|---|---|
| `'adam'` (default) | small batches, step size per weight | larger data (thousands of rows) |
| `'sgd'` | small batches, momentum | if you want to tune it yourself |
| `'lbfgs'` | all rows at once | small data, often best there |

`batch_size='auto'` is $\min(200,n)$. So with 5,000 rows one epoch has 25 steps.

| Setting | Meaning | Default |
|---|---|---|
| `alpha` | L2 penalty | 0.0001 |
| `learning_rate_init` | step size (`sgd`, `adam`) | 0.001 |
| `learning_rate` | `'constant'`, `'invscaling'`, `'adaptive'`, only for `sgd` | constant |
| `power_t` | exponent for `'invscaling'`, only for `sgd` | 0.5 |
| `momentum` | share of the last step that is kept, only for `sgd` | 0.9 |
| `max_iter` | epochs (for `sgd` and `adam`) | 200 |
| `early_stopping` | watch a validation part | `False` |
| `shuffle`, `random_state` | order of the rows, starting weights | `True`, `None` |

`loss_curve_` shows the loss after each epoch. If it is still falling at the end, raise `max_iter`. If it jumps, lower `learning_rate_init`.

:::intuition[Why the start is random]
If all weights started equal, all hidden units would compute the same, get the same corrections and stay the same for ever. Random starts make them different. That is also why two runs give different results.
:::

## In code

```python
import numpy as np, warnings
from sklearn.datasets import load_digits, load_iris, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')                          # few epochs on purpose
X, y = load_iris(return_X_y=True)
n = MLPClassifier((15, 10, 5), max_iter=50, random_state=0).fit(X, y)
assert sum(w.size for w in n.coefs_ + n.intercepts_) == 308 and n.out_activation_ == 'softmax'
def forward(net, A):                                        # the same by hand
    for W, b in zip(net.coefs_[:-1], net.intercepts_[:-1]): A = np.maximum(0, A @ W + b)
    Z = np.exp(A @ net.coefs_[-1] + net.intercepts_[-1]); return Z / Z.sum(1, keepdims=True)
assert np.allclose(forward(n, X), n.predict_proba(X))
M, t = make_moons(400, noise=0.2, random_state=0)
net = MLPClassifier((20,), solver='lbfgs', alpha=0.1, max_iter=500, random_state=0)
a, b = [cross_val_score(m, M, t).mean().round(3) for m in (LogisticRegression(), net)]; print(a, b); assert b > a + 0.05
D, d = load_digits(return_X_y=True); Dtr, Dte, dtr, dte = train_test_split(D, d, random_state=0)
p = make_pipeline(StandardScaler(), MLPClassifier(early_stopping=True, random_state=0)).fit(Dtr, dtr)
print('digits', round(p.score(Dte, dte), 3), 'after', p[-1].n_iter_, 'epochs'); assert p.score(Dte, dte) > 0.93
print(MLPRegressor(max_iter=20, random_state=0).fit(X[:, :3], X[:, 3]).out_activation_)    # identity
```

## Compare

| | `MLPClassifier` | Forest, boosting | Logistic regression |
|---|---|---|---|
| Tables with a few features | good | **often best** | good baseline |
| Images, text, sound | limited | poor on raw input | poor on raw input |
| Scaling | essential | not needed | recommended |
| Tuning | a lot | little to medium | little |
| Readable | no | partly | yes |

:::beyond[When to leave scikit-learn]
scikit-learn's networks have no GPU support, no convolutions, no dropout, and only simple stacked layers. For images, language or large networks use [PyTorch](https://pytorch.org/) or [Keras](https://keras.io/). The ideas of this chapter stay the same.
:::

## Common mistakes

- **No scaling.** The most frequent reason why a network "doesn't learn".
- **Ignoring `ConvergenceWarning`.**
- **`activation='identity'` with many layers.** Linear after linear is linear.
- **Starting with a network.** First logistic regression and a forest. Then you know what there is to beat.
- **Comparing single runs.** Try several values of `random_state`.

:::wrong[logistic activation]
The slide prints $f(x)=(1+\exp(-x))$. It must be $\dfrac1{1+\exp(-x)}$.
:::

:::summary
- Hidden layers learn features, the last layer is a linear model.
- `hidden_layer_sizes`, `alpha` and `learning_rate_init` matter most.
- `lbfgs` for small data, `adam` for larger.
- Scale the inputs, watch `loss_curve_`, use early stopping.
:::
