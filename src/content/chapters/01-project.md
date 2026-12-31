---
n: 1
title: "A machine learning project from start to finish"
blurb: "Eight steps from a business question to a running system, followed on one real problem, the quality of red wine."
part: The way of working
source: week 1, lectures 1 to 5
---
## The problem

A wine company measures quality with an expensive sensor. It has 1599 red wines with eleven chemical measurements each (acidity, sugar, alcohol and so on) and a quality score. Could a model predict the score from the cheap measurements and replace the sensor?

You could load the data, call `fit` and print a number. Almost everything that goes wrong in practice goes wrong *around* that call: the wrong question, a test set that leaked, a number nobody can interpret, a model that rots after launch.

:::idea
A model is a small part of a project. The rest is making sure that the number you report today is the number the company will get tomorrow.
:::

:::intuition[Opening a restaurant]
Cooking is what people think of. But first you ask who will eat there and what they'll pay. You buy ingredients, wash and cut them. You try the dish on *guests who didn't help to cook it*, because the cook always thinks it tastes good. After the opening you keep tasting, since suppliers change.

**Where the picture breaks down**
- A guest can taste a dish ten times. A test set can be used honestly only once. After you've changed the recipe because of it, it has become one of the cooks.
:::

## The eight steps

| Step | Question | For the wine |
|---|---|---|
| 1. Big picture | What is decided with the output? How is success measured? | Predict a score, compare with MSE |
| 2. Get the data | Where is it, may I use it, what is in it? | One table, 1599 × 12 |
| 3. Explore | What do the features look like? | Different scales, skewed |
| 4. Prepare | Missing values, words, scales | Median, standardise |
| 5. Select and train | Which family of models works? | Line, tree, forest |
| 6. Fine-tune | Which settings? | Grid search |
| 7. Present | What did we learn, what are the limits? | Which measurements matter |
| 8. Launch, monitor, maintain | Does it still work? | Samples checked by people |

The slides estimate that the actual machine learning takes 10 to 15% of the time.

### 1. Look at the big picture

Ask before you code: What goes in, what comes out? Who uses the output, and for what? What is done today, and how good is it? Is it supervised? Regression or classification? One output or several? Trained once, or updated all the time?

Then choose the **measure**. For regression usually the mean squared error or the mean absolute error (chapter 5), for classification accuracy, precision, recall or $F_1$ (chapter 8). And write down the assumptions. If the shop needs only "good" or "bad", you don't need to predict a score at all.

### 2. Get the data, and lock some of it away

Look at a few rows (`data.head()`), at types and gaps (`data.info()`), at ranges (`data.describe()`), and at the labels (`data['quality'].value_counts()`). The wines have scores from 3 to 8, and most of them have 5 or 6.

Now, *before* you look any closer, put 20% aside.

:::trap[Data snooping]
If you study the test rows, you'll notice patterns in them and choose a model that suits them. The estimate then comes out too good. This is called **data snooping bias**.
:::

**Random sampling** shuffles and cuts. **Stratified sampling** cuts each class separately so that all shares stay the same. With 10 wines of quality 3, this matters:

::viz{name=pipe-strata}

:::formula[Stratified test set]
From each class $c$ with $n_c$ rows take about $r\cdot n_c$ rows, where $r$ is the test share.
:::

For $r=0.2$ that is 2 of the 10 wines of quality 3. In a random split it can be none or five.

### 3. Explore the training data

Only the training rows from here on. Histograms show the shape of each feature. Scatter plots show pairs. The **correlation coefficient** gives one number per pair:

$$
r=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i(x_i-\bar x)^2}\sqrt{\sum_i(y_i-\bar y)^2}}\in[-1,1]
$$

Here $\bar x$ and $\bar y$ are the means. With quality, alcohol has $r=0.48$ and volatile acidity $-0.38$. So stronger wines tend to be rated higher, and vinegary ones lower.

$r$ sees only straight-line relations. $r=0$ does not mean "no relation", and $r=0.48$ doesn't mean that adding alcohol makes a wine better.

### 4. Prepare

Fill gaps, turn words into numbers, bring features to the same scale. Every one of these steps *learns* something (a median, a mean) and must learn it from the training rows only. Chapters 2 to 4 are about this.

### 5. Select and train

Start simple. The slides try three models:

| Model | Training MSE | 10-fold cross-validation | Test MSE |
|---|---|---|---|
| Linear regression | – | 0.43 | – |
| Decision tree | **0.0** | 0.69 | 0.58 |
| Random forest | – | 0.35 | 0.34 |

Look at the tree. It makes no mistake on the training data and is the *worst* on new data. It has learned the 1279 rows by heart, noise included.

**Cross-validation** gives ten errors instead of one. Their spread tells you how far to trust the mean. For linear regression the ten values run from 0.30 to 0.56.

| Symptom | Diagnosis | Remedy |
|---|---|---|
| Bad on training data too | underfitting | a more flexible model, better features, less regularisation |
| Good on training data, bad on new data | overfitting | more data, a simpler model, more regularisation |

### 6. Fine-tune

A forest has settings that training doesn't choose, such as the number of trees. **Grid search** tries all combinations:

:::example[Counting the work]
The first grid has 3 numbers of trees and 4 numbers of features: 12 combinations. The second has $2\cdot3=6$. Together 18. With 5-fold cross-validation each is trained 5 times: **90 trainings**, plus one final training of the winner on all training rows.
:::

The winner had 30 trees and looked at 6 features per split. Then, *once*, comes the test set: MSE $0.353$.

:::formula[95% confidence interval for the MSE]
With $n$ squared errors $e_i^2$, their mean $m$ and standard deviation $s$:
$$
m\pm t\cdot\frac s{\sqrt n},\qquad t\approx1.97\text{ for }n=320
$$
:::

For the wines it is $(0.292,\ 0.415)$. So don't celebrate if another model gets 0.34.

:::example[What does 0.353 mean?]
The root is $\sqrt{0.353}=0.59$. The model is typically off by a bit more than half a quality point, on wines that nearly all score 5 or 6. Whether that can replace the sensor is a question for the company, not for the model.
:::

### 7 and 8. Present, launch, keep watching

Say what worked, what didn't, which assumptions were made and where the limits are. After the launch, watch three things: outages, falling quality, and the input data. A new grape or a recalibrated instrument changes the inputs, and the model won't complain. It'll just be wrong. So have people check samples, keep old versions of data and model, and retrain regularly.

:::wrong[fit_transform on the test set]
In the slides the test features are prepared with `fit_transform`. That computes a new mean and standard deviation from the *test* rows. It must be `transform`, which uses the numbers learned from the training rows. Otherwise the test rows influence their own preparation, and a single new wine couldn't be handled at all.
:::

## In code

The whole path in small, on a dataset that comes with scikit-learn:

```python
import numpy as np
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
cv = {}
for name, m in dict(line=LinearRegression(), tree=DecisionTreeRegressor(random_state=0),
                    forest=RandomForestRegressor(random_state=0)).items():
    p = make_pipeline(StandardScaler(), m)
    cv[name] = -cross_val_score(p, Xtr, ytr, cv=10, scoring='neg_mean_squared_error').mean()
print({k: round(v) for k, v in cv.items()})
assert cv['tree'] > cv['forest'] and cv['tree'] > cv['line']
best = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
e2 = (best.predict(Xte) - yte) ** 2                        # the test set, once
lo, hi = stats.t.interval(0.95, len(e2) - 1, loc=e2.mean(), scale=stats.sem(e2))
assert lo < mean_squared_error(yte, best.predict(Xte)) < hi
```

## Compare

| | Training set | Validation (or cross-validation) | Test set |
|---|---|---|---|
| Used for | fitting weights | choosing models and settings | the final estimate |
| How often | always | many times | once |
| Its error is | far too optimistic | slightly optimistic after many choices | honest |

## Common mistakes

- **Looking at the test set early**, even "just to see the ranges".
- **Reporting the training error.** The tree had 0.0.
- **Going back to tune after seeing the test result.** Then you need a fresh test set.
- **Comparing models without looking at the spread.**
- **Forgetting the baseline.** Always compare with "predict the mean" (chapter 5).

:::summary
- Eight steps. The model is step 5.
- Set the test data aside before exploring, stratified if some classes are rare.
- Zero training error is a warning sign.
- Choose with cross-validation, test once, and give an interval.
- After the launch the work goes on: data changes.
:::
