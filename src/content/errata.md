- **Week 1, test data.** `fit_transform` is called on the test features. It must be `transform`. Otherwise the test rows influence their own scaling.
- **Week 1, imports.** `import sklearn.linear_model import …` should be `from sklearn.linear_model import …`.
- **Week 2, missing values.** The distance in the first KNN imputer example is $\sqrt{\frac42(2^2+1^2)}=3.16$, not 3.3.
- **Week 2, polynomial features.** The constant column 1 is missing. `PolynomialFeatures` adds it by default.
- **Week 3, cross-validation.** `KFold(random_state=42)` raises an error without `shuffle=True`. The class is `LinearRegression`, not `linear_regression`. `ShuffleSplit` doesn't keep class ratios.
- **Week 3, scores.** `neg_` is a prefix, not a suffix. The function is `mean_squared_error`, not `mean_squarred_error`.
- **Weeks 3 and 4, linear regression.** The cost of the exact solution is $O(n\,m^2)$, not $O(m^2)$. The option `normalize=True` no longer exists.
- **Week 4, ridge and lasso.** The same `alpha` doesn't mean the same strength in `Ridge`, `Lasso` and `SGDRegressor`, because the first adds up the errors and the others average them.
- **Week 4, RidgeCV.** The winner is stored in `alpha_`. `alphas` is the list you pass in.
- **Week 5, defaults.** `RidgeClassifier` has `alpha=1.0`, not 0.1. `Perceptron` has no penalty by default, not L2.
- **Week 5, logistic regression.** `LogisticRegression(solver='sgd')` doesn't exist, and the loss `'log'` is now called `'log_loss'`.
- **Week 5, many classes.** One-vs-one is shortened to "OVA", which usually means one-vs-*all*. This site writes OvO and OvR.
- **Week 7, nearest neighbours.** The example weight function returns the distance itself, so far neighbours would count more. The radius is drawn around the question, not around each training point.
- **Week 8, SVM.** `gamma='scale'` is $\frac1{m\operatorname{Var}(X)}$ and `'auto'` is $\frac1m$. The slide shows only the denominators.
- **Week 10, forests and bagging.** A forest has 100 trees by default for classification too. `max_features='auto'` no longer exists. For bagging, `max_features` counts columns, not samples. `base_estimator` is now `estimator`.
- **Neural networks.** The logistic function is $\frac1{1+\exp(-x)}$, not $1+\exp(-x)$. The default of `max_iter` is 200, not 500.
- **Several places.** Spelling of class names, for example `StandardScalar`, `POlynomialFeatures`, `SVDRegressor` (meant: `SGDRegressor`). `np.infty` was removed in NumPy 2. Use `np.inf`.

Many of these were right when the slides were made. The code on this site was run with scikit-learn 1.9.
