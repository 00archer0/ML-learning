# Module 4: Linear Models (Regression)

---

> 📝 **Why start with Linear Regression?** It's the **foundation** of all ML models. Every concept here — loss functions, optimization, regularization, bias-variance tradeoff, overfitting — carries directly into more complex models. If you understand Linear Regression deeply, you understand 80% of ML.

---

## 4.1 Simple Linear Regression

### The Idea

You have one input feature $x$ and one output $y$. You want to find the **best straight line** that describes the relationship between them.

### Mathematical Formulation

$$y = \beta_0 + \beta_1 x + \epsilon$$

Where:
- $y$ = target variable (dependent variable)
- $x$ = input feature (independent variable)
- $\beta_0$ = **intercept** (where the line crosses the y-axis when $x = 0$)
- $\beta_1$ = **slope** (how much $y$ changes for a one-unit increase in $x$)
- $\epsilon$ = **error term** (random noise — captures everything the model can't explain)

**Interpretation:**
- $\beta_1 = 2.5$ means: "For every 1-unit increase in $x$, $y$ increases by 2.5 units on average."
- $\beta_0 = 10$ means: "When $x = 0$, the predicted $y$ is 10."

---

### 4.1.1 Ordinary Least Squares (OLS) — Finding the Best Line

**Goal:** Find $\beta_0$ and $\beta_1$ that minimize the **sum of squared errors** (SSE):

$$\text{SSE} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{n} (y_i - \beta_0 - \beta_1 x_i)^2$$

**Why squared errors?**
1. Squaring makes all errors positive (a miss above is as bad as a miss below)
2. Squaring penalizes large errors more heavily than small ones
3. The math works out cleanly (differentiable, convex, closed-form solution)

#### Derivation (Normal Equation for Simple Case)

Take partial derivatives and set to zero:

$$\frac{\partial \text{SSE}}{\partial \beta_0} = -2\sum(y_i - \beta_0 - \beta_1 x_i) = 0$$

$$\frac{\partial \text{SSE}}{\partial \beta_1} = -2\sum x_i(y_i - \beta_0 - \beta_1 x_i) = 0$$

Solving these two equations (the "normal equations"):

$$\hat{\beta}_1 = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sum(x_i - \bar{x})^2} = \frac{\text{Cov}(X, Y)}{\text{Var}(X)}$$

$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$

**Key insight:** The slope is just the **covariance of X and Y divided by the variance of X**. This makes intuitive sense — the slope measures how much Y changes with X, scaled by how much X varies.

> 🔑 **The line always passes through $(\bar{x}, \bar{y})$** — the point defined by the mean of $x$ and the mean of $y$.

---

### 4.1.2 Assumptions of Linear Regression (LINE)

The reliability of OLS estimates depends on four assumptions, remembered with the acronym **LINE**:

#### **L** — Linearity

The relationship between $x$ and $y$ is **linear**.

**How to check:** Scatter plot of $x$ vs $y$. Residuals vs fitted values plot (should show no pattern).

**If violated:** Model will systematically under/over-predict. Consider polynomial features or a non-linear model.

#### **I** — Independence

The errors $\epsilon_i$ are **independent** of each other.

**How to check:** Durbin-Watson test (for sequential/time-series data).

**If violated:** Common in time-series data where today's error affects tomorrow's. Standard errors will be wrong → unreliable significance tests.

#### **N** — Normality (of errors)

The errors $\epsilon \sim \mathcal{N}(0, \sigma^2)$ follow a **normal distribution** with mean 0.

**How to check:** Q-Q plot (quantile-quantile plot) — points should fall along a straight line. Shapiro-Wilk test for formal testing.

**If violated:** Coefficient estimates are still unbiased (thanks to Gauss-Markov theorem), but confidence intervals and p-values become unreliable.

#### **E** — Equal Variance (Homoscedasticity)

The variance of errors is **constant** across all values of $x$. This is called **homoscedasticity**.

**The opposite — heteroscedasticity** — means the spread of errors changes (e.g., prediction errors are larger for expensive houses than cheap ones).

```
Homoscedastic:              Heteroscedastic:
y │    · ·                   y │         · ·  ·
  │  ·  ·  ·                   │       · ·
  │ ·· ·· ·                    │     ·· ·
  │·  ·  ··                    │   · ··
  │ ·· ·                       │  ··
  └──────── x                  └──────── x
  (constant spread)            (spread increases)
```

**How to check:** Residuals vs fitted plot (should show uniform spread). Breusch-Pagan test, White's test.

**If violated:** OLS estimates are still unbiased, but standard errors are wrong → unreliable hypothesis tests.

---

### 4.1.3 Coefficient of Determination ($R^2$)

$R^2$ measures **how much of the variance in $y$ is explained by the model**.

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

Where:
- $SS_{res}$ = **Residual Sum of Squares** (unexplained variance — model's errors)
- $SS_{tot}$ = **Total Sum of Squares** (total variance in $y$)

**Interpretation:**
| $R^2$ Value | Meaning |
|:---:|:---|
| $1.0$ | Model explains 100% of the variance (perfect predictions) |
| $0.8$ | Model explains 80% of the variance |
| $0.0$ | Model explains nothing (no better than predicting the mean $\bar{y}$) |
| $< 0$ | Model is WORSE than just predicting the mean (possible on test set) |

#### Adjusted $R^2$

**Problem with $R^2$:** It **always increases** when you add more features, even useless ones. This is because adding any feature gives the model more flexibility to fit training noise.

**Solution — Adjusted $R^2$** penalizes for the number of features:

$$R^2_{adj} = 1 - \frac{(1 - R^2)(n - 1)}{n - p - 1}$$

Where $n$ = number of samples, $p$ = number of features.

Adjusted $R^2$ only increases if the new feature improves the model **more than expected by chance**. It can decrease if you add useless features.

> 🔑 **Use Adjusted $R^2$ for comparing models with different numbers of features.**

---

## 4.2 Multiple Linear Regression

### From One Feature to Many

Now we have $p$ features instead of one:

$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p + \epsilon$$

### Matrix Formulation

In matrix form (much cleaner):

$$\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$$

Where:
- $\mathbf{y}$ is an $n \times 1$ vector of target values
- $\mathbf{X}$ is an $n \times (p+1)$ matrix (with a column of 1s for the intercept)
- $\boldsymbol{\beta}$ is a $(p+1) \times 1$ vector of coefficients
- $\boldsymbol{\epsilon}$ is an $n \times 1$ vector of errors

#### The Normal Equation (Closed-Form Solution)

$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

**This is the exact, analytical solution.** No iteration needed.

**Derivation (for the curious):**

The loss function (SSE) in matrix form:
$$L = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})$$

Expand:
$$L = \mathbf{y}^T\mathbf{y} - 2\boldsymbol{\beta}^T\mathbf{X}^T\mathbf{y} + \boldsymbol{\beta}^T\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}$$

Take gradient and set to zero:
$$\nabla_\beta L = -2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = 0$$

Solve:
$$\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{X}^T\mathbf{y}$$
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

**When to use Normal Equation vs. Gradient Descent:**

| | **Normal Equation** | **Gradient Descent** |
|---|---|---|
| Computation | $O(p^3)$ — inverting matrix | $O(knp)$ — $k$ iterations |
| Features | Slow for many features ($p > 10,000$) | Works for any number of features |
| Samples | Fine | Works for very large $n$ |
| Convergence | Exact solution in one step | Requires choosing learning rate, iterations |
| When to use | Small/medium datasets, few features | Large datasets, many features |

---

### 4.2.1 Multicollinearity

**What:** Two or more features are **highly correlated** with each other (they carry similar information).

**Example:** Having both "height in cm" and "height in inches" — they're perfectly correlated.

#### Why Multicollinearity is a Problem

1. **$\mathbf{X}^T\mathbf{X}$ becomes nearly singular** (non-invertible), making the normal equation unstable
2. **Coefficients become unreliable** — small changes in data cause wild swings in $\beta$ values
3. **Individual feature effects can't be separated** — if $x_1$ and $x_2$ are correlated, the model can't tell which one is actually important
4. **Standard errors inflate** → hypothesis tests become meaningless

> ⚠️ **Multicollinearity does NOT affect prediction accuracy!** The model can still predict well. It only affects **interpretation** of individual coefficients. If you just need predictions, multicollinearity is less of a concern.

#### Detecting Multicollinearity

**1. Correlation Matrix:**
Check pairwise correlations. $|r| > 0.8$ is a warning sign.

**Limitation:** Only detects pairwise correlations, not multivariate collinearity (where feature 1 is a combination of features 2, 3, and 4).

**2. Variance Inflation Factor (VIF):**

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

Where $R_j^2$ is the $R^2$ of regressing feature $j$ on all other features.

| VIF Value | Interpretation |
|:---:|:---|
| 1 | No multicollinearity |
| 1-5 | Moderate, usually acceptable |
| 5-10 | High — investigate |
| > 10 | Severe — must address |

**3. Condition Number:**

$$\kappa = \frac{\lambda_{max}}{\lambda_{min}}$$

Ratio of the largest to smallest eigenvalue of $\mathbf{X}^T\mathbf{X}$.

$\kappa > 30$ suggests serious multicollinearity.

#### Treating Multicollinearity

1. **Remove one of the correlated features** (based on domain knowledge or VIF)
2. **PCA** — replace correlated features with uncorrelated principal components
3. **Ridge Regression** — $L_2$ regularization stabilizes the coefficients
4. **Combine features** — create a single feature (e.g., average of correlated features)

---

### 4.2.2 Statistical Tests for Regression

#### F-test (Overall Model Significance)

**Tests:** "Is the model as a whole better than just predicting the mean?"

$H_0$: All coefficients are zero ($\beta_1 = \beta_2 = \ldots = \beta_p = 0$)
$H_1$: At least one coefficient is non-zero

$$F = \frac{(SS_{tot} - SS_{res}) / p}{SS_{res} / (n - p - 1)} = \frac{\text{Explained variance per feature}}{\text{Unexplained variance per data point}}$$

Large $F$ → reject $H_0$ → model is significant.

#### t-test (Individual Coefficient Significance)

**Tests:** "Is this specific feature contributing to the model?"

$H_0$: $\beta_j = 0$ (feature $j$ has no effect)
$H_1$: $\beta_j \neq 0$ (feature $j$ has an effect)

$$t = \frac{\hat{\beta}_j}{\text{SE}(\hat{\beta}_j)}$$

Small p-value (< 0.05) → reject $H_0$ → feature is statistically significant.

> ⚠️ **When there's multicollinearity**, a feature might be important but have a non-significant t-test because its standard error is inflated. This is why VIF and the F-test should be checked alongside individual t-tests.

---

## 4.3 Polynomial Regression

### The Problem

Sometimes the relationship between $x$ and $y$ is **not a straight line**. It might be a curve:

```
Linear:                Polynomial (degree 2):
y │      ·  ·         y │         ·
  │    ·  ·             │       ·
  │  ·  ·               │     ·
  │·  ·                 │   ·  ·
  │·                    │  ·    ·
  └──────── x           └──────── x
```

### The Solution

Create **polynomial features** and use linear regression on them:

For one feature $x$:
$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \ldots + \beta_d x^d$$

**This is still a LINEAR model!** It's linear in the parameters $\beta$. The "non-linearity" comes from the transformed features ($x^2, x^3, \ldots$).

### Degree Selection

| Degree | Model | Risk |
|:---:|:---|:---|
| 1 | Straight line | Underfitting if relationship is curved |
| 2 | Parabola | Good for many real-world patterns |
| 3-4 | Cubic/quartic | Can model more complex curves |
| 10+ | Very wiggly | **Severe overfitting** — fits noise |

> 🔑 **The higher the polynomial degree, the more the model can overfit.** A degree-$n$ polynomial with $n$ data points will pass through every single point — but will generalize terribly. Always use cross-validation to choose the degree.

```
Training data: · · · · · ·

Degree 1:  ────────────  (underfitting — too simple)
Degree 3:  ∼∼∼∼∼∼∼∼∼∼  (good fit)
Degree 15: ∼∿∼∿∼∿∼∿∼∿  (overfitting — fits noise)
```

---

## 4.4 Regularized Regression (Critical Topic!)

Regularization is one of the **most important concepts in all of ML**. It prevents overfitting by adding a **penalty** for large coefficients.

### The Core Idea

Without regularization, OLS finds coefficients that minimize training error. But if the model is too flexible (many features, polynomial terms), it can find large coefficients that fit the training data perfectly but **fail on new data** (overfitting).

**Regularization says:** "Minimize training error, BUT keep the coefficients small."

$$\text{Regularized Loss} = \text{Training Error} + \lambda \times \text{Penalty on coefficients}$$

Where $\lambda$ (lambda) controls the **strength** of the penalty:
- $\lambda = 0$: No regularization (plain OLS)
- Small $\lambda$: Mild regularization
- Large $\lambda$: Strong regularization (coefficients forced toward 0)
- $\lambda \to \infty$: All coefficients go to 0 (underfitting)

---

### 4.4.1 Ridge Regression ($L_2$ Penalty)

$$\min_\beta \underbrace{\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2}_{\text{MSE}} + \underbrace{\lambda \|\boldsymbol{\beta}\|_2^2}_{\text{L_2 penalty}} = \min_\beta \sum(y_i - \hat{y}_i)^2 + \lambda \sum \beta_j^2$$

**What the penalty does:** Adds the **sum of squared coefficients** to the loss. Large coefficients increase the loss, so the optimizer is incentivized to keep them small.

#### Closed-Form Solution

$$\hat{\boldsymbol{\beta}}_{Ridge} = (\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$

Compare with OLS: $(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$

The only difference is $+ \lambda\mathbf{I}$. This has two magical effects:
1. **Always invertible:** Even if $\mathbf{X}^T\mathbf{X}$ is singular (multicollinear features), $\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I}$ is always invertible. Ridge **solves multicollinearity!**
2. **Shrinkage:** Coefficients are "shrunk" toward zero. More shrinkage as $\lambda$ increases.

#### Key Properties of Ridge

- **Shrinks coefficients toward zero, but NEVER exactly zero.** All features remain in the model.
- **Handles multicollinearity** by stabilizing the matrix inverse.
- **Best when:** Many features are moderately important (you want to keep all of them but reduce their magnitude).
- **Bayesian interpretation:** Ridge = MLE with a **Gaussian prior** on the weights ($\beta \sim \mathcal{N}(0, \sigma^2/\lambda)$).

---

### 4.4.2 Lasso Regression ($L_1$ Penalty)

$$\min_\beta \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 + \lambda \|\boldsymbol{\beta}\|_1 = \min_\beta \sum(y_i - \hat{y}_i)^2 + \lambda \sum |\beta_j|$$

**The difference:** Uses **absolute values** of coefficients instead of squares.

#### Key Properties of Lasso

- **Produces SPARSE solutions** — some coefficients become **exactly zero!** This means Lasso automatically performs **feature selection**.
- **No closed-form solution** — must be solved iteratively (coordinate descent, subgradient methods).
- **Best when:** Only a few features are truly important and the rest are noise. Lasso will zero out the noisy ones.
- **Bayesian interpretation:** Lasso = MLE with a **Laplacian prior** on the weights.

#### Why Does $L_1$ Create Sparsity but $L_2$ Doesn't? (The Geometric Explanation)

This is a **classic interview question**. The answer lies in geometry:

```
L2 (Ridge):                    L1 (Lasso):
Constraint region              Constraint region
is a CIRCLE:                   is a DIAMOND:

      β₂                           β₂
       │    ╭─╮                      │    /\
       │   ╱   ╲                     │   /  \
       │  │     │                    │  /    \
   ────┼──│──●──│────            ────┼─/──●───\────
       │  │     │                    │  \    /
       │   ╲   ╱                     │   \  /
       │    ╰─╯                      │    \/
       │                             │
      β₁                            β₁
```

The ellipses represent contour lines of the MSE loss (the center of the ellipses is the OLS solution). The constraint region is where the coefficients must lie.

- **Ridge (circle):** The MSE contour will most likely touch the circle at a point where BOTH $\beta_1 \neq 0$ and $\beta_2 \neq 0$. No exact zeros.
- **Lasso (diamond):** The MSE contour will most likely touch the diamond at a **corner**, where one coordinate IS zero. The corners are on the axes ($\beta_1 = 0$ or $\beta_2 = 0$).

> 🔑 **The diamond has sharp corners on the axes; the circle doesn't.** That's the fundamental geometric reason why $L_1$ creates sparsity and $L_2$ doesn't.

---

### 4.4.3 Elastic Net (Combined $L_1 + L_2$)

$$\min_\beta \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 + \lambda_1 \|\boldsymbol{\beta}\|_1 + \lambda_2 \|\boldsymbol{\beta}\|_2^2$$

Or equivalently with two hyperparameters:
- $\lambda$ = overall regularization strength
- $\alpha$ = mixing ratio (how much $L_1$ vs $L_2$)

$$\min_\beta \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 + \lambda \left[\alpha \|\boldsymbol{\beta}\|_1 + (1-\alpha) \|\boldsymbol{\beta}\|_2^2\right]$$

| $\alpha$ | Equivalent to |
|:---:|:---|
| $\alpha = 1$ | Pure Lasso |
| $\alpha = 0$ | Pure Ridge |
| $0 < \alpha < 1$ | Mix of both |

#### When to Use Elastic Net

- **Many correlated features:** Lasso tends to arbitrarily pick one from a group of correlated features. Elastic Net selects the entire group.
- **More features than samples ($p > n$):** Lasso can select at most $n$ features. Elastic Net doesn't have this limitation.
- **When you want feature selection (from $L_1$) AND stability (from $L_2$).**

---

### 4.4.4 Regularization Path & Lambda Selection

The **regularization path** shows how coefficients change as $\lambda$ increases:

```
Coefficient value
     │ ─── Feature 1
     │ ─── Feature 2
     │ ─── Feature 3
     │ ─── Feature 4
     │╲
     │ ╲╲   ─────────
     │  ╲─────         ──────
     │   ╲───            ────
     │    ╲──               ─
     │     ─── 0 ──────────── (Lasso: features go to 0)
     └──────────────────────→ λ (increasing)
     (no regularization)     (strong regularization)
```

**How to choose $\lambda$:**

Use **cross-validation** — try many values of $\lambda$ and pick the one that gives the best validation performance.

```python
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV

# These automatically find the best lambda via cross-validation
ridge = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])
lasso = LassoCV(cv=5)  # 5-fold CV, automatic alpha range
elastic = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 1.0], cv=5)
```

---

### 4.4.5 Bayesian Interpretation of Ridge & Lasso

This beautiful connection was covered in Module 2 (MAP estimation). Here's the summary:

| Regularization | Bayesian Equivalent | Prior on Weights |
|:-:|:-:|:-:|
| None (OLS) | Maximum Likelihood (MLE) | Uniform (no prior) |
| Ridge ($L_2$) | MAP with Gaussian prior | $\beta_j \sim \mathcal{N}(0, \sigma^2)$ |
| Lasso ($L_1$) | MAP with Laplacian prior | $\beta_j \sim \text{Laplace}(0, b)$ |

The **Gaussian prior** (Ridge) believes weights are normally distributed around 0 — small values are likely, large values are unlikely, but nothing is exactly zero.

The **Laplacian prior** (Lasso) has a sharp peak at 0 — it strongly believes many weights should BE exactly zero.

---

## 4.5 Regression Diagnostics

After fitting a regression model, you must **check if the model is valid**. Diagnostics help you find problems.

### 4.5.1 Residual Analysis

**Residuals** = $e_i = y_i - \hat{y}_i$ (actual minus predicted)

#### Residuals vs. Fitted Values Plot

Plot residuals ($e_i$) on the y-axis vs. fitted values ($\hat{y}_i$) on the x-axis.

**What to look for:**

```
GOOD (random scatter):      BAD (pattern → non-linearity):
  e │   ·  ·                  e │   · ·
    │ ·  ·  · ·                 │ ·      ·
    │──·──·──·──                │──────────·──
    │·  ·    ·                  │            ·
    │  ·  ·                     │          ·
    └──────── ŷ                 └──────── ŷ

BAD (funnel → heteroscedasticity):
  e │          · ·
    │       · · ·
    │     ··
    │───·────────
    │  ·
    └──────── ŷ
```

- **Random scatter around 0:** Good! Assumptions hold.
- **Pattern (curve):** Non-linearity → try polynomial features or non-linear model.
- **Funnel shape (spread changes):** Heteroscedasticity → transform target (log), use weighted regression, or use robust standard errors.

#### Q-Q Plot (Normality Check)

Plots the **theoretical quantiles** (normal distribution) vs. **actual quantiles** (your residuals).

- **Points on the line:** Residuals are normally distributed ✅
- **Points curving away at the ends:** Heavy or light tails
- **S-shape:** Skewness

#### Scale-Location Plot

Plot $\sqrt{|\text{standardized residuals}|}$ vs. fitted values.

Should be a **flat, horizontal band**. If it slopes, there's heteroscedasticity.

---

### 4.5.2 Influential Points

Some data points can **disproportionately influence** the regression line. Removing a single point could dramatically change the coefficients.

#### Cook's Distance

Measures how much the regression **changes** when you remove one data point:

$$D_i = \frac{\sum_{j=1}^{n}(\hat{y}_j - \hat{y}_{j(i)})^2}{p \cdot MSE}$$

**Rule of thumb:** Points with $D_i > 1$ (or $> 4/n$) are highly influential.

#### Leverage

Measures how **unusual** a data point's feature values are (how far it is from the center of the feature space).

$$h_{ii} = \text{diagonal elements of } \mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$$

High leverage = point is in an unusual part of the feature space (outlier in $X$-space). A high-leverage point with a large residual is especially influential.

#### DFBETAS

Measures how much each coefficient $\beta_j$ changes when point $i$ is removed. Identifies which coefficient is affected by which point.

---

### 4.5.3 Heteroscedasticity Tests

#### Breusch-Pagan Test

**$H_0$:** Errors have constant variance (homoscedasticity).
**$H_1$:** Variance of errors depends on the independent variables.

Regresses squared residuals on the features. If the regression is significant → heteroscedasticity exists.

#### White's Test

More general than Breusch-Pagan — also tests for non-linear relationships between residual variance and features.

---

### 4.5.4 Autocorrelation

#### Durbin-Watson Test

Tests if residuals are correlated with their lagged values (common in time-series data).

$$DW = \frac{\sum_{i=2}^{n}(e_i - e_{i-1})^2}{\sum_{i=1}^{n} e_i^2}$$

| DW Value | Interpretation |
|:---:|:---|
| $\approx 2$ | No autocorrelation ✅ |
| $< 1.5$ | Positive autocorrelation (errors follow each other) |
| $> 2.5$ | Negative autocorrelation (errors alternate) |

---

## 4.6 Comparison: OLS vs Ridge vs Lasso vs Elastic Net

| | **OLS** | **Ridge ($L_2$)** | **Lasso ($L_1$)** | **Elastic Net** |
|---|---|---|---|---|
| **Penalty** | None | $\lambda\sum\beta_j^2$ | $\lambda\sum|\beta_j|$ | $\lambda[\alpha\sum|\beta_j| + (1-\alpha)\sum\beta_j^2]$ |
| **Coefficients** | Can be large | Shrunk toward 0 | Some exactly 0 | Mix: some 0, rest shrunk |
| **Feature selection** | ❌ No | ❌ No | ✅ Yes | ✅ Yes |
| **Multicollinearity** | ❌ Fails | ✅ Handles | ⚠️ Picks one | ✅ Groups correlated |
| **Closed-form** | ✅ Yes | ✅ Yes | ❌ No (iterative) | ❌ No (iterative) |
| **Best when** | Few features, no collinearity | Many moderate features | Few important features | Correlated + sparse |
| **Bayesian prior** | Uniform | Gaussian | Laplacian | Mix |

---

## 4.7 Summary & Key Takeaways

| Concept | Key Point |
|---------|-----------|
| OLS | Minimizes squared errors. Closed-form solution: $(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ |
| LINE Assumptions | Linearity, Independence, Normality, Equal variance |
| $R^2$ | Proportion of variance explained. Use Adjusted $R^2$ for comparing models. |
| Multicollinearity | Correlated features → unstable coefficients. Detect with VIF. Fix with Ridge. |
| Ridge | $L_2$ penalty. Shrinks, never zeros. Solves multicollinearity. |
| Lasso | $L_1$ penalty. Sparse solutions. Automatic feature selection. |
| Elastic Net | Combines $L_1 + L_2$. Best for correlated + sparse scenarios. |
| Regularization | $\lambda$ controls model complexity. Choose via cross-validation. |
| Diagnostics | Check residuals, influential points, heteroscedasticity. |

---

## 4.8 Interview Questions

1. **Derive the OLS solution** using the normal equation.
2. **What are the assumptions of linear regression?** What happens when each is violated?
3. **What is multicollinearity?** How do you detect and fix it?
4. **Explain Ridge vs Lasso.** When would you use each?
5. **Why does $L_1$ create sparsity but $L_2$ doesn't?** (Geometric explanation)
6. **What is Elastic Net?** When is it preferred over Lasso?
7. **What is the Bayesian interpretation of regularization?**
8. **How do you choose the regularization parameter $\lambda$?**
9. **What is $R^2$?** Can it be negative? When?
10. **What is Cook's Distance?** How do you identify influential points?
11. **When would you use gradient descent instead of the normal equation?**
12. **What is heteroscedasticity?** How do you detect and handle it?

---

*← Previous: Module 3 — Data Preprocessing | Next: Module 5 — Linear Models (Classification) →*
