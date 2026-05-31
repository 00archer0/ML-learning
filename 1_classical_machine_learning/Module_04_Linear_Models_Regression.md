# Module 4: Linear Models (Regression)

---

> 📝 **Why start with Linear Regression?** It is the **absolute foundation** of all machine learning models. Every crucial concept you will encounter in ML — loss functions, optimization, regularization, bias-variance tradeoff, and overfitting — is introduced right here. Master Linear Regression, and you will understand 80% of machine learning.

---

## 🗺️ The End-to-End Linear Regression Journey

Instead of studying equations and code separately, we will walk through a real-world machine learning project in chronological order:

```
┌─────────────────────────────────┐      ┌─────────────────────────────────┐      ┌─────────────────────────────────┐
│  Phase 1: Hypothesis & Models   │ ────> │  Phase 2: Define Loss Function  │ ────> │    Phase 3: Solve/Optimize     │
└─────────────────────────────────┘      └─────────────────────────────────┘      └─────────────────────────────────┘
                                                                                                   │
                                                                                                   ▼
┌─────────────────────────────────┐      ┌─────────────────────────────────┐      ┌─────────────────────────────────┐
│     Phase 6: Regularization     │ <──── │  Phase 5: Multicollinearity     │ <──── │    Phase 4: Assumptions & LINE  │
└─────────────────────────────────┘      └─────────────────────────────────┘      └─────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐      ┌─────────────────────────────────┐
│  Phase 7: Scoring & Metrics     │ ────> │  Phase 8: Model Finalization    │
└─────────────────────────────────┘      └─────────────────────────────────┘
```

---

### Phase 1: Hypothesis Formulation & Model Selection

This is where we define the "shape" of the relationship we expect to see in our data.

#### 1.1 Simple Linear Regression (One Input Feature)
We want to draw the **best possible straight line** to predict one target ($y$) using one input feature ($x$).

##### Mathematical Formulation:
$$y = \beta_0 + \beta_1 x + \epsilon$$

Where:
* $y$ = **Target variable** (e.g., House Price — what we want to predict).
* $x$ = **Input feature** (e.g., Square Footage — the information we have).
* $\beta_0$ = **Intercept** (the starting point: where the line hits the y-axis when $x = 0$).
* $\beta_1$ = **Slope** (how much $y$ changes for every 1-unit increase in $x$).
* $\epsilon$ = **Error term** (unavoidable noise: random real-world factors we cannot predict).

##### Simple Interpretation:
If our model learns that $\text{Price} = 10 + 2.5 \times \text{Size}$, it means:
* The starting house price is **\$10k** ($\beta_0 = 10$).
* For every additional 1 unit increase in size, the price goes up by **\$2.5k** on average ($\beta_1 = 2.5$).

> 🗣️ **How to explain this in an interview:**
> *"Simple Linear Regression models the relationship between a single input feature and a target variable by fitting a straight line. The equation is defined by an intercept, representing the baseline value when the feature is zero, and a slope coefficient, representing the average change in the target for a one-unit increase in that feature."*

---

#### 1.2 Multiple Linear Regression (Many Input Features)
In the real world, we use multiple features at once (e.g., predicting house price using Size, Bedrooms, and Age).

##### Mathematical Formulation:
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p + \epsilon$$

##### Clean Matrix Form:
Instead of writing a long list of features, we write it in a clean matrix form:
$$\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$$

Where:
* $\mathbf{y}$ is a list of all actual target values ($n \times 1$ vector).
* $\mathbf{X}$ is a grid of our feature values ($n \times (p+1)$ matrix, with a column of `1`s added for the intercept $\beta_0$).
* $\boldsymbol{\beta}$ is the list of weights we want to learn ($(p+1) \times 1$ vector).
* $\boldsymbol{\epsilon}$ is the list of random errors ($n \times 1$ vector).

> 🗣️ **How to explain this in an interview:**
> *"Multiple Linear Regression extends the simple model to accommodate multiple independent features. Mathematically, it is represented as a matrix equation where we solve for a vector of coefficients $\boldsymbol{\beta}$. Each coefficient represents the isolated effect of that feature on the target while holding all other features constant."*

---

#### 1.3 Polynomial Regression (Fitting Curves)
Sometimes the relationship is **not a straight line**—it curves. 

```
Linear (Straight):      Polynomial (Curved):
y │      ·  ·         y │         ·
  │    ·  ·             │       ·
  │  ·  ·               │     ·
  │·  ·                 │   ·  ·
  │·                    │  ·    ·
  └──────── x           └──────── x
```

##### The Solution:
Instead of abandoning our linear model, we use a simple trick: we square or cube our input features ($x^2, x^3$) and feed them into our model as if they were separate features:
$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \ldots + \beta_d x^d$$

> ⚠️ **Crucial Interview Point:** This is **still a linear model**! It is curved on the graph, but it is linear in its coefficients ($\boldsymbol{\beta}$). The exponents are only on the features ($x$), not the weights ($\beta$).

##### Finding the Right Curve (Degree Selection):
* **Degree 1:** Underfits (too simple—draws a straight line over a curve).
* **Degree 2 to 3:** Fits well (captures natural real-world curves).
* **Degree 10+:** Overfits severely (gets highly wiggly and tries to touch every single dot, capturing random noise instead of the true pattern).

> 🗣️ **How to explain this in an interview:**
> *"Polynomial Regression captures curved relationships by introducing higher-degree feature terms like $x^2$ and $x^3$. Crucially, the model remains mathematically linear in its parameters $\boldsymbol{\beta}$, meaning we can still solve it analytically. We must use cross-validation to select the degree, as excessively high degrees lead to severe overfitting."*

---

### Phase 2: Defining the Cost (Loss) Function

To find the best weights ($\boldsymbol{\beta}$), we need a mathematical tool to define what a "bad" guess looks like.

#### 2.1 The Objective: Sum of Squared Errors (SSE)
We measure our model's mistakes by calculating the vertical distance between each real data point ($y_i$) and our predicted line ($\hat{y}_i$). We square these errors and add them together:
$$\text{SSE}(\boldsymbol{\beta}) = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{n} (y_i - \beta_0 - \beta_1 x_i)^2$$

---

#### 2.2 Why Squared Errors? (Why not absolute values?)
1. **Differentiability (Smooth Math):** The squared function $x^2$ is smooth and has a nice curve. Taking its derivative (calculus) is easy everywhere. The absolute value function $|x|$ has a sharp corner at zero, where its derivative is undefined, making exact optimization much harder.
2. **Outlier Sensitivity (The Penalty System):** Squaring penalizes large errors heavily. A small mistake of $2$ costs $2^2 = \mathbf{4}$, but a large mistake of $10$ costs $10^2 = \mathbf{100}$. This forces the model to prioritize avoiding huge errors.
3. **The Gaussian Connection:** If we assume that the noise in our data follows a standard bell curve (Gaussian distribution), minimizing squared errors is mathematically identical to finding the absolute most likely parameters (Maximum Likelihood Estimation).

---

#### 2.3 Deeper Intuitions of OLS (Ordinary Least Squares)

> 💡 **The Spring Metaphor (Physical Intuition)**
> Imagine a metal rod (the regression line) floating among a cloud of data points. If you attach a **vertical spring** from every data point to the rod, the rod will bounce, rotate, and eventually settle into a state of mechanical equilibrium. Because a spring's potential energy is proportional to the **square** of its stretch ($E = \frac{1}{2}k\Delta y^2$), the physical resting position of the rod is **exactly** the OLS solution.

> 🌐 **Why is it called "Ordinary"?**
> It is "ordinary" because it is the simplest case: every data point is weighted equally, and we assume our input features are 100% accurate (only the target $y$ contains errors). Other variants include:
> * **Weighted Least Squares (WLS):** Weights reliable points more than noisy ones.
> * **Generalized Least Squares (GLS):** Used when errors are correlated (like time series).
> * **Total Least Squares (TLS):** Measures perpendicular distances to the line (assumes both $x$ and $y$ have errors).

> 📐 **The Shadow Projection (Geometric Intuition)**
> Think of your actual target values as a vector $\mathbf{y}$ floating in space, and your features as a flat floor (a plane). Since the target vector doesn't lie perfectly on the floor, our best approximation $\hat{\mathbf{y}}$ is the **orthogonal projection** (the direct overhead shadow) of $\mathbf{y}$ onto the floor. For this shadow to be the closest possible point, the error vector $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ must stand perfectly perpendicular to the floor, which directly derives the Normal Equation: $\mathbf{X}^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = 0$.

> 🗣️ **How to explain this in an interview:**
> *"OLS is the standard algorithm for fitting a linear regression line. It works by minimizing the sum of the squared differences between observed values and predictions. We square these residuals because it penalizes large errors heavily, ensures a mathematically smooth, convex loss function with a single global minimum, and represents the maximum likelihood estimator under the assumption of Gaussian noise."*

---

### Phase 3: Finding the Best Parameters (Optimization)

Once we have our objective (minimize SSE), how do we actually calculate the best weights?

#### 3.1 The Analytical Path: The Normal Equation
Instead of guessing and iterating, we can solve for the optimal weights in a single calculation step:
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

##### Simple Case Derivation (Algebra):
Take the partial derivatives of the SSE formula with respect to the intercept ($\beta_0$) and slope ($\beta_1$), set them to zero, and solve:
$$\hat{\beta}_1 = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sum(x_i - \bar{x})^2} = \frac{\text{Cov}(X, Y)}{\text{Var}(X)}$$
$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$
> 🔑 **Key Insight:** The slope is simply the covariance of X and Y divided by the variance of X. The line is mathematically guaranteed to pass through the average of your data $(\bar{x}, \bar{y})$.

##### Matrix Derivation (Linear Algebra):
Minimize the matrix loss function:
$$L = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{y}^T\mathbf{y} - 2\boldsymbol{\beta}^T\mathbf{X}^T\mathbf{y} + \boldsymbol{\beta}^T\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}$$

Take the gradient with respect to $\boldsymbol{\beta}$, set it to zero, and isolate $\boldsymbol{\beta}$:
$$\nabla_{\boldsymbol{\beta}} L = -2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = 0 \implies \mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{X}^T\mathbf{y} \implies \hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$

---

#### 3.2 The Iterative Path: Gradient Descent
If your data has too many features, inverting the matrix $(\mathbf{X}^T\mathbf{X})^{-1}$ becomes incredibly slow. Instead, we use **Gradient Descent**: we start with random weights, calculate the slope of the error, and take small steps downhill until we reach the bottom.

##### Normal Equation vs. Gradient Descent:
| Attribute | **Normal Equation (Analytical)** | **Gradient Descent (Iterative)** |
|:---|:---|:---|
| **Speed** | Instant one-step solution | Takes many iterations to converge |
| **Complexity** | $O(p^3)$ due to matrix inversion | $O(knp)$ — highly efficient |
| **Feature Scale** | Slows down drastically if $p > 10,000$ | Handles millions of features easily |
| **Hyperparameters** | None (no tuning required) | Requires tuning learning rate ($\alpha$) and epochs |

> 🗣️ **How to explain this in an interview:**
> *"The Normal Equation is the exact mathematical solution to OLS, defined as $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$. While it computes the optimal weights instantly in one step, it requires inverting a matrix, which has a cubic computational complexity of $O(p^3)$ relative to the number of features. For high-dimensional datasets with more than 10,000 features, we switch to Gradient Descent, which optimizes the weights iteratively and scales much better."*

---

### Phase 4: Checking the Foundations (Assumptions & Diagnostics)

We cannot trust our regression line unless our data satisfies four fundamental rules, remembered by the acronym **LINE**.

#### 4.1 The LINE Assumptions

##### 1. **L**inearity:
The actual relationship between features and target must be a straight line.
* **If Violated:** The model will systematically under- or over-predict.
* **How to Fix:** Transform your features (e.g., use $x^2$) or use non-linear models.

##### 2. **I**ndependence:
The errors we make on one prediction must not correlate with errors we make on another (no autocorrelation).
* **If Violated:** Standard errors will be wrong, leading to unreliable hypothesis tests (falsely claiming features are significant when they are not).
* **How to Check:** Durbin-Watson test (should score $\approx 2.0$).

##### 3. **N**ormality of Errors:
Our errors (residuals) should be normally distributed around zero (forming a symmetric bell curve).
* **If Violated:** Unbiasedness still holds, but confidence intervals and p-values become untrustworthy.
* **How to Check:** Look at a Q-Q Plot (dots should form a straight diagonal line).

##### 4. **E**qual Variance (Homoscedasticity):
The spread of our errors must remain constant. We shouldn't make tiny errors for small predictions and massive errors for large predictions (which forms a "funnel" shape).

```
Homoscedastic (Equal Spread - Good):     Heteroscedastic (Funnel Spread - Bad):
y │    · ·                             y │         · ·  ·
  │  ·  ·  ·                             │       · ·
  │ ·· ·· ·                              │     ·· ·
  │·  ·  ··                              │   · ··
  │ ·· ·                                 │  ··
  └──────── x                            └──────── x
```

* **If Violated:** Standard errors are biased, meaning you cannot trust your t-tests or p-values.
* **How to Fix:** Transform the target variable (e.g., use $\log(y)$ instead of $y$).

> 🗣️ **How to explain this in an interview:**
> *"Linear regression relies on the LINE assumptions: Linearity, Independence of errors, Normality of residuals, and Equal variance of errors—also known as homoscedasticity. If homoscedasticity is violated, our errors display heteroscedasticity (a funnel shape), which biases our standard errors and invalidates our hypothesis tests and p-values. We diagnose this visually using a Residuals vs. Fitted plot."*

---

#### 4.2 Outlier & Influence Diagnostics
Some data points can completely ruin our model by pulling the regression line toward themselves.

* **Leverage ($h_{ii}$):** Measures how extreme a data point's input features are (e.g., a 10,000 sqft house in a dataset of 1,000 sqft apartments).
* **Cook's Distance ($D_i$):** Measures how much *all* of our model's predictions change if we delete point $i$. If a single point shifts the entire model drastically ($D_i > 1$), it is highly influential and should be investigated.
* **DFBETAS:** Shows exactly how much each individual weight ($\beta_j$) shifts when a specific point is removed.

> 🗣️ **How to explain this in an interview:**
> *"To detect outliers that distort our regression line, we measure Leverage and Cook's Distance. Leverage identifies data points with extreme feature values, while Cook's Distance measures the overall shift in all model predictions when a single data point is removed. Any point with a Cook's Distance greater than 1 is considered highly influential and must be checked for data errors."*

---

### Phase 5: Handling Multi-Variable Complications (Multicollinearity)

When building multiple linear regressions, our features can interfere with one another.

#### 5.1 What is Multicollinearity?
This happens when two or more input features are **highly correlated** with each other. They carry redundant information (e.g., trying to predict house price using both "Size in sqft" and "Size in sq-meters").

#### 5.2 Why is it a Severe Problem?
1. **Instability:** Small changes in the training data cause the learned weights ($\boldsymbol{\beta}$) to swing wildly.
2. **Loss of Interpretability:** If Size and Bedrooms are collinear, the model cannot isolate their individual effects. It might assign a massive weight to Bedrooms and a negative weight to Size.
3. **Inflated Standard Errors:** The standard errors of our weights become huge, rendering p-values massive. Significant features will falsely look completely insignificant.

> ⚠️ **Key Interview Hack:** Multicollinearity **does NOT reduce prediction accuracy!** The model can still predict $y$ perfectly fine. It only breaks weight stability and statistical interpretation.

#### 5.3 Detection
We calculate the **Variance Inflation Factor (VIF)** for each feature. VIF measures how much a feature can be predicted by all the other features combined:
$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
* $\text{VIF} = 1$: No collinearity.
* $\text{VIF} \ge 5$: Moderate collinearity (keep an eye on it).
* $\text{VIF} > 10$: Severe collinearity (must be fixed).

#### 5.4 Treatment
* **Drop one variable:** Remove the collinear variable with the highest VIF.
* **Combine variables:** Blend them (e.g., create a single "volume" feature from height and width).
* **Use Regularization:** Apply Ridge Regression, which stabilizes the unstable matrix calculation.

> 🗣️ **How to explain this in an interview:**
> *"Multicollinearity occurs when independent features are highly correlated, making it impossible for the model to isolate their individual effects. This inflates the standard errors of our coefficients, causing them to swing wildly and yielding falsely high p-values. Crucially, multicollinearity does not hurt prediction accuracy—it only breaks model interpretability. We diagnose it using Variance Inflation Factors (VIF) and resolve it by dropping features, combining them, or applying Ridge regularization."*

---

### Phase 6: Fighting Overfitting (Regularized Regression)

If we have too many features, our model will overfit: it will memorize the training data's noise and fail on new data. We prevent this using **Regularization**—adding a penalty for large weights.

$$\text{Regularized Loss} = \text{Training Error (MSE)} + \lambda \times \text{Penalty on weights}$$

The parameter $\lambda$ (lambda) controls the penalty strength:
* $\lambda = 0$: Standard OLS (no penalty).
* $\lambda \to \infty$: Penalty is massive; all weights are forced to 0 (underfitting).

---

#### 6.1 Ridge Regression ($L_2$ Regularization)
Adds the sum of **squared weights** as a penalty.

##### Loss Function:
$$\min_{\boldsymbol{\beta}} \text{MSE} + \lambda \sum_{j=1}^p \beta_j^2$$

##### Key Properties:
* **Solves Multicollinearity:** Stabilizes the unstable matrix calculation by adding $+\lambda \mathbf{I}$, ensuring it is always invertible.
* **Shrinkage:** Shrinks all weights close to zero, but **never exactly to zero**. All features are kept in the model.
* **Bayesian Interpretation:** Equivalent to MLE with a **Gaussian (Normal) prior** on weights.

---

#### 6.2 Lasso Regression ($L_1$ Regularization)
Adds the sum of **absolute weights** as a penalty.

##### Loss Function:
$$\min_{\boldsymbol{\beta}} \text{MSE} + \lambda \sum_{j=1}^p |\beta_j|$$

##### Key Properties:
* **Sparsity:** Drives redundant or useless weights **exactly to zero**. This performs automatic **feature selection**.
* **Iterative Only:** No analytical closed-form solution exists; solved via coordinate descent.
* **Bayesian Interpretation:** Equivalent to MLE with a **Laplacian prior** on weights.

##### Why Lasso ($L_1$) Creates Sparsity (Geometric Explanation):
The $L_2$ (Ridge) constraint is a circle, while the $L_1$ (Lasso) constraint is a diamond with sharp corners resting directly on the axes.

```
L2 (Ridge Circle):             L1 (Lasso Diamond):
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

Our MSE contour lines expand outwards from our OLS solution ($\bullet$).
* **Ridge (circle):** The contour line touches the circle smoothly, where both $\beta_1$ and $\beta_2$ are small but non-zero.
* **Lasso (diamond):** The contour line is highly likely to hit a sharp corner of the diamond lying directly on an axis (where one coefficient is **exactly zero**).

---

#### 6.3 Elastic Net (Combined $L_1 + L_2$)
Combines both penalties using a mixing ratio $\alpha$:
$$\min_{\boldsymbol{\beta}} \text{MSE} + \lambda \left[\alpha \sum |\beta_j| + (1-\alpha) \sum \beta_j^2\right]$$
* **Why use it:** If you have a group of highly correlated features, Lasso will arbitrarily pick *one* and drop the rest. Elastic Net will select the entire group together (due to Ridge) while maintaining sparsity (due to Lasso).

> 🗣️ **How to explain this in an interview:**
> *"Regularization prevents overfitting by penalizing large coefficients. Ridge Regression ($L_2$) adds a squared weight penalty, which shrinks all coefficients toward zero and stabilizes multicollinearity, though it retains all features. Lasso ($L_1$) adds an absolute weight penalty, which drives coefficients exactly to zero to perform automatic feature selection. The geometric reason for this is that Lasso's diamond-shaped constraint has sharp corners on the axes, which are highly likely to intersect our loss contours, whereas Ridge's circular constraint does not. Elastic Net combines both, making it ideal for grouping correlated features in high-dimensional settings."*

---

### Phase 7: Scoring & Evaluation Metrics

After training, how do we score our model's performance on unseen test data?

#### 7.1 Distance-Based Metrics (Error Scales)

* **Mean Absolute Error (MAE):** The average raw distance our predictions are off.
  $$\text{MAE} = \frac{1}{n} \sum \lvert y_i - \hat{y}_i\rvert$$
  * *Interview Focus:* Highly robust to outliers. Extremely easy to explain to business stakeholders.
* **Mean Squared Error (MSE):** The average squared prediction error.
  $$\text{MSE} = \frac{1}{n} \sum (y_i - \hat{y}_i)^2$$
  * *Interview Focus:* Great for optimization because it is mathematically smooth. Hard to interpret because the units are squared.
* **Root Mean Squared Error (RMSE):** The square root of MSE.
  $$\text{RMSE} = \sqrt{\text{MSE}}$$
  * *Interview Focus:* Pulls the units back to the original target scale while remaining highly sensitive to large mistakes. Excellent for identifying catastrophic failures.

---

#### 7.2 Proportional Variance Metrics (Relative Scores)

* **Coefficient of Determination ($R^2$):** Tells you the percentage of target variance captured by the model (scored from 0 to 1).
  $$R^2 = 1 - \frac{\text{Residual Sum of Squares}}{\text{Total Sum of Squares}} = 1 - \frac{SS_{res}}{SS_{tot}}$$
* **Adjusted $R^2$:** Standard $R^2$ always increases as you add more features, even if they are random noise. Adjusted $R^2$ solves this by penalizing the score based on the number of features:
  $$R^2_{adj} = 1 - \frac{(1 - R^2)(n - 1)}{n - p - 1}$$

> 🗣️ **How to explain this in an interview:**
> *"To evaluate regression models, we look at MAE, RMSE, and Adjusted $R^2$. MAE is robust to outliers and represents the average raw prediction error in original units. RMSE is sensitive to large mistakes because it squares errors before taking the root, making it perfect for detecting severe model failures. We use Adjusted $R^2$ over standard $R^2$ because standard $R^2$ artificially increases whenever any new feature is added, whereas Adjusted $R^2$ penalizes feature additions that do not contribute genuine predictive power."*

---

### Phase 8: Model Finalization & Production Readiness

Before launching, we use a clear flowchart to choose the right model, and then compile a production-ready, clean pipeline.

#### 8.1 Model Selection Flowchart

```
                          ┌──────────────────────────┐
                          │   How many features?     │
                          └──────────────────────────┘
                                   │        │
                     Few (< 10)    │        │   Many (> 50)
                     ┌─────────────┘        └─────────────┐
                     ▼                                    ▼
       ┌───────────────────────────┐        ┌───────────────────────────┐
       │   Any Multicollinearity?  │        │   Are features sparse?    │
       │     (Check VIF > 5)       │        │     (Mostly noise?)       │
       └───────────────────────────┘        └───────────────────────────┘
          │                     │              │                     │
      No  │                 Yes │          Yes │                 No  │
          ▼                     ▼              ▼                     ▼
     ┌─────────┐           ┌─────────┐    ┌─────────┐           ┌─────────┐
     │   OLS   │           │  Ridge  │    │  Lasso  │           │ Elastic │
     │  Model  │           │  Model  │    │  Model  │           │   Net   │
     └─────────┘           └─────────┘    └─────────┘           └─────────┘
```

---

#### 8.2 Production-Ready Code Pipeline
The complete, end-to-end implementation: loading data, treating multicollinearity, standardizing, cross-validating regularization, scoring, and saving the final model to disk.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
import joblib

# 1. Generate Dummy House Data
np.random.seed(42)
n_samples = 200
sqft = np.random.normal(1800, 400, n_samples)
bedrooms = np.random.randint(2, 5, n_samples)
# Collinear feature: size in square-meters (highly correlated with sqft)
sqm = (sqft * 0.0929) + np.random.normal(0, 1, n_samples)
# Target: price in thousands of dollars
price = 50 + (0.15 * sqft) + (15 * bedrooms) + np.random.normal(0, 10, n_samples)

df = pd.DataFrame({'SqFt': sqft, 'Bedrooms': bedrooms, 'SqM': sqm, 'Price': price})

# 2. Split Features & Target
X = df[['SqFt', 'Bedrooms', 'SqM']]
y = df['Price']

# 3. Handle Multicollinearity: Calculate VIF
def calculate_vif(X_matrix):
    X_matrix_const = X_matrix.copy()
    X_matrix_const['const'] = 1.0  # Add constant for intercept
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_matrix_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_matrix_const.values, i) for i in range(X_matrix_const.shape[1])]
    return vif_data[vif_data['feature'] != 'const']

print("--- Initial VIF Scores ---")
print(calculate_vif(X))

# Action: Drop 'SqM' due to severe collinearity (VIF > 10)
X_clean = X.drop(columns=['SqM'])
print("\n--- Cleansed VIF Scores ---")
print(calculate_vif(X_clean))

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.2, random_state=42)

# 5. Standardize Features (Mandatory before applying regularization penalties!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Fit Cross-Validated Ridge Regression (L2) to stabilize coefficients
print("\n--- Training RidgeCV ---")
ridge_cv = RidgeCV(alphas=np.logspace(-3, 3, 100), cv=5)
ridge_cv.fit(X_train_scaled, y_train)
print(f"Optimal Alpha Selected: {ridge_cv.alpha_:.4f}")

# 7. Make Predictions & Score Performance
y_pred = ridge_cv.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Final Test Set Evaluation Metrics ---")
print(f"Mean Absolute Error (MAE)  : {mae:.4f} ($k)")
print(f"Root Mean Squared Error(RMSE): {rmse:.4f} ($k)")
print(f"Coefficient of Determination(R2): {r2:.4f}")

# 8. Model Finalization & Saving
production_pipeline = {
    'scaler': scaler,
    'model': ridge_cv,
    'features': list(X_clean.columns)
}

model_filepath = 'final_linear_regression_model.joblib'
joblib.dump(production_pipeline, model_filepath)
print(f"\n✅ Pipeline successfully finalized and saved to '{model_filepath}'")
```

---

### Phase 9: High-Yield Interview Prep Questions

Here are the exact answers to the top interview questions based on your study guide:

#### Q1: Derive the OLS solution using matrix form.
* **Answer:** *"We start with the matrix loss function $L = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})$. Expanding this yields $\mathbf{y}^T\mathbf{y} - 2\boldsymbol{\beta}^T\mathbf{X}^T\mathbf{y} + \boldsymbol{\beta}^T\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}$. Taking the matrix gradient with respect to $\boldsymbol{\beta}$ gives $-2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}$. Setting this gradient to zero, we get the Normal Equation: $\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{X}^T\mathbf{y}$. Solving for $\boldsymbol{\beta}$ yields $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$."*

#### Q2: What are the linear regression assumptions, and how do you diagnose violations?
* **Answer:** *"The four assumptions are LINE: Linearity, Independence of errors, Normality of residuals, and Equal variance of errors (homoscedasticity). We check Linearity and Equal Variance using a Residuals vs. Fitted plot, checking for random vertical spread without patterns. We check Normality of residuals using a Q-Q plot, ensuring errors align along the diagonal. We check Independence using the Durbin-Watson statistic, looking for a score close to 2.0."*

#### Q3: What is multicollinearity and why is it a problem? How do you treat it?
* **Answer:** *"Multicollinearity is high correlation between independent features. It makes our learned coefficients unstable and highly sensitive to tiny data changes, resulting in falsely inflated standard errors and high p-values, which destroys coefficient interpretability. Crucially, it does not hurt prediction accuracy. We detect it using VIF, where a VIF > 10 indicates severe collinearity. We treat it by dropping one of the correlated features, combining features, or using Ridge regularization."*

#### Q4: Why does L1 regularization (Lasso) create sparsity while L2 (Ridge) does not?
* **Answer:** *"This is due to the geometric shape of their constraint regions. The $L_2$ penalty forms a circular constraint, so our loss contours touch it smoothly at coordinates where both coefficients are non-zero. The $L_1$ penalty forms a diamond-shaped constraint with sharp corners resting directly on the axes. The expanding loss contours are highly likely to hit one of these sharp corners first, driving the other coefficients exactly to zero and producing a sparse model."*

#### Q5: When would you use Elastic Net over Lasso?
* **Answer:** *"We prefer Elastic Net over Lasso in two main scenarios: first, when we have highly correlated features, where Lasso will arbitrarily select only one feature, whereas Elastic Net selects the entire group together; and second, when the number of features $p$ is larger than the number of samples $n$, since Lasso can select at most $n$ features, while Elastic Net can bypass this limitation."*

#### Q6: What is the difference between R-squared and Adjusted R-squared?
* **Answer:** *"R-squared measures the proportion of target variance explained by our model. However, standard R-squared always increases or stays the same when you add new features, even if they are random noise. Adjusted R-squared solves this by introducing a penalty based on the number of features. It will only increase if the new feature improves predictions more than expected by chance, making it the correct metric for comparing models with different feature counts."*

---

*← Previous: Module 3 — Data Preprocessing | Next: Module 5 — Linear Models (Classification) →*
