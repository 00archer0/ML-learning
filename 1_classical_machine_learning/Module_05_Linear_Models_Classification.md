# Module 5: Linear Models (Classification)

---

> 📝 **Continuation from Module 4:** In Module 4, we used linear models to predict continuous values (regression). Now we adapt the same framework to predict **categories** (classification). The transition from regression to classification is one of the most elegant ideas in ML.

---

## 5.1 Logistic Regression

Despite its name, Logistic Regression is a **classification** algorithm, not a regression one. It's one of the most fundamental and widely-used classifiers in ML.

### 5.1.1 From Linear Regression to Classification

**The problem:** Linear Regression outputs any real number ($-\infty$ to $+\infty$). But for binary classification, we need a **probability** between 0 and 1.

**Naive approach:** Fit a linear regression and use a threshold (predict class 1 if $\hat{y} > 0.5$). 

**Why it fails:**
- Linear regression can predict values outside $[0, 1]$ (e.g., -0.3 or 1.7 — these aren't valid probabilities)
- The linear boundary is sensitive to outliers far from the decision boundary
- MSE is not the right loss function for classification

**The solution:** Squash the linear output through a function that maps $(-\infty, +\infty)$ to $(0, 1)$. That function is the **sigmoid function**.

---

### 5.1.2 The Sigmoid (Logistic) Function

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Where $z = \boldsymbol{\beta}^T\mathbf{x} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p$

**Properties of the sigmoid:**

| Property | Value/Description |
|----------|-------------------|
| **Range** | $(0, 1)$ — always a valid probability |
| $\sigma(0)$ | $0.5$ |
| $\sigma(+\infty)$ | $1$ |
| $\sigma(-\infty)$ | $0$ |
| **Symmetry** | $\sigma(-z) = 1 - \sigma(z)$ |
| **Derivative** | $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ — elegant! |

```
σ(z)
1.0 │                    ─────────
    │                  ╱
    │                ╱
0.5 │ ─ ─ ─ ─ ─ ─ ●
    │            ╱
    │          ╱
0.0 │─────────
    └────────────┬───────────→ z
                 0
```

The sigmoid smoothly transitions from 0 to 1, with the steepest change around $z = 0$.

**The complete Logistic Regression model:**

$$P(y = 1 | \mathbf{x}) = \sigma(\boldsymbol{\beta}^T\mathbf{x}) = \frac{1}{1 + e^{-\boldsymbol{\beta}^T\mathbf{x}}}$$

The model outputs the **probability** that the input belongs to class 1.

---

### 5.1.3 Log-Odds (Logit Function)

The **inverse** of the sigmoid is the **logit function**, which converts a probability back to a log-odds:

$$\text{logit}(p) = \log\frac{p}{1-p} = \boldsymbol{\beta}^T\mathbf{x}$$

**What are odds?**

$$\text{Odds} = \frac{p}{1-p} = \frac{P(\text{event})}{P(\text{not event})}$$

| Probability | Odds | Interpretation |
|:---:|:---:|:---|
| 0.5 | 1:1 | Even chance |
| 0.75 | 3:1 | 3 times more likely to happen |
| 0.9 | 9:1 | Very likely |
| 0.1 | 1:9 | Very unlikely |

**Log-odds:** The natural logarithm of the odds. The log-odds is what the linear model computes:

$$\log\frac{p}{1-p} = \beta_0 + \beta_1 x_1 + \ldots + \beta_p x_p$$

**The key insight:** Logistic Regression is **linear in the log-odds space**. The relationship between features and the log-odds of the target is a straight line (hyperplane).

---

### 5.1.4 Maximum Likelihood Estimation for Logistic Regression

Unlike linear regression (which uses OLS/MSE), logistic regression is trained using **Maximum Likelihood Estimation**.

**Setup:** Each data point $(x_i, y_i)$ where $y_i \in \{0, 1\}$:

$$P(y_i | \mathbf{x}_i) = \hat{p}_i^{y_i} (1 - \hat{p}_i)^{1-y_i}$$

Where $\hat{p}_i = \sigma(\boldsymbol{\beta}^T\mathbf{x}_i)$

**Likelihood (product over all samples):**
$$L(\boldsymbol{\beta}) = \prod_{i=1}^{n} \hat{p}_i^{y_i} (1 - \hat{p}_i)^{1-y_i}$$

**Log-likelihood:**
$$\ell(\boldsymbol{\beta}) = \sum_{i=1}^{n} \left[y_i \log(\hat{p}_i) + (1-y_i)\log(1-\hat{p}_i)\right]$$

**We maximize log-likelihood**, which is equivalent to **minimizing the negative log-likelihood** — which is exactly the **Binary Cross-Entropy Loss**:

$$L_{BCE} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$

> 🔑 **The cross-entropy loss function is not arbitrary — it's the negative log-likelihood under the Bernoulli assumption.** This is the MLE connection we discussed in Module 2.

**There is no closed-form solution** for logistic regression. We must use iterative optimization:
- **Gradient descent** (most common in deep learning implementations)
- **Newton-Raphson / IRLS** (Iteratively Reweighted Least Squares — used by `sklearn` and `statsmodels`)

---

### 5.1.5 Decision Boundary

The **decision boundary** is the surface where $P(y=1|\mathbf{x}) = 0.5$, i.e., where $\boldsymbol{\beta}^T\mathbf{x} = 0$.

For 2 features:
$$\beta_0 + \beta_1 x_1 + \beta_2 x_2 = 0$$

This is a **straight line** (in 2D) or a **hyperplane** (in higher dimensions).

```
Feature 2
    │     · · · (class 1)
    │   · · ·  ╱
    │  · · ·  ╱  ○ ○
    │ · ·    ╱  ○ ○ ○
    │ · ·   ╱ ○ ○ ○
    │ ·    ╱ ○ ○ ○ ○
    │     ╱ ○ ○ ○
    └────╱────────── Feature 1
       Decision boundary
       (linear)
```

> 🔑 **Logistic Regression can only create LINEAR decision boundaries.** If the data requires a curved boundary, you need:
> - Polynomial features (adds $x_1^2$, $x_1 x_2$, etc. → curved boundary in original space)
> - A different model (SVM with kernel, neural networks, etc.)

---

### 5.1.6 Coefficient Interpretation (Odds Ratios)

In logistic regression, each coefficient $\beta_j$ has a specific interpretation:

$$\log\frac{p}{1-p} = \beta_0 + \beta_1 x_1 + \ldots + \beta_p x_p$$

**A one-unit increase in $x_j$ increases the log-odds by $\beta_j$.**

More intuitively, using the **odds ratio** $e^{\beta_j}$:

**A one-unit increase in $x_j$ multiplies the odds by $e^{\beta_j}$.**

**Example:** If $\beta_{income} = 0.03$:
- $e^{0.03} = 1.03$
- Interpretation: "For every $1 increase in income, the odds of approval increase by 3%"

| $\beta_j$ | $e^{\beta_j}$ | Interpretation |
|:---:|:---:|:---|
| $> 0$ | $> 1$ | Increasing $x_j$ increases odds of class 1 |
| $= 0$ | $= 1$ | $x_j$ has no effect |
| $< 0$ | $< 1$ | Increasing $x_j$ decreases odds of class 1 |
| $0.7$ | $2.01$ | Each unit increase doubles the odds |
| $-1.1$ | $0.33$ | Each unit increase cuts the odds to one-third |

> ⚠️ **Feature scaling affects interpretation.** If features are standardized, coefficients represent the effect of a **one-standard-deviation** change. Always know if your features are scaled when interpreting coefficients.

---

### 5.1.7 Regularized Logistic Regression

Just like linear regression, logistic regression can overfit — especially with many features. Add the same regularization penalties:

| Regularization | Loss Function | sklearn parameter |
|:-:|:---|:---|
| $L_2$ (Ridge) | $-\ell(\beta) + \lambda\|\boldsymbol{\beta}\|_2^2$ | `penalty='l2'` (default) |
| $L_1$ (Lasso) | $-\ell(\beta) + \lambda\|\boldsymbol{\beta}\|_1$ | `penalty='l1'` |
| Elastic Net | $-\ell(\beta) + \lambda[\alpha\|\boldsymbol{\beta}\|_1 + (1-\alpha)\|\boldsymbol{\beta}\|_2^2]$ | `penalty='elasticnet'` |

In sklearn's `LogisticRegression`, the hyperparameter is $C = 1/\lambda$:
- Large $C$ → weak regularization (more flexible, risk of overfitting)
- Small $C$ → strong regularization (simpler model, risk of underfitting)

> ⚠️ **sklearn uses $C$ (inverse of $\lambda$), not $\lambda$!** This confuses many people. Remember: $C \uparrow \Leftrightarrow \lambda \downarrow \Leftrightarrow$ less regularization.

---

### 5.1.8 Multiclass Extensions

Logistic Regression is inherently binary. For **more than 2 classes**, there are three approaches:

#### One-vs-Rest (OvR) / One-vs-All (OvA)

- Train **$K$ binary classifiers** (one for each class vs. all others)
- For class $k$: label class $k$ as positive, all others as negative → train classifier $k$
- At prediction: Run all $K$ classifiers, pick the class with the **highest probability**

**Example (3 classes: A, B, C):**
1. Classifier 1: A vs. (B, C)
2. Classifier 2: B vs. (A, C)
3. Classifier 3: C vs. (A, B)

**Pros:** Simple. Works with any binary classifier.
**Cons:** Class imbalance (each classifier sees an imbalanced problem). Classifiers are trained independently → probabilities may not be calibrated.

#### One-vs-One (OvO)

- Train $\binom{K}{2} = \frac{K(K-1)}{2}$ binary classifiers (one for each pair of classes)
- At prediction: Each classifier votes → majority wins

**Example (3 classes):** 3 classifiers: A vs B, A vs C, B vs C

**Pros:** Each classifier trains on smaller, balanced subsets.
**Cons:** Many classifiers for large $K$ (e.g., 100 classes → 4,950 classifiers).

#### Softmax / Multinomial Logistic Regression

**The native multi-class extension.** Instead of multiple binary classifiers, train **one model** with $K$ outputs:

$$P(y = k | \mathbf{x}) = \frac{e^{\boldsymbol{\beta}_k^T\mathbf{x}}}{\sum_{j=1}^{K} e^{\boldsymbol{\beta}_j^T\mathbf{x}}}$$

This is the **softmax function** — it converts a vector of raw scores into a probability distribution that sums to 1.

**Example:** Raw scores $[2.0, 1.0, 0.5]$ → softmax → $[0.59, 0.24, 0.17]$ (probabilities, sum = 1.0)

**Pros:** Principled. Probabilities are calibrated. Single model.
**Cons:** Assumes mutual exclusivity (each sample belongs to exactly one class).

> 🔑 **The cross-entropy loss generalizes to multi-class:** $L = -\sum_{k=1}^{K} y_k \log(\hat{p}_k)$ where $y_k$ is 1 for the true class and 0 otherwise (one-hot encoded target).

---

## 5.2 Linear Discriminant Analysis (LDA)

### 5.2.1 Generative vs. Discriminative Models

Before diving into LDA, let's understand two fundamentally different approaches to classification:

| | **Discriminative Models** | **Generative Models** |
|---|---|---|
| **What they learn** | The decision boundary directly: $P(y|\mathbf{x})$ | The data distribution per class: $P(\mathbf{x}|y)$ then use Bayes to get $P(y|\mathbf{x})$ |
| **Analogy** | Learn to distinguish cats from dogs directly | Learn what cats look like AND what dogs look like, then compare |
| **Examples** | Logistic Regression, SVM, Neural Networks | LDA, QDA, Naive Bayes, Gaussian Mixture Models |
| **Pros** | Often more accurate, fewer assumptions | Can generate new data, handles missing data, can work with less data |
| **Cons** | Can't generate data, need more training data | Assumptions may be wrong, less flexible |

**The key difference:** 
- **Discriminative:** Directly models $P(y|\mathbf{x})$ — "Given these features, what's the class?"
- **Generative:** Models $P(\mathbf{x}|y)$ and $P(y)$ — "What do the features look like for each class?" Then uses Bayes' theorem: $P(y|\mathbf{x}) \propto P(\mathbf{x}|y) P(y)$

---

### 5.2.2 LDA Assumptions

LDA makes three key assumptions about the data:

1. **Each class has a Gaussian (Normal) distribution:** $P(\mathbf{x}|y=k) = \mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma})$
2. **All classes share the same covariance matrix:** $\boldsymbol{\Sigma}_1 = \boldsymbol{\Sigma}_2 = \ldots = \boldsymbol{\Sigma}_K = \boldsymbol{\Sigma}$
3. **Features are continuous** (though it can handle discrete features approximately)

### 5.2.3 How LDA Works

**Step 1:** Estimate the parameters for each class:
- Class mean: $\boldsymbol{\mu}_k = \frac{1}{n_k}\sum_{i \in \text{class } k} \mathbf{x}_i$
- Shared covariance: $\boldsymbol{\Sigma} = \frac{1}{n - K}\sum_{k=1}^{K}\sum_{i \in \text{class } k} (\mathbf{x}_i - \boldsymbol{\mu}_k)(\mathbf{x}_i - \boldsymbol{\mu}_k)^T$
- Class prior: $P(y = k) = \frac{n_k}{n}$

**Step 2:** For a new point $\mathbf{x}$, assign it to the class $k$ that maximizes:

$$\delta_k(\mathbf{x}) = \mathbf{x}^T \boldsymbol{\Sigma}^{-1} \boldsymbol{\mu}_k - \frac{1}{2}\boldsymbol{\mu}_k^T \boldsymbol{\Sigma}^{-1} \boldsymbol{\mu}_k + \log P(y=k)$$

This is a **linear function** of $\mathbf{x}$ → the decision boundary between any two classes is a **straight line** (hyperplane).

### 5.2.4 Fisher's Criterion (The Intuition)

Fisher's approach to LDA provides a beautiful geometric intuition:

**Goal:** Find a projection direction $\mathbf{w}$ that **maximizes the separation between classes** while **minimizing the spread within each class**.

$$J(\mathbf{w}) = \frac{\text{Between-class variance}}{\text{Within-class variance}} = \frac{\mathbf{w}^T \mathbf{S}_B \mathbf{w}}{\mathbf{w}^T \mathbf{S}_W \mathbf{w}}$$

Where:
- $\mathbf{S}_B$ = **Between-class scatter matrix** (measures how far apart the class means are)
- $\mathbf{S}_W$ = **Within-class scatter matrix** (measures how spread out the data is within each class)

**Maximize $J(\mathbf{w})$:** Find the direction where classes are as **far apart** as possible and as **compact** as possible.

```
Bad projection:               Good projection (Fisher):
Classes overlap heavily        Classes well separated

  ·│○                           ·  │    ○
  ·│○                           · ·│  ○ ○
  ·│ ○                          ·  │  ○
  ─┼──→                         ───┼──→
```

The optimal $\mathbf{w}$ is the eigenvector of $\mathbf{S}_W^{-1}\mathbf{S}_B$ with the largest eigenvalue.

### 5.2.5 LDA as Dimensionality Reduction

LDA isn't just a classifier — it's also a **dimensionality reduction** technique:

- For $K$ classes, LDA projects data onto at most $K-1$ dimensions
- These dimensions maximize class separability
- Unlike PCA (which maximizes variance), **LDA maximizes class discrimination**

| | **PCA** | **LDA** |
|---|---|---|
| **Goal** | Maximize variance | Maximize class separation |
| **Supervised?** | ❌ No | ✅ Yes (uses labels) |
| **Max dimensions** | $\min(n, p)$ | $K - 1$ |
| **When to use** | General dimensionality reduction | When you want better classification |

### 5.2.6 Quadratic Discriminant Analysis (QDA)

**What if the covariance matrices are different for each class?** Then the decision boundary is no longer linear — it becomes **quadratic** (curved).

QDA relaxes LDA's equal-covariance assumption:
- Each class has its own covariance: $\boldsymbol{\Sigma}_k$ (instead of shared $\boldsymbol{\Sigma}$)
- The discriminant function includes a quadratic term in $\mathbf{x}$:

$$\delta_k(\mathbf{x}) = -\frac{1}{2}\log|\boldsymbol{\Sigma}_k| - \frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_k)^T\boldsymbol{\Sigma}_k^{-1}(\mathbf{x} - \boldsymbol{\mu}_k) + \log P(y=k)$$

**When to use QDA over LDA:**

| Scenario | Choice |
|----------|--------|
| Small dataset | **LDA** (fewer parameters to estimate → less overfitting) |
| Large dataset | **QDA** (can afford more parameters) |
| Classes have similar spread | **LDA** (equal covariance assumption holds) |
| Classes have very different spreads | **QDA** (relaxes the assumption) |

---

## 5.3 Perceptron & Linear Classifiers

### 5.3.1 The Perceptron

The **Perceptron** (Rosenblatt, 1957) is the simplest neural network — a single neuron. It's historically important as the **ancestor of all neural networks**.

**Model:**

$$\hat{y} = \text{sign}(\mathbf{w}^T\mathbf{x} + b) = \begin{cases} +1 & \text{if } \mathbf{w}^T\mathbf{x} + b > 0 \\ -1 & \text{otherwise} \end{cases}$$

No probability output — just a hard decision.

### 5.3.2 Perceptron Learning Rule

**Algorithm:**
1. Initialize weights to zeros (or small random values)
2. For each training sample $(\mathbf{x}_i, y_i)$:
   - If correctly classified: do nothing
   - If misclassified: update weights:
     $$\mathbf{w} \leftarrow \mathbf{w} + \alpha \cdot y_i \cdot \mathbf{x}_i$$
     $$b \leftarrow b + \alpha \cdot y_i$$
3. Repeat until no misclassifications (or max iterations)

**Intuition:** When a point is misclassified, move the decision boundary toward that point.

### 5.3.3 Convergence Guarantee

> **Perceptron Convergence Theorem:** If the data is **linearly separable**, the perceptron algorithm is guaranteed to converge (find a separating hyperplane) in a **finite number of steps**.

> ⚠️ **But if the data is NOT linearly separable, the perceptron will never converge.** It will oscillate forever. This is a fundamental limitation — and the reason more sophisticated algorithms (Logistic Regression, SVM) were developed.

### 5.3.4 Connection to Neural Networks

The Perceptron is a **single-layer, single-neuron** neural network:

```
  x₁ ──── w₁ ───┐
                  │
  x₂ ──── w₂ ───┼──→ Σ ──→ sign() ──→ ŷ
                  │
  x₃ ──── w₃ ───┘
                  │
  1  ──── b  ────┘ (bias)
```

By stacking multiple neurons into **layers**, you get a **Multi-Layer Perceptron (MLP)** — the foundation of deep learning. The key breakthrough was:
1. Using **differentiable activation functions** (sigmoid, ReLU) instead of the step function
2. **Backpropagation** to train multi-layer networks via gradient descent
3. **Hidden layers** that can learn non-linear decision boundaries

---

## 5.4 Comparison of Linear Classification Models

| | **Logistic Regression** | **LDA** | **Perceptron** |
|---|---|---|---|
| **Type** | Discriminative | Generative | Discriminative |
| **Output** | Probability $P(y|\mathbf{x})$ | Probability (via Bayes) | Hard decision (+1/-1) |
| **Decision boundary** | Linear | Linear | Linear |
| **Training** | MLE (gradient descent/Newton) | Estimate means, covariance | Perceptron update rule |
| **Assumptions** | None on data distribution | Gaussian, equal covariance | Linearly separable data |
| **Regularization** | $L_1$, $L_2$, Elastic Net | Implicit via shared covariance | None |
| **Multi-class** | OvR, OvO, Softmax | Natural (multiple classes) | OvR |
| **Strengths** | Flexible, well-calibrated probabilities | Works well with Gaussian data, doubles as dim reduction | Simple, fast |
| **Weaknesses** | Struggles with complex boundaries | Assumptions may not hold | Fails on non-separable data |

---

## 5.5 Summary & Interview Questions

### Key Takeaways

| Concept | Key Point |
|---------|-----------|
| Logistic Regression | Sigmoid squashes linear output to probability. Trained via MLE (cross-entropy loss). |
| Log-Odds | LR is linear in log-odds space. $\log\frac{p}{1-p} = \boldsymbol{\beta}^T\mathbf{x}$ |
| Odds Ratios | $e^{\beta_j}$ = multiplicative change in odds per unit increase in $x_j$ |
| Multiclass | OvR (K classifiers), OvO (K(K-1)/2 classifiers), Softmax (native) |
| LDA | Generative model. Assumes Gaussian + equal covariance. Also reduces dimensions. |
| QDA | LDA without the equal-covariance assumption. Quadratic boundary. |
| Fisher's Criterion | Maximize between-class / within-class variance ratio |
| Perceptron | Simplest linear classifier. Converges only if data is linearly separable. |

### Interview Questions

1. **How does Logistic Regression differ from Linear Regression?** Can you use Linear Regression for classification?
2. **What is the sigmoid function?** Why is it used?
3. **Derive the cross-entropy loss** from the MLE perspective.
4. **What is the log-odds interpretation?** How do you interpret coefficients in Logistic Regression?
5. **What is the decision boundary of Logistic Regression?** Is it always linear? How can you make it non-linear?
6. **Compare OvR, OvO, and Softmax** for multiclass classification.
7. **What is the difference between generative and discriminative models?** Give examples.
8. **What is LDA?** What assumptions does it make?
9. **How does Fisher's LDA work?** What is it maximizing?
10. **When would you use QDA over LDA?**
11. **What is the Perceptron Convergence Theorem?** What is its limitation?
12. **Compare Logistic Regression and LDA.** When would you prefer one over the other?

---

*← Previous: Module 4 — Linear Models (Regression) | Next: Module 6 — Bias-Variance Tradeoff & Model Selection →*
