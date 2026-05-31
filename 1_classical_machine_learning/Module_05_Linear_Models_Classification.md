# Module 5: Linear Models (Classification)

---

> 📝 **Continuation from Module 4:** In Module 4, we used linear models to predict continuous numbers (regression). Now we adapt the same framework to predict **categories** (classification). The transition from regression to classification is one of the most elegant ideas in ML.

---

## 🗺️ The End-to-End Classification Journey

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ Phase 1: The     │ ──> │ Phase 2: The     │ ──> │ Phase 3: Train   │ ──> │ Phase 4: Decision│
│ Sigmoid & Model  │     │ Loss Function    │     │ & Optimize       │     │ Boundary & Coefs │
└──────────────────┘     └──────────────────┘     └──────────────────┘     └──────────────────┘
                                                                                    │
                                                                                    ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ Phase 7: Compare │ <── │ Phase 6: LDA &   │ <── │ Phase 5: Multi-  │
│ All Linear Clf   │     │ Generative Models│     │ class Extensions │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

---

### Phase 1: From Regression to Classification — The Sigmoid Function

#### 1.1 The Problem
Linear Regression outputs any number from $-\infty$ to $+\infty$. But for classification, we need a **probability** between 0 and 1. We can't just use the raw linear output — what does a prediction of $-0.3$ or $1.7$ even mean as a probability?

#### 1.2 The Solution: The Sigmoid Function
We **squash** the linear output through a function that maps any number to the $(0, 1)$ range:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Where $z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p$ (our regular linear equation)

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

**Key properties:**
* Always outputs a value between 0 and 1 (a valid probability!).
* At $z = 0$: outputs exactly 0.5 (50/50 chance).
* Large positive $z$: output approaches 1. Large negative $z$: output approaches 0.
* Its derivative is beautifully simple: $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.

**The complete Logistic Regression model:**
$$P(y = 1 | \mathbf{x}) = \sigma(\boldsymbol{\beta}^T\mathbf{x}) = \frac{1}{1 + e^{-\boldsymbol{\beta}^T\mathbf{x}}}$$

> 🗣️ **How to explain in an interview:**
> *"Logistic Regression adapts linear regression for classification by passing the linear combination of features through a sigmoid function, which maps any real number to a probability between 0 and 1. Despite its name, it's a classification algorithm, not a regression algorithm. The model outputs $P(y=1 \mid \mathbf{x})$, the probability that a given input belongs to the positive class."*

---

#### 1.3 Log-Odds (Logit Function) — What the Model *Really* Learns

The **inverse** of the sigmoid converts a probability back to a raw score called the **log-odds**:

$$\text{logit}(p) = \log\frac{p}{1-p} = \boldsymbol{\beta}^T\mathbf{x}$$

**What are odds?** If there's a 75% probability of rain, the odds are $0.75 / 0.25 = 3:1$ (3 times more likely to rain than not).

**Key insight:** Logistic Regression is **linear in the log-odds space**. The linear equation doesn't predict the probability directly — it predicts the log of the odds.

> 🗣️ **How to explain in an interview:**
> *"Logistic Regression is linear in the log-odds space. The model computes a linear combination of features, which represents the log-odds of the positive class. The sigmoid function then converts this log-odds value into a probability. This is why the decision boundary of Logistic Regression is always a straight line or hyperplane."*

---

### Phase 2: The Loss Function — Binary Cross-Entropy

#### 2.1 Why Not MSE?
MSE works for regression, but for classification it creates a **non-convex** loss surface with many local minima. We need a loss function specifically designed for probabilities.

#### 2.2 Deriving the Loss from MLE
Each data point follows a Bernoulli distribution. Writing the likelihood and taking the negative log gives us the **Binary Cross-Entropy Loss**:

$$L_{BCE} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$

**How it works:**
* Correct, confident prediction ($y=1, \hat{y}=0.99$): Loss = 0.01 (tiny) ✅
* Wrong, confident prediction ($y=1, \hat{y}=0.01$): Loss = 4.61 (huge!) ❌

> 🔑 **The cross-entropy loss is not arbitrary — it's the negative log-likelihood under the Bernoulli assumption.** This is the MLE connection from Module 2.

**No closed-form solution exists** — we must use iterative optimization (gradient descent or Newton's method).

> 🗣️ **How to explain in an interview:**
> *"The loss function for Logistic Regression is Binary Cross-Entropy, which is derived from maximizing the log-likelihood under Bernoulli assumptions. Unlike MSE, cross-entropy is convex for logistic regression, guaranteeing a single global minimum. It also heavily penalizes confidently wrong predictions because the log function approaches infinity as the predicted probability for the correct class approaches zero."*

---

### Phase 3: Training & Regularization

#### 3.1 Optimization
Since there's no closed-form solution, we minimize cross-entropy using:
* **Gradient Descent** (most common in deep learning)
* **Newton-Raphson / IRLS** (used by scikit-learn and statsmodels — faster convergence)

#### 3.2 Regularization
Just like linear regression, logistic regression can overfit. We add the same penalties:

| Regularization | What It Does | sklearn parameter |
|:---|:---|:---|
| **$L_2$ (Ridge)** | Shrinks all weights, keeps all features | `penalty='l2'` (default) |
| **$L_1$ (Lasso)** | Drives some weights to exactly zero → feature selection | `penalty='l1'` |
| **Elastic Net** | Combines both | `penalty='elasticnet'` |

> ⚠️ **sklearn uses $C = 1/\lambda$, not $\lambda$!** Large $C$ = weak regularization (more flexible). Small $C$ = strong regularization (simpler model). This confuses many people — remember $C$ is the *inverse* of $\lambda$.

---

### Phase 4: Decision Boundary & Coefficient Interpretation

#### 4.1 The Decision Boundary
The boundary is where $P(y=1 \mid \mathbf{x}) = 0.5$, which means $\boldsymbol{\beta}^T\mathbf{x} = 0$. This is always a **straight line** (2D) or a **hyperplane** (higher dimensions).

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
       Decision boundary (linear)
```

> 🔑 **Logistic Regression can only create LINEAR decision boundaries.** For curved boundaries, add polynomial features or use a different model (SVM with kernel, neural networks).

#### 4.2 Interpreting Coefficients — Odds Ratios
Each coefficient $\beta_j$ tells you: **A one-unit increase in $x_j$ multiplies the odds by $e^{\beta_j}$.**

| $\beta_j$ | $e^{\beta_j}$ | Meaning |
|:---:|:---:|:---|
| $> 0$ | $> 1$ | Increasing $x_j$ increases the odds of class 1 |
| $= 0$ | $= 1$ | $x_j$ has no effect |
| $< 0$ | $< 1$ | Increasing $x_j$ decreases the odds of class 1 |

**Example:** If $\beta_{\text{income}} = 0.03$, then $e^{0.03} = 1.03$, meaning: *"For every \$1 increase in income, the odds of loan approval increase by 3%."*

> 🗣️ **How to explain in an interview:**
> *"Logistic Regression coefficients are interpreted through odds ratios. Each coefficient $\beta_j$ represents the change in log-odds per unit increase in $x_j$. Exponentiating gives the odds ratio: $e^{\beta_j}$. For example, if $e^{\beta_j} = 2$, a one-unit increase in that feature doubles the odds of the positive class. This makes Logistic Regression highly interpretable for stakeholders."*

---

### Phase 5: Multi-Class Extensions

Logistic Regression is naturally binary (two classes). For **more than two classes**, there are three strategies:

#### 5.1 One-vs-Rest (OvR)
Train **$K$ separate binary classifiers** (one per class vs. all others). At prediction, pick the class with the highest probability.
* **Pros:** Simple, works with any binary classifier.
* **Cons:** Creates imbalanced sub-problems.

#### 5.2 One-vs-One (OvO)
Train a classifier for **every pair** of classes ($K(K-1)/2$ classifiers total). Each classifier votes; majority wins.
* **Pros:** Each classifier trains on smaller, balanced data.
* **Cons:** Explodes with many classes (100 classes → 4,950 classifiers!).

#### 5.3 Softmax / Multinomial Logistic Regression
The **native multi-class extension**. One model with $K$ outputs using the **softmax function**:

$$P(y = k | \mathbf{x}) = \frac{e^{\boldsymbol{\beta}_k^T\mathbf{x}}}{\sum_{j=1}^{K} e^{\boldsymbol{\beta}_j^T\mathbf{x}}}$$

Softmax converts raw scores into a probability distribution that sums to 1.

> 🗣️ **How to explain in an interview:**
> *"For multi-class classification, Logistic Regression can be extended using One-vs-Rest, One-vs-One, or the Softmax function. Softmax is the native multi-class extension — it generalizes the sigmoid to $K$ classes by exponentiating each class's raw score and normalizing by the sum, producing a proper probability distribution. The corresponding loss function is the categorical cross-entropy."*

---

### Phase 6: LDA & Generative Classification Models

#### 6.1 Generative vs. Discriminative — Two Philosophies

| | **Discriminative** | **Generative** |
|:---|:---|:---|
| **What it learns** | The decision boundary directly: $P(y \mid \mathbf{x})$ | What each class "looks like": $P(\mathbf{x} \mid y)$, then uses Bayes |
| **Analogy** | Learn to tell cats from dogs directly | Learn what cats look like AND what dogs look like, then compare |
| **Examples** | Logistic Regression, SVM, Neural Networks | LDA, QDA, Naive Bayes |

#### 6.2 Linear Discriminant Analysis (LDA)
LDA is a **generative** classifier. It assumes each class's data follows a **Gaussian distribution**, and all classes share the **same covariance matrix**.

**How it works:**
1. Estimate the mean ($\boldsymbol{\mu}_k$) for each class.
2. Estimate the shared covariance matrix ($\boldsymbol{\Sigma}$).
3. For a new point, assign it to the class with the highest posterior probability (using Bayes' theorem).

Because the covariance is shared, the decision boundary is **linear** (a straight line/hyperplane).

#### 6.3 Fisher's Criterion — The Beautiful Intuition
Fisher's LDA finds the projection direction that **maximizes class separation while minimizing within-class spread**:

$$J(\mathbf{w}) = \frac{\text{Between-class variance}}{\text{Within-class variance}} = \frac{\mathbf{w}^T \mathbf{S}_B \mathbf{w}}{\mathbf{w}^T \mathbf{S}_W \mathbf{w}}$$

Think of it as: *"Find the angle to look at the data from so that the classes are as far apart and as tightly packed as possible."*

#### 6.4 LDA as Dimensionality Reduction
LDA isn't just a classifier — it also reduces dimensions! For $K$ classes, it projects data onto at most $K-1$ dimensions that maximize class separation.

| | **PCA** | **LDA** |
|:---|:---|:---|
| **Goal** | Maximize variance (unsupervised) | Maximize class separation (supervised) |
| **Uses labels?** | ❌ No | ✅ Yes |
| **Max dimensions** | $\min(n, p)$ | $K - 1$ |

#### 6.5 Quadratic Discriminant Analysis (QDA)
**What if classes have different spreads?** QDA relaxes LDA's equal-covariance assumption. Each class gets its own covariance matrix → the decision boundary becomes **curved** (quadratic).

* **Use LDA when:** Small dataset or classes have similar spread (fewer parameters to learn).
* **Use QDA when:** Large dataset and classes clearly have different shapes/spreads.

> 🗣️ **How to explain in an interview:**
> *"LDA is a generative classifier that models each class as a Gaussian distribution with a shared covariance matrix, producing a linear decision boundary. Fisher's criterion finds the projection that maximizes the ratio of between-class variance to within-class variance. LDA also serves as a supervised dimensionality reduction technique, projecting data onto at most $K-1$ dimensions. QDA relaxes the shared covariance assumption, allowing each class its own covariance matrix, resulting in a quadratic decision boundary — useful when classes have different shapes but requires more data to estimate."*

---

### Phase 7: The Perceptron & Comparison

#### 7.1 The Perceptron — The Ancestor of Neural Networks
The simplest possible classifier: compute a linear combination of inputs, output $+1$ or $-1$ based on the sign.

$$\hat{y} = \text{sign}(\mathbf{w}^T\mathbf{x} + b)$$

**Learning rule:** If a point is misclassified, nudge the weights toward it: $\mathbf{w} \leftarrow \mathbf{w} + \alpha \cdot y_i \cdot \mathbf{x}_i$.

> ⚠️ **The Perceptron Convergence Theorem:** If data is linearly separable, the perceptron is guaranteed to converge. But if data is NOT linearly separable, it will never converge and oscillate forever.

```
  x₁ ──── w₁ ───┐
                  │
  x₂ ──── w₂ ───┼──→ Σ ──→ sign() ──→ ŷ
                  │
  x₃ ──── w₃ ───┘
```

By stacking multiple neurons into layers and using differentiable activations (sigmoid, ReLU), you get a **Multi-Layer Perceptron (MLP)** — the foundation of deep learning.

#### 7.2 Comparison of All Linear Classification Models

| | **Logistic Regression** | **LDA** | **Perceptron** |
|:---|:---|:---|:---|
| **Type** | Discriminative | Generative | Discriminative |
| **Output** | Probability $P(y \mid \mathbf{x})$ | Probability (via Bayes) | Hard decision (+1/−1) |
| **Boundary** | Linear | Linear | Linear |
| **Assumptions** | None on data distribution | Gaussian + equal covariance | Linearly separable data |
| **Regularization** | $L_1$, $L_2$, Elastic Net | Implicit via shared covariance | None |
| **Strengths** | Flexible, well-calibrated probabilities | Works well with Gaussian data, dimensionality reduction | Simple, fast, foundation of neural nets |
| **Weaknesses** | Linear boundary only | Assumptions may not hold | Fails on non-separable data |

> 🗣️ **How to explain in an interview:**
> *"Logistic Regression and LDA both produce linear decision boundaries but differ in approach. Logistic Regression is discriminative — it directly models $P(y \mid \mathbf{x})$ without assumptions about data distribution. LDA is generative — it models each class as a Gaussian and uses Bayes' theorem, which works better with small datasets when the Gaussian assumption holds. I prefer Logistic Regression in most practical scenarios because it's more flexible, supports regularization natively, and produces well-calibrated probabilities."*

---

### Phase 8: High-Yield Interview Prep Questions

#### Q1: How does Logistic Regression differ from Linear Regression?
> *"Linear Regression predicts continuous values using MSE loss. Logistic Regression predicts class probabilities by passing the linear output through a sigmoid function and using cross-entropy loss. Despite its name, Logistic Regression is a classification algorithm."*

#### Q2: Why is cross-entropy used instead of MSE for classification?
> *"Cross-entropy is the negative log-likelihood under Bernoulli assumptions, making it the theoretically optimal loss function. MSE for classification creates a non-convex loss surface with local minima, whereas cross-entropy is convex for logistic regression, guaranteeing convergence to the global minimum."*

#### Q3: What is the odds ratio interpretation?
> *"The exponentiated coefficient $e^{\beta_j}$ represents the multiplicative change in odds per one-unit increase in feature $x_j$. For example, if $e^{\beta_j} = 1.5$, a one-unit increase in that feature increases the odds of the positive class by 50%."*

#### Q4: Compare OvR, OvO, and Softmax for multi-class classification.
> *"OvR trains $K$ binary classifiers (one per class vs. all others). OvO trains $K(K-1)/2$ pairwise classifiers. Softmax is the native multi-class extension that trains a single model with $K$ outputs and normalizes them into a probability distribution. Softmax is preferred for its principled probabilistic output and computational efficiency."*

#### Q5: What is the difference between generative and discriminative models?
> *"Discriminative models directly learn the decision boundary $P(y \mid \mathbf{x})$, like Logistic Regression and SVM. Generative models learn the class-conditional distributions $P(\mathbf{x} \mid y)$ and use Bayes' theorem. Generative models can generate new data and work with less training data, but their assumptions may not hold."*

#### Q6: When would you use LDA over Logistic Regression?
> *"I would use LDA when the dataset is small, the Gaussian assumption is reasonable, and I also want dimensionality reduction. LDA estimates fewer parameters than Logistic Regression when classes share a covariance structure, reducing overfitting risk. For larger datasets without strong distributional assumptions, I prefer Logistic Regression."*

---

*← Previous: Module 4 — Linear Models (Regression) | Next: Module 6 — Bias-Variance Tradeoff & Model Selection →*
