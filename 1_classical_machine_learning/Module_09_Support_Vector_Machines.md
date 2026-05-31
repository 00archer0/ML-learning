# Module 9: Support Vector Machines (SVM)

---

> 📝 **Why study SVMs?** SVMs were the **dominant ML algorithm** before gradient boosting took over. They're still excellent for high-dimensional data, small datasets, and text classification. More importantly, SVMs introduce beautiful mathematical ideas — the **kernel trick**, **maximum margin**, and **duality** — that are foundational to understanding modern ML.

---

## 9.1 Hard-Margin SVM (Linearly Separable Data)

### 9.1.1 The Maximum Margin Classifier

**The idea:** Among all possible hyperplanes that separate the two classes, choose the one with the **largest margin** — the maximum distance between the hyperplane and the nearest data points from each class.

```
         Class +1                    Class +1
    +  +    +                   +  +    +
  +   +   +     |              +   +   +    ╱
    +     +     |                +     +   ╱  ← margin
  +    +     |                 +    +    ╱════════ decision boundary
            |     ○  ○                ╲  ← margin
            |   ○   ○  ○             ╲   ○  ○
            |  ○  ○   ○               ○   ○  ○
                                     ○  ○   ○
      Many separating              THE margin-maximizing
      hyperplanes exist            hyperplane (unique!)
```

**Why maximum margin?** A larger margin means the model is more robust to noise and new data. Points near the boundary are the most uncertain — by pushing the boundary as far from them as possible, we get better generalization.

### 9.1.2 Support Vectors

**Support vectors** are the training points that **lie exactly on the margin boundary**. They are the closest points to the decision hyperplane from each class.

**Key insight:** The decision boundary is determined **entirely** by the support vectors. If you remove any non-support-vector point, the boundary doesn't change. Only the support vectors matter!

```
    +  +    +
  +   +   +        Support vectors
    +     + ● ────── (on the margin)
  +    +    ╱════════ Decision boundary
          ● ╲────── Support vector
       ○   ○  ○
     ○  ○   ○
    ○  ○   ○
```

### 9.1.3 Mathematical Formulation

**Decision function:** $f(\mathbf{x}) = \mathbf{w}^T\mathbf{x} + b$

**Prediction:** $\hat{y} = \text{sign}(f(\mathbf{x}))$

**Constraints:** For all training points, the correct side:
$$y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 \quad \forall i$$

The margin width is $\frac{2}{\|\mathbf{w}\|}$. To **maximize the margin**, we **minimize $\|\mathbf{w}\|$**:

$$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{subject to} \quad y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 \quad \forall i$$

This is a **convex quadratic optimization** problem with linear constraints — a well-studied problem with a unique global solution.

### 9.1.4 Lagrangian Dual & KKT Conditions

Using Lagrange multipliers (from Module 2), we convert to the **dual form**:

$$\max_{\alpha} \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j (\mathbf{x}_i \cdot \mathbf{x}_j)$$

Subject to: $\alpha_i \geq 0$ and $\sum_i \alpha_i y_i = 0$

**Key observation:** The dual depends on the data only through **dot products** $\mathbf{x}_i \cdot \mathbf{x}_j$. This is the foundation of the **kernel trick**.

**KKT (Karush-Kuhn-Tucker) Conditions:**
- For support vectors: $\alpha_i > 0$ (active constraint)
- For non-support vectors: $\alpha_i = 0$ (inactive — these don't influence the solution)

The solution:
$$\mathbf{w} = \sum_{i=1}^{n}\alpha_i y_i \mathbf{x}_i$$

The weight vector is a **linear combination of only the support vectors** (where $\alpha_i > 0$).

---

## 9.2 Soft-Margin SVM (Non-Separable Data)

### 9.2.1 The Problem

Real data is **rarely linearly separable**. There might be overlapping classes, noise, or outliers that make perfect separation impossible.

### 9.2.2 Slack Variables

Allow some points to **violate the margin** by introducing slack variables $\xi_i \geq 0$:

$$y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 - \xi_i$$

| $\xi_i$ Value | Meaning |
|:---:|:---|
| $\xi_i = 0$ | Correctly classified, outside margin |
| $0 < \xi_i < 1$ | Correctly classified, but inside the margin (violation) |
| $\xi_i = 1$ | On the decision boundary |
| $\xi_i > 1$ | **Misclassified** |

### 9.2.3 The Soft-Margin Objective

$$\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{n}\xi_i$$

Subject to: $y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 - \xi_i$ and $\xi_i \geq 0$

### 9.2.4 The Regularization Parameter $C$

$C$ controls the **tradeoff between margin width and margin violations**:

| $C$ Value | Behavior | Result |
|:---:|:---|:---|
| **Large $C$** | Heavy penalty for violations → few violations allowed | **Narrow margin**, closely fits training data → **overfitting risk** |
| **Small $C$** | Light penalty for violations → many violations OK | **Wide margin**, smoother boundary → **underfitting risk** |

```
Large C (hard boundary):      Small C (soft boundary):
     +  +  +  ╱              +  +  +    ╱
       +  + ╱○                 +  +   ╱
      +   ╱  ○  ○             + ○  ╱  ○  ○
     +  ╱ ○    ○              + ╱ ○    ○
       ╱ ○  ○                 ╱○  ○
     (tight fit, narrow)     (loose fit, wide margin,
                              some violations allowed)
```

> 🔑 **$C$ is the SVM analog of $\lambda$ (regularization strength) — but inverted.** Large $C$ = less regularization (more complex). Small $C$ = more regularization (simpler).

### 9.2.5 Hinge Loss

The soft-margin SVM loss function can be written as:

$$L = \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{n}\max(0, 1 - y_i f(\mathbf{x}_i))$$

The loss term $\max(0, 1 - y_i f(\mathbf{x}_i))$ is the **hinge loss**:

```
Hinge Loss
  2 │\
    │ \
  1 │  \
    │   \
  0 │    \_______________
    └──┬──┬──────────────→ y·f(x)
       0  1
       
  If y·f(x) ≥ 1: loss = 0 (correctly classified, outside margin)
  If y·f(x) < 1: loss = 1 - y·f(x) (violation — linear penalty)
```

**Comparison with logistic loss:**
- Hinge loss: Flat for correct predictions beyond margin (no gradient → no update)
- Logistic loss: Always has a gradient (even for correct predictions)
- Hinge loss creates **sparse solutions** (only support vectors have non-zero $\alpha$)

---

## 9.3 The Kernel Trick (Non-Linear SVM)

### 9.3.1 The Problem

Linear SVMs can only create **straight** decision boundaries. What if the data needs a **curved** boundary?

```
Linear SVM fails:             Need a curve:
  ○ ○ ○ ○                       ○ ○ ○ ○
  ○ ○ + + ○                     ○ ╱+  +╲ ○
  ○ + + + ○       ← Can't      ○│+ + +│ ○
  ○ ○ + + ○          separate   ○ ╲+ + ╱ ○
  ○ ○ ○ ○            linearly!   ○ ○ ○ ○
```

### 9.3.2 The Idea: Map to Higher Dimensions

**If data isn't linearly separable in the current space, map it to a higher-dimensional space where it IS separable.**

**Example (XOR problem):**
In 2D, XOR is not linearly separable. But if we add a feature $x_3 = x_1 \cdot x_2$, data becomes separable in 3D!

**Problem:** Explicitly computing the mapping $\phi(\mathbf{x})$ to high dimensions is **computationally expensive** or even **infinite-dimensional**.

### 9.3.3 The Kernel Trick

**Recall:** The SVM dual depends only on **dot products** $\mathbf{x}_i \cdot \mathbf{x}_j$.

**The trick:** Replace $\mathbf{x}_i \cdot \mathbf{x}_j$ with a **kernel function** $K(\mathbf{x}_i, \mathbf{x}_j)$ that computes the dot product **in the higher-dimensional space without explicitly mapping there:**

$$K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i) \cdot \phi(\mathbf{x}_j)$$

This is the most elegant idea in classical ML: compute the effect of mapping to a higher-dimensional space **without ever going there**.

### 9.3.4 Common Kernels

| Kernel | Formula | When to Use |
|--------|---------|-------------|
| **Linear** | $K(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i \cdot \mathbf{x}_j$ | Linearly separable data, high-dimensional sparse data (text) |
| **Polynomial** | $K(\mathbf{x}_i, \mathbf{x}_j) = (\gamma \mathbf{x}_i \cdot \mathbf{x}_j + r)^d$ | Polynomial relationships; degree $d$ controls complexity |
| **RBF (Gaussian)** | $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma\|\mathbf{x}_i - \mathbf{x}_j\|^2)$ | **Default choice.** Most versatile. Maps to infinite-dimensional space. |
| **Sigmoid** | $K(\mathbf{x}_i, \mathbf{x}_j) = \tanh(\gamma \mathbf{x}_i \cdot \mathbf{x}_j + r)$ | Sometimes used; similar to neural networks |

### 9.3.5 RBF Kernel Deep Dive

The **RBF (Radial Basis Function)** kernel is the most commonly used:

$$K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma\|\mathbf{x}_i - \mathbf{x}_j\|^2)$$

**Interpretation:** Measures **similarity** between two points. Close points → $K \approx 1$. Far points → $K \approx 0$.

**$\gamma$ controls the "reach" of each training example:**

| $\gamma$ | Behavior |
|:---:|:---|
| **Large $\gamma$** | Each point has very local influence → complex, wiggly boundary → **overfitting** |
| **Small $\gamma$** | Each point has wide influence → smooth boundary → **underfitting** |

```
Large γ:                    Small γ:
  ○╱○╲+╱+╲○               ○  ○  ○ ╱
  ○╲ ╱+╲ ╱○               ○   ╱  + +
  (overfitting: too       ╱  + + + +
   wiggly)                (smoother boundary)
```

### 9.3.6 Hyperparameters: $C$ and $\gamma$

The two most important SVM hyperparameters:

| | Low value | High value |
|---|---|---|
| **$C$** (regularization) | Wide margin, more violations (underfit) | Narrow margin, fewer violations (overfit) |
| **$\gamma$** (kernel width) | Smooth boundary (underfit) | Complex boundary (overfit) |

**Tuning:** Use grid search or random search with cross-validation:
```python
from sklearn.model_selection import GridSearchCV
param_grid = {'C': [0.1, 1, 10, 100], 'gamma': [0.001, 0.01, 0.1, 1]}
grid = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5)
```

### 9.3.7 Mercer's Condition

Not every function can be a valid kernel. A valid kernel must be a **positive semi-definite** function, i.e., the kernel matrix (Gram matrix) must be positive semi-definite for any set of points. This is **Mercer's condition**.

**Why it matters:** A valid kernel guarantees that there exists some feature space where the dot products are well-defined, ensuring the SVM optimization problem remains convex.

---

## 9.4 SVM for Regression (SVR)

**Support Vector Regression** uses the SVM framework for regression by defining an **$\epsilon$-insensitive tube** around the prediction:

```
y  │      ·  ·
   │   ·  ╱─────╲  ·
   │  · ╱    f(x)  ╲ ·
   │   ╱  ε-tube    ╲
   │  ╱───────────────╲
   │ ·                  · ·
   └──────────────────────→ x
```

- Points **inside** the tube ($|y - f(x)| \leq \epsilon$): No loss (no penalty)
- Points **outside** the tube: Linear penalty proportional to distance from the tube

**Hyperparameters:** $C$ (regularization), $\epsilon$ (tube width), kernel parameters.

---

## 9.5 Practical Considerations

### Feature Scaling is CRITICAL

SVMs use distances (either directly or through the kernel). **Unscaled features will dominate the distance calculation.**

```python
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1, gamma='scale'))
])
```

### Computational Cost

| Operation | Complexity | Implication |
|-----------|:---:|:---|
| Training | $O(n^2)$ to $O(n^3)$ | **Slow for large datasets** (> 100K samples) |
| Prediction | $O(n_{sv} \cdot d)$ | Depends on number of support vectors |

For large datasets, use:
- **LinearSVC** — optimized for linear kernel ($O(n)$ training)
- **SGDClassifier(loss='hinge')** — stochastic gradient descent on hinge loss
- **Kernel approximation** — approximate the kernel with random features (Nyström, RBF Sampler)

### When to Use SVM vs Tree Models

| Use **SVM** when | Use **Trees** when |
|---|---|
| Small to medium dataset (< 100K) | Large dataset |
| High-dimensional, sparse data (text, TF-IDF) | Many features with missing values |
| Clear margin of separation | Data has complex interactions |
| Need strong theoretical guarantees | Need feature importance |
| Binary classification | Need probability estimates |

---

## 9.6 Interview Questions

1. **What is the maximum margin classifier?** Why maximize the margin?
2. **What are support vectors?** Why are only they important?
3. **Explain the kernel trick.** Why is it computationally efficient?
4. **What is the RBF kernel?** What does $\gamma$ control?
5. **What is the effect of $C$ in SVM?** What happens with very large or very small $C$?
6. **Why is feature scaling critical for SVM?**
7. **What is the hinge loss?** How does it compare to logistic loss?
8. **When would you use SVM over XGBoost?**
9. **What is the dual formulation?** Why is it important?
10. **What is Mercer's condition?** Why does it matter?

---

*← Previous: Module 8 — Tree-Based Models | Next: Module 10 — K-Nearest Neighbors →*
