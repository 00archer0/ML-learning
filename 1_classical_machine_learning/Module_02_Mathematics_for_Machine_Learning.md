# Module 2: Mathematics for Machine Learning (The Essentials)

---

> 📝 **Why this module exists:** Machine learning is not magic — it's **math applied to data**. You don't need a PhD in mathematics, but you *do* need a solid understanding of the core concepts from four branches: **Linear Algebra**, **Calculus & Optimization**, **Probability & Statistics**, and **Information Theory**. This module teaches you exactly what you need — nothing more, nothing less.

> 🔑 **How to use this module:** For each concept, we explain (1) what it is, (2) the intuition behind it, (3) the formal math, and (4) where it appears in ML. Don't memorize formulas — understand the *why*.

---

## 2.1 Linear Algebra

Linear algebra is the mathematics of **data representation and transformation**. In ML, every dataset is a matrix, every data point is a vector, and every model transformation is a matrix operation.

---

### 2.1.1 Scalars, Vectors, Matrices, and Tensors

These are the fundamental building blocks. Think of them as containers for numbers of increasing dimensions:

#### Scalar
A **single number**. Just one value.

$$a = 5$$

- In ML: A single weight, a learning rate, a loss value.

#### Vector
An **ordered list of numbers**. A 1-dimensional array.

$$\mathbf{v} = \begin{bmatrix} 3 \\ 7 \\ 2 \end{bmatrix}$$

This is a **column vector** with 3 elements (a 3-dimensional vector).

- In ML: **A single data point** (one row of your dataset). If your house has features [size=1500, bedrooms=3, age=10], that's a vector $\mathbf{x} = [1500, 3, 10]^T$.
- Also: The **weight vector** $\mathbf{w}$ in linear models.

**Key operations on vectors:**

| Operation | Formula | Result | ML Use |
|-----------|---------|--------|--------|
| Addition | $\mathbf{u} + \mathbf{v}$ | Element-wise | Updating weights |
| Scalar multiplication | $c \cdot \mathbf{v}$ | Scale each element | Learning rate × gradient |
| Dot product | $\mathbf{u} \cdot \mathbf{v} = \sum u_i v_i$ | A scalar | Prediction in linear models: $\hat{y} = \mathbf{w} \cdot \mathbf{x}$ |
| Magnitude (norm) | $\|\mathbf{v}\| = \sqrt{\sum v_i^2}$ | A scalar | Distance calculations |

**The Dot Product — The Most Important Operation in ML:**

$$\mathbf{u} \cdot \mathbf{v} = u_1 v_1 + u_2 v_2 + \ldots + u_n v_n = \sum_{i=1}^{n} u_i v_i$$

**Example:**
$$\mathbf{w} = \begin{bmatrix} 0.5 \\ 2.0 \\ -0.3 \end{bmatrix}, \quad \mathbf{x} = \begin{bmatrix} 1500 \\ 3 \\ 10 \end{bmatrix}$$

$$\hat{y} = \mathbf{w} \cdot \mathbf{x} = (0.5)(1500) + (2.0)(3) + (-0.3)(10) = 750 + 6 - 3 = 753$$

This is literally how **linear regression makes a prediction** — it's a dot product of weights and features!

**Geometric interpretation of the dot product:**

$$\mathbf{u} \cdot \mathbf{v} = \|\mathbf{u}\| \|\mathbf{v}\| \cos\theta$$

Where $\theta$ is the angle between the vectors. This means:
- If $\theta = 0°$ (same direction): dot product is maximum (most similar)
- If $\theta = 90°$ (perpendicular): dot product is 0 (orthogonal/unrelated)
- If $\theta = 180°$ (opposite): dot product is most negative (most dissimilar)

> 🔑 **This is the foundation of cosine similarity**, used in NLP, recommendation systems, and information retrieval.

#### Matrix
A **2-dimensional grid of numbers** (rows × columns).

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$$

This is a $2 \times 3$ matrix (2 rows, 3 columns).

- In ML: **Your entire dataset** is a matrix. If you have 1000 house samples with 3 features each, your data matrix $\mathbf{X}$ is $1000 \times 3$.
- Each **row** is a data point (vector).
- Each **column** is a feature.

#### Tensor
A **multi-dimensional array**. Generalizes scalars, vectors, and matrices to higher dimensions.

| Dimensions | Name | Example in ML |
|:---:|:---:|:---|
| 0 | Scalar | A single loss value: 0.342 |
| 1 | Vector | A single data point: [1500, 3, 10] |
| 2 | Matrix | A dataset: 1000 samples × 3 features |
| 3 | 3D Tensor | A color image: 224 × 224 × 3 (height × width × RGB) |
| 4 | 4D Tensor | A batch of images: 32 × 224 × 224 × 3 |

> 📝 **The name "TensorFlow" comes from the fact that data (tensors) flow through computational graphs.**

---

### 2.1.2 Matrix Operations

#### Matrix Multiplication

This is the **workhorse of ML**. Almost every model can be expressed as matrix multiplication.

**Rule:** Matrix $\mathbf{A}$ ($m \times n$) can multiply matrix $\mathbf{B}$ ($n \times p$) only if the **inner dimensions match**. Result is $m \times p$.

$$(\mathbf{A}\mathbf{B})_{ij} = \sum_{k=1}^{n} A_{ik} B_{kj}$$

**Step-by-step example:**

$$\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$$

$$\mathbf{A}\mathbf{B} = \begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$$

**Where it appears in ML:**
- Linear model prediction for entire dataset: $\hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\beta}$ (matrix × vector)
- Neural network layer: $\mathbf{h} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$
- PCA transformation: $\mathbf{Z} = \mathbf{X}\mathbf{V}$ (project data onto principal components)

> ⚠️ **Matrix multiplication is NOT commutative:** $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ in general. Order matters!

#### Transpose

**Flip a matrix** over its diagonal — rows become columns, columns become rows.

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \Rightarrow \mathbf{A}^T = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$$

**Properties:**
- $(\mathbf{A}^T)^T = \mathbf{A}$
- $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T \mathbf{A}^T$ (note the reversed order!)
- A matrix is **symmetric** if $\mathbf{A} = \mathbf{A}^T$ (e.g., covariance matrices are symmetric)

**Where it appears in ML:**
- Dot product as matrix multiplication: $\mathbf{u} \cdot \mathbf{v} = \mathbf{u}^T \mathbf{v}$
- Normal equation: $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$
- Covariance matrix: $\boldsymbol{\Sigma} = \frac{1}{n}\mathbf{X}^T\mathbf{X}$ (for centered data)

#### Inverse

The **inverse** of a matrix $\mathbf{A}$, written $\mathbf{A}^{-1}$, is the matrix such that:

$$\mathbf{A}\mathbf{A}^{-1} = \mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$$

Where $\mathbf{I}$ is the **identity matrix** (1s on diagonal, 0s elsewhere — like multiplying by 1).

**Not all matrices have an inverse.** A matrix is **invertible** (non-singular) if:
- It is square ($n \times n$)
- Its determinant is non-zero ($\det(\mathbf{A}) \neq 0$)
- Its columns are linearly independent (no column can be written as a combination of other columns)

**Where it appears in ML:**
- **Normal equation** for Linear Regression: $\hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$
  - This requires $\mathbf{X}^T\mathbf{X}$ to be invertible
  - If features are perfectly correlated (multicollinearity), $\mathbf{X}^T\mathbf{X}$ becomes **singular** (non-invertible) → this is why multicollinearity is a problem!
  - Ridge regression adds $\lambda\mathbf{I}$ to make it invertible: $(\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}$

---

### 2.1.3 Eigenvalues and Eigenvectors

This is one of the most important concepts in linear algebra for ML. It's used in **PCA, SVD, spectral clustering, Google's PageRank**, and more.

#### The Intuition

When you multiply a matrix by a vector, the result is usually a **new vector that points in a different direction**.

But for some special vectors, multiplication by the matrix only **scales** them — it stretches or shrinks them, but doesn't change their direction. These special vectors are called **eigenvectors**.

#### Formal Definition

For a square matrix $\mathbf{A}$, if there exists a non-zero vector $\mathbf{v}$ and a scalar $\lambda$ such that:

$$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

Then:
- $\mathbf{v}$ is an **eigenvector** of $\mathbf{A}$
- $\lambda$ is the corresponding **eigenvalue**

**What this says:** Applying the transformation $\mathbf{A}$ to the vector $\mathbf{v}$ is the same as simply scaling $\mathbf{v}$ by $\lambda$.

#### Step-by-Step Example

$$\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$

**Step 1:** Find eigenvalues by solving $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$:

$$\det\begin{bmatrix} 4-\lambda & 1 \\ 2 & 3-\lambda \end{bmatrix} = (4-\lambda)(3-\lambda) - (1)(2) = 0$$

$$\lambda^2 - 7\lambda + 10 = 0$$

$$(\lambda - 5)(\lambda - 2) = 0$$

$$\lambda_1 = 5, \quad \lambda_2 = 2$$

**Step 2:** For each eigenvalue, find the eigenvector by solving $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = 0$:

For $\lambda_1 = 5$:
$$\begin{bmatrix} -1 & 1 \\ 2 & -2 \end{bmatrix}\mathbf{v} = 0 \Rightarrow v_1 = v_2 \Rightarrow \mathbf{v}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

For $\lambda_2 = 2$:
$$\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}\mathbf{v} = 0 \Rightarrow 2v_1 + v_2 = 0 \Rightarrow \mathbf{v}_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$$

**Verify:** $\mathbf{A}\mathbf{v}_1 = \begin{bmatrix} 4+1 \\ 2+3 \end{bmatrix} = \begin{bmatrix} 5 \\ 5 \end{bmatrix} = 5\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \lambda_1 \mathbf{v}_1$ ✅

#### Where Eigenvalues/Eigenvectors Appear in ML

| ML Application | How Eigen is Used |
|---------------|-------------------|
| **PCA** | Eigenvectors of the covariance matrix = principal components (directions of maximum variance). Eigenvalues = amount of variance along each direction. |
| **Spectral Clustering** | Eigenvectors of the graph Laplacian define cluster assignments |
| **Google PageRank** | The ranking vector is the eigenvector of the web link matrix |
| **Markov Chains** | Stationary distribution is the eigenvector with eigenvalue 1 |

> 🔑 **For PCA specifically:** The eigenvector with the **largest eigenvalue** points in the direction of **maximum variance** in the data. The second largest eigenvalue's eigenvector points in the direction of second most variance (perpendicular to the first), and so on. By keeping only the top $k$ eigenvectors, you reduce dimensionality while preserving the most information.

---

### 2.1.4 Singular Value Decomposition (SVD)

SVD is a generalization of eigendecomposition that works on **any matrix** (not just square ones). It's one of the most powerful tools in applied mathematics.

#### What SVD Does

Any matrix $\mathbf{A}$ ($m \times n$) can be decomposed as:

$$\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T$$

Where:
- $\mathbf{U}$ ($m \times m$): Left singular vectors (orthonormal columns) — related to **row space**
- $\boldsymbol{\Sigma}$ ($m \times n$): Diagonal matrix of **singular values** ($\sigma_1 \geq \sigma_2 \geq \ldots \geq 0$)
- $\mathbf{V}^T$ ($n \times n$): Right singular vectors (orthonormal rows) — related to **column space**

#### The Intuition

Any linear transformation can be broken down into three steps:
1. **Rotate** (by $\mathbf{V}^T$)
2. **Scale along axes** (by $\boldsymbol{\Sigma}$)
3. **Rotate again** (by $\mathbf{U}$)

SVD finds these rotations and scalings.

#### Connection to Eigendecomposition

- $\mathbf{A}^T\mathbf{A}$'s eigenvectors = columns of $\mathbf{V}$ (right singular vectors)
- $\mathbf{A}\mathbf{A}^T$'s eigenvectors = columns of $\mathbf{U}$ (left singular vectors)
- Singular values = square roots of eigenvalues: $\sigma_i = \sqrt{\lambda_i}$

#### Truncated SVD (Low-Rank Approximation)

By keeping only the top $k$ singular values (and corresponding vectors), you get the **best rank-$k$ approximation** of the matrix:

$$\mathbf{A}_k = \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^T$$

This is powerful for:
- **Dimensionality reduction** (PCA is actually computed via SVD in practice!)
- **Image compression** (keep top singular values → compressed image)
- **Recommendation systems** (matrix factorization: user-item matrix ≈ low-rank matrix)
- **Latent Semantic Analysis** (NLP: document-term matrix ≈ low-rank matrix)
- **Noise reduction** (small singular values ≈ noise)

---

### 2.1.5 Norms (Measuring Size of Vectors/Matrices)

A **norm** measures the **"size" or "length"** of a vector or matrix. Different norms measure size differently.

#### Vector Norms

**$L_1$ Norm (Manhattan Norm):**
$$\|\mathbf{x}\|_1 = \sum_{i=1}^{n} |x_i|$$

Sum of absolute values. Like walking along a grid (Manhattan blocks).

**$L_2$ Norm (Euclidean Norm):**
$$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$$

The "usual" notion of length — straight-line distance from origin.

**$L_p$ Norm (General):**
$$\|\mathbf{x}\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}$$

**$L_\infty$ Norm (Max Norm):**
$$\|\mathbf{x}\|_\infty = \max_i |x_i|$$

The largest absolute element.

#### Example

$$\mathbf{x} = \begin{bmatrix} 3 \\ -4 \\ 1 \end{bmatrix}$$

- $\|\mathbf{x}\|_1 = |3| + |-4| + |1| = 8$
- $\|\mathbf{x}\|_2 = \sqrt{9 + 16 + 1} = \sqrt{26} \approx 5.1$
- $\|\mathbf{x}\|_\infty = \max(3, 4, 1) = 4$

#### Matrix Norm: Frobenius Norm

$$\|\mathbf{A}\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$$

This is the $L_2$ norm generalized to matrices — the square root of the sum of all squared elements.

#### Why Norms Matter in ML

| Norm | ML Application |
|------|---------------|
| $L_1$ | **Lasso regularization** ($\|\boldsymbol{\beta}\|_1$): Encourages sparsity (some weights become exactly 0 → feature selection) |
| $L_2$ | **Ridge regularization** ($\|\boldsymbol{\beta}\|_2^2$): Shrinks weights toward 0 (but never exactly 0) |
| $L_2$ | **Distance calculations** in KNN, K-Means, SVM |
| Frobenius | **Matrix completion** (minimizing error in recommendation systems) |

> 🔑 **Why $L_1$ creates sparsity but $L_2$ doesn't:** This is a crucial interview question. Geometrically, the $L_1$ constraint region is a **diamond** (in 2D), whose corners lie on the axes. The loss function contours are likely to intersect the diamond at a **corner**, where one coordinate is exactly 0. The $L_2$ constraint region is a **circle** — no corners — so intersections rarely have coordinates exactly at 0.

---

## 2.2 Calculus & Optimization

Machine learning is fundamentally about **optimization** — finding the set of parameters that minimizes (or maximizes) some objective function. Calculus gives us the tools to do this.

---

### 2.2.1 Derivatives, Partial Derivatives, and the Chain Rule

#### Derivative (Single Variable)

The **derivative** of a function $f(x)$ measures **how fast $f$ changes as $x$ changes**. It's the **slope** of the function at any point.

$$f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

**Key derivatives you should know:**

| Function $f(x)$ | Derivative $f'(x)$ | Appears in |
|:---:|:---:|:---|
| $x^n$ | $nx^{n-1}$ | Polynomial features |
| $e^x$ | $e^x$ | Softmax, exponential family |
| $\ln(x)$ | $\frac{1}{x}$ | Log-likelihood, cross-entropy |
| $\frac{1}{1+e^{-x}}$ (sigmoid) | $\sigma(x)(1-\sigma(x))$ | Logistic regression gradient |

#### Partial Derivative (Multiple Variables)

When $f$ depends on **multiple variables**, the partial derivative measures how $f$ changes when you change **one variable while keeping the others fixed**.

$$f(x, y) = x^2 + 3xy + y^3$$

$$\frac{\partial f}{\partial x} = 2x + 3y \quad \text{(treat } y \text{ as constant)}$$

$$\frac{\partial f}{\partial y} = 3x + 3y^2 \quad \text{(treat } x \text{ as constant)}$$

**In ML:** Your loss function depends on **many parameters** (weights). The partial derivative tells you how the loss changes when you nudge **one specific weight**.

#### The Chain Rule

When you have a **composition of functions** (a function inside a function), the chain rule tells you how to compute the derivative:

$$\frac{d}{dx}f(g(x)) = f'(g(x)) \cdot g'(x)$$

**Example:**
$$h(x) = (3x + 2)^5$$

Let $g(x) = 3x + 2$ and $f(u) = u^5$:

$$h'(x) = 5(3x+2)^4 \cdot 3 = 15(3x+2)^4$$

**In ML:** The chain rule is the foundation of **backpropagation** — how neural networks compute gradients through multiple layers. Each layer is a function composed with the previous layer.

---

### 2.2.2 Gradient, Jacobian, and Hessian

#### The Gradient

The **gradient** of a scalar function of multiple variables is a **vector of all partial derivatives**:

$$\nabla f = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

**Key properties:**
- The gradient **points in the direction of steepest ascent** of $f$
- $-\nabla f$ (negative gradient) points in the direction of **steepest descent**
- The gradient is **perpendicular** to the level curves (contour lines) of $f$
- The **magnitude** $\|\nabla f\|$ tells you how steep the slope is

**Example:**
$$f(x_1, x_2) = x_1^2 + 3x_1 x_2 + x_2^2$$

$$\nabla f = \begin{bmatrix} 2x_1 + 3x_2 \\ 3x_1 + 2x_2 \end{bmatrix}$$

At point $(1, 2)$: $\nabla f = \begin{bmatrix} 2+6 \\ 3+4 \end{bmatrix} = \begin{bmatrix} 8 \\ 7 \end{bmatrix}$

This means: from $(1,2)$, the function increases most steeply in the direction $(8, 7)$. To **minimize** $f$, move in direction $(-8, -7)$.

> 🔑 **This is literally how gradient descent works:** compute the gradient, then move in the opposite direction.

#### The Jacobian

The **Jacobian** generalizes the gradient to **vector-valued functions** (functions that output multiple values).

If $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ (takes $n$ inputs, produces $m$ outputs), the Jacobian is an $m \times n$ matrix:

$$\mathbf{J} = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n} \end{bmatrix}$$

Each row is the gradient of one output with respect to all inputs.

**In ML:** The Jacobian appears in:
- **Backpropagation** through layers with multiple outputs
- **Change of variables** in probability (e.g., normalizing flows)

#### The Hessian

The **Hessian** is the **matrix of second partial derivatives** of a scalar function:

$$\mathbf{H} = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1^2} & \frac{\partial^2 f}{\partial x_1 \partial x_2} & \cdots \\ \frac{\partial^2 f}{\partial x_2 \partial x_1} & \frac{\partial^2 f}{\partial x_2^2} & \cdots \\ \vdots & \vdots & \ddots \end{bmatrix}$$

**What it tells you:** The Hessian describes the **curvature** of the function. It tells you not just the slope (gradient), but **how the slope is changing**.

- If the Hessian is **positive definite** (all eigenvalues > 0): the point is a **local minimum** ✅
- If the Hessian is **negative definite** (all eigenvalues < 0): the point is a **local maximum**
- If the Hessian has both positive and negative eigenvalues: the point is a **saddle point**

**In ML:** 
- **Newton's method** uses the Hessian for faster optimization: $\mathbf{x}_{new} = \mathbf{x}_{old} - \mathbf{H}^{-1}\nabla f$
- Understanding why **saddle points** are a bigger problem than local minima in high dimensions
- The Hessian is too expensive to compute for large models (this is why we use first-order methods like SGD instead of Newton's method)

---

### 2.2.3 Gradient Descent — The Core Optimization Algorithm

Gradient descent is **the** optimization algorithm behind most of ML. It finds the parameters that minimize a loss function.

#### The Idea

Imagine you're blindfolded on a hilly landscape. You want to reach the lowest point (valley). You can't see, but you can **feel the slope under your feet**. Strategy: always take a step **downhill** (in the direction of steepest descent).

This is gradient descent:
1. Start at some random point (random initial parameters)
2. Compute the gradient (direction of steepest ascent)
3. Take a step in the **opposite direction** (downhill)
4. Repeat until you converge (the gradient becomes approximately zero)

#### The Update Rule

$$\boldsymbol{\theta}_{new} = \boldsymbol{\theta}_{old} - \alpha \nabla L(\boldsymbol{\theta}_{old})$$

Where:
- $\boldsymbol{\theta}$ = model parameters (weights)
- $\alpha$ = **learning rate** (step size)
- $\nabla L$ = gradient of the loss function
- The minus sign = moving **opposite** to the gradient (downhill)

#### Three Variants of Gradient Descent

The variants differ in **how much data they use to compute the gradient at each step**:

##### 1. Batch Gradient Descent

Use the **entire training set** to compute the gradient at each step.

$$\nabla L = \frac{1}{n} \sum_{i=1}^{n} \nabla L_i(\boldsymbol{\theta})$$

**Pros:**
- Stable, smooth convergence
- Guaranteed to converge to the minimum (for convex functions)

**Cons:**
- Very slow for large datasets (must process all $n$ samples for each step)
- Requires entire dataset in memory

##### 2. Stochastic Gradient Descent (SGD)

Use **one random sample** to compute the gradient at each step.

$$\nabla L \approx \nabla L_i(\boldsymbol{\theta}) \quad \text{for a random sample } i$$

**Pros:**
- Very fast updates
- Can handle very large datasets
- The noise helps escape local minima

**Cons:**
- Very noisy — the loss zigzags wildly
- May not converge smoothly

##### 3. Mini-Batch Gradient Descent (The Practical Choice)

Use a **small batch** (typically 32, 64, 128, or 256 samples) to compute the gradient.

$$\nabla L \approx \frac{1}{B} \sum_{i=1}^{B} \nabla L_i(\boldsymbol{\theta}) \quad \text{for a batch of size } B$$

**Pros:**
- Balances speed and stability
- Leverages GPU parallelism (GPUs are designed for batch operations)
- The standard in practice

**Cons:**
- Adds a hyperparameter (batch size)

**Comparison:**

```
Convergence behavior:

Batch GD:      ————————————→ (smooth, slow)
SGD:           ∼∼∼∼∼∼∼∼∼∼∼→ (noisy, fast updates)  
Mini-Batch:    ∼∼—∼—∼—∼∼—→  (balanced)
```

#### Learning Rate — The Most Critical Hyperparameter

The learning rate $\alpha$ controls **how big a step you take** in each iteration.

| Learning Rate | What Happens |
|:---:|:---|
| **Too large** | Overshoots the minimum, oscillates, or diverges (loss goes to infinity) |
| **Too small** | Converges very slowly, may get stuck in local minima |
| **Just right** | Converges smoothly to a good minimum |

```
Loss
 │
 │  Too large: ╱╲╱╲╱╲  (oscillates/diverges)
 │            ╱      ╲
 │
 │  Too small: \_______________ (too slow, stuck)
 │
 │  Just right: \___  (smooth convergence)
 │                  \_____
 └──────────────────────────→ Iterations
```

**Learning rate schedules** — adjusting the learning rate during training:
- **Step decay:** Reduce by a factor every $k$ epochs
- **Exponential decay:** $\alpha_t = \alpha_0 \cdot e^{-kt}$
- **Cosine annealing:** Smooth cosine-shaped reduction
- **Warm-up:** Start small, increase, then decrease (used in Transformers)

#### Advanced Optimizers

Plain SGD has limitations (slow convergence, sensitivity to learning rate). These optimizers improve upon it:

##### Momentum

**Problem with vanilla SGD:** It oscillates in steep dimensions and moves slowly in flat dimensions.

**Solution:** Add a "velocity" that accumulates past gradients — like a ball rolling downhill that builds up speed.

$$\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \nabla L(\boldsymbol{\theta})$$
$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \alpha \mathbf{v}_t$$

Where $\beta$ (typically 0.9) controls how much past gradients influence the current step. This dampens oscillations and accelerates movement in consistent directions.

##### RMSProp (Root Mean Square Propagation)

**Problem:** Some parameters have large gradients, others have small ones. A single learning rate doesn't work well for all.

**Solution:** Adapt the learning rate **per parameter** by dividing by the running average of squared gradients.

$$s_t = \beta s_{t-1} + (1-\beta)(\nabla L)^2$$
$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \frac{\alpha}{\sqrt{s_t + \epsilon}} \nabla L$$

Parameters with large gradients get a **smaller effective learning rate**. Parameters with small gradients get a **larger effective learning rate**.

##### Adam (Adaptive Moment Estimation)

**The most popular optimizer in deep learning.** It combines Momentum (first moment) and RMSProp (second moment):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) \nabla L \quad \text{(first moment — momentum)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) (\nabla L)^2 \quad \text{(second moment — RMSProp)}$$

Bias correction (because $m$ and $v$ start at 0):
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

Update:
$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \frac{\alpha \hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Default hyperparameters: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$

> 🔑 **Practical advice:** Start with Adam. It works well out of the box. If you need the best possible performance and can afford tuning, SGD with momentum can sometimes generalize better.

---

### 2.2.4 Convex vs. Non-Convex Optimization

#### Convex Function

A function is **convex** if a line segment between any two points on the function lies **above or on** the function. Visually, it looks like a bowl (∪).

**Formal definition:** $f$ is convex if for all $\mathbf{x}, \mathbf{y}$ and $t \in [0, 1]$:

$$f(t\mathbf{x} + (1-t)\mathbf{y}) \leq t f(\mathbf{x}) + (1-t) f(\mathbf{y})$$

**Key property:** A convex function has **exactly one minimum** (the global minimum). There are no local minima traps. Gradient descent is guaranteed to find it.

**Examples of convex loss functions:**
- Mean Squared Error (MSE) for linear regression
- Cross-entropy loss for logistic regression
- Hinge loss for SVM

#### Non-Convex Function

A function with **multiple local minima, saddle points, and plateaus**. Visually, it's a bumpy landscape.

**Key property:** Gradient descent might get stuck in a **local minimum** that isn't the best (global minimum).

**Example:** Loss functions for neural networks are non-convex (because of the non-linear activation functions and layer compositions).

```
Convex:                    Non-Convex:
     ___                        _     _
    /   \                      / \   / \
   /     \                    /   \_/   \
  /       \                  /           \
 /    *    \                /  *   * *    \
/   min     \              /  local  local \
                              min    min
```

> 🔑 **In practice:** For classical ML (linear models, SVMs), loss functions are usually convex → gradient descent finds the global optimum. For deep learning, loss functions are non-convex → we rely on SGD's noise and techniques like momentum to find good (but not necessarily global) minima. Surprisingly, this works well in practice!

---

### 2.2.5 Lagrange Multipliers

**Lagrange multipliers** solve **constrained optimization** problems — finding the minimum (or maximum) of a function **subject to constraints**.

#### The Problem

Minimize $f(\mathbf{x})$ subject to $g(\mathbf{x}) = 0$

#### The Method

Create the **Lagrangian**:

$$\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda g(\mathbf{x})$$

Where $\lambda$ is the **Lagrange multiplier**.

Set all partial derivatives to zero and solve:

$$\frac{\partial \mathcal{L}}{\partial x_i} = 0 \quad \text{for all } i, \quad \frac{\partial \mathcal{L}}{\partial \lambda} = 0$$

#### Simple Example

Minimize $f(x, y) = x^2 + y^2$ subject to $x + y = 4$.

**Lagrangian:**
$$\mathcal{L} = x^2 + y^2 + \lambda(x + y - 4)$$

**Set partial derivatives to zero:**
$$\frac{\partial \mathcal{L}}{\partial x} = 2x + \lambda = 0 \Rightarrow x = -\lambda/2$$
$$\frac{\partial \mathcal{L}}{\partial y} = 2y + \lambda = 0 \Rightarrow y = -\lambda/2$$
$$\frac{\partial \mathcal{L}}{\partial \lambda} = x + y - 4 = 0$$

From the first two: $x = y$. Substituting into the constraint: $2x = 4 \Rightarrow x = y = 2$.

The minimum of $x^2 + y^2$ on the line $x + y = 4$ is at $(2, 2)$, where $f = 8$.

#### Where It Appears in ML

- **SVM derivation:** The primal SVM optimization problem is a constrained optimization. Using Lagrange multipliers, we convert it to the **dual form**, which leads to the **kernel trick**.
- **PCA:** Can be formulated as maximizing variance subject to the constraint that eigenvectors have unit norm.
- **Regularization:** Adding $L_1$ or $L_2$ penalties is equivalent (via Lagrange multipliers) to constraining the parameter space.

> 🔑 **The SVM connection:** Understanding Lagrange multipliers is essential for understanding how SVMs work mathematically. The dual formulation reveals that the decision boundary depends only on the **support vectors** (the data points where the Lagrange multiplier $\alpha_i > 0$).

---

## 2.3 Probability & Statistics

Probability is the language of **uncertainty**. Since ML deals with noisy, incomplete data and makes predictions that are inherently uncertain, probability is everywhere.

---

### 2.3.1 Probability Distributions

A **probability distribution** describes **how likely different outcomes are**. Think of it as a recipe that tells you the probability of each possible value a random variable can take.

#### Discrete Distributions (Countable Outcomes)

##### Bernoulli Distribution

**What:** A single experiment with two outcomes — success (1) or failure (0).

$$P(X = 1) = p, \quad P(X = 0) = 1-p$$

- **Mean:** $E[X] = p$
- **Variance:** $\text{Var}(X) = p(1-p)$

**Example:** Flipping a coin once. $p = 0.5$ for a fair coin.

**In ML:** Each output of a **binary classifier** follows a Bernoulli distribution. The sigmoid function in logistic regression outputs $p$ — the probability of class 1.

##### Binomial Distribution

**What:** The number of successes in $n$ **independent** Bernoulli trials.

$$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}$$

- **Mean:** $E[X] = np$
- **Variance:** $\text{Var}(X) = np(1-p)$

**Example:** Flip a coin 10 times. What's the probability of getting exactly 7 heads?

$$P(X = 7) = \binom{10}{7} (0.5)^7 (0.5)^3 = 120 \times 0.0078 \times 0.125 = 0.117$$

**In ML:** If your model has 80% accuracy, the probability of getting exactly $k$ correct predictions out of $n$ follows a Binomial distribution.

##### Poisson Distribution

**What:** The number of events occurring in a fixed interval of time/space, when events are rare and independent.

$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

- **Mean:** $E[X] = \lambda$
- **Variance:** $\text{Var}(X) = \lambda$

**Example:** Number of website visits per hour ($\lambda = 50$). Number of customer complaints per day.

**In ML:** Poisson regression (for count data), modeling event rates, anomaly detection (unusually high counts).

##### Multinomial Distribution

**What:** Generalization of Binomial to **more than 2 categories**. $n$ trials, each with $k$ possible outcomes.

**Example:** Rolling a die 60 times. How many 1s, 2s, 3s, 4s, 5s, 6s?

**In ML:** Multi-class classification outputs, text modeling (word counts in documents for Naive Bayes).

---

#### Continuous Distributions (Uncountable Outcomes)

##### Gaussian (Normal) Distribution ⭐

**The most important distribution in all of statistics and ML.**

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

- **Parameters:** Mean $\mu$ (center), standard deviation $\sigma$ (spread)
- **Mean:** $E[X] = \mu$
- **Variance:** $\text{Var}(X) = \sigma^2$

**The 68-95-99.7 Rule:**
- 68% of data falls within 1 standard deviation of the mean ($\mu \pm \sigma$)
- 95% within 2 standard deviations ($\mu \pm 2\sigma$)
- 99.7% within 3 standard deviations ($\mu \pm 3\sigma$)

```
                   68%
              ┌─────────────┐
         95%  │             │
    ┌─────────┼─────────────┼──────────┐
    │         │     ╱╲      │          │
    │         │    ╱  ╲     │          │
    │         │   ╱    ╲    │          │
    │        ╱│  ╱      ╲   │╲         │
    │       ╱ │ ╱        ╲  │ ╲        │
    │     ╱   │╱          ╲ │   ╲      │
    │___╱     │            ╲│     ╲____|
   μ-3σ  μ-2σ  μ-σ    μ    μ+σ  μ+2σ  μ+3σ
```

**Why it's everywhere:**
1. **Central Limit Theorem:** Averages of many independent random variables tend toward a Normal distribution (regardless of the original distribution)
2. **Gaussian Naive Bayes** assumes features are normally distributed
3. **Linear Regression** assumes residuals are normally distributed
4. **LDA** assumes class-conditional distributions are Gaussian
5. **Gaussian Mixture Models** model data as a mixture of Gaussians
6. **Standardization** (Z-score) normalizes features to $\mu=0, \sigma=1$

##### Uniform Distribution

**What:** All values in a range $[a, b]$ are equally likely.

$$f(x) = \frac{1}{b-a} \quad \text{for } a \leq x \leq b$$

**In ML:** Random initialization of weights, generating random numbers, prior distribution when you have no prior knowledge (non-informative prior).

##### Exponential Distribution

**What:** Time between events in a Poisson process.

$$f(x) = \lambda e^{-\lambda x} \quad \text{for } x \geq 0$$

**In ML:** Modeling waiting times, survival analysis.

##### Beta Distribution

**What:** A flexible distribution on $[0, 1]$ — perfect for modeling **probabilities**.

$$f(x; \alpha, \beta) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}$$

**In ML:** **Prior distribution** for probabilities in Bayesian inference (conjugate prior for Bernoulli/Binomial). Controls how strongly we believe our prior belief.

---

### 2.3.2 Bayes' Theorem & Conditional Probability

#### Conditional Probability

The probability of event A happening **given that** event B has already happened:

$$P(A|B) = \frac{P(A \cap B)}{P(B)}$$

**Example:** Probability of it raining ($A$) given that the sky is cloudy ($B$).

#### Bayes' Theorem

**The most important formula in probability for ML:**

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$$

In ML notation:

$$\underbrace{P(\text{hypothesis}|\text{data})}_{\text{posterior}} = \frac{\overbrace{P(\text{data}|\text{hypothesis})}^{\text{likelihood}} \cdot \overbrace{P(\text{hypothesis})}^{\text{prior}}}{\underbrace{P(\text{data})}_{\text{evidence}}}$$

| Term | What it means | Example |
|------|--------------|---------|
| **Prior** $P(H)$ | What we believed before seeing data | "1% of patients have this disease" |
| **Likelihood** $P(D|H)$ | How likely is the data if the hypothesis is true | "Test is positive 95% of the time for sick patients" |
| **Evidence** $P(D)$ | Overall probability of the data | "5% of all test results are positive" |
| **Posterior** $P(H|D)$ | Updated belief after seeing data | "Given a positive test, what's the probability of disease?" |

#### The Classic Medical Test Example

- Disease prevalence (prior): $P(\text{disease}) = 0.01$ (1 in 100)
- Test sensitivity: $P(\text{positive}|\text{disease}) = 0.95$ (95% true positive rate)
- Test specificity: $P(\text{negative}|\text{no disease}) = 0.95$ (95% true negative rate)
- So: $P(\text{positive}|\text{no disease}) = 0.05$ (5% false positive rate)

**Question:** If a patient tests positive, what's the probability they actually have the disease?

**Step 1:** Compute $P(\text{positive})$ (total probability of a positive test):

$$P(\text{positive}) = P(\text{positive}|\text{disease}) \cdot P(\text{disease}) + P(\text{positive}|\text{no disease}) \cdot P(\text{no disease})$$
$$= 0.95 \times 0.01 + 0.05 \times 0.99 = 0.0095 + 0.0495 = 0.059$$

**Step 2:** Apply Bayes' Theorem:

$$P(\text{disease}|\text{positive}) = \frac{0.95 \times 0.01}{0.059} = \frac{0.0095}{0.059} \approx 0.161 = 16.1\%$$

> 🔑 **Surprising result!** Even with a 95% accurate test, a positive result only means a 16.1% chance of having the disease! This is because the disease is rare (low prior) — most positive tests are **false positives** from the large healthy population.

**Why this matters in ML:**
- **Naive Bayes classifier** directly uses Bayes' theorem
- **Bayesian inference** for model parameters
- Understanding **base rates** when evaluating classifier performance
- Why **accuracy is misleading for imbalanced datasets** (same logic!)

---

### 2.3.3 Expectation, Variance, Covariance, Correlation

#### Expectation (Mean)

The **expected value** is the **average outcome** you'd expect over many repetitions.

**Discrete:** $E[X] = \sum_{x} x \cdot P(x)$

**Continuous:** $E[X] = \int_{-\infty}^{\infty} x \cdot f(x) \, dx$

**Properties:**
- $E[aX + b] = aE[X] + b$ (linearity)
- $E[X + Y] = E[X] + E[Y]$ (always true, even if $X$ and $Y$ are dependent)
- $E[XY] = E[X]E[Y]$ only if $X$ and $Y$ are **independent**

#### Variance

Measures **how spread out** values are around the mean. How much individual outcomes deviate from the expected value.

$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

**Standard deviation:** $\sigma = \sqrt{\text{Var}(X)}$

**Properties:**
- $\text{Var}(aX + b) = a^2 \text{Var}(X)$ (adding a constant doesn't change spread)
- $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X, Y)$
- If independent: $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$

**In ML:** Variance is central to:
- The **bias-variance tradeoff** (Module 6)
- Feature scaling (StandardScaler: divide by standard deviation)
- PCA (find directions of maximum variance)

#### Covariance

Measures how two variables **change together**:

$$\text{Cov}(X, Y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X]E[Y]$$

- $\text{Cov}(X, Y) > 0$: X and Y tend to increase together
- $\text{Cov}(X, Y) < 0$: When X increases, Y tends to decrease
- $\text{Cov}(X, Y) = 0$: No linear relationship (but they could still be dependent non-linearly!)

**The Covariance Matrix** — for a dataset with $d$ features:

$$\boldsymbol{\Sigma} = \begin{bmatrix} \text{Var}(X_1) & \text{Cov}(X_1, X_2) & \cdots \\ \text{Cov}(X_2, X_1) & \text{Var}(X_2) & \cdots \\ \vdots & \vdots & \ddots \end{bmatrix}$$

This matrix is **symmetric** and **positive semi-definite**. It captures all pairwise relationships between features.

**In ML:** The covariance matrix is central to:
- **PCA** (eigendecomposition of the covariance matrix)
- **LDA** (within-class and between-class covariance matrices)
- **Gaussian Mixture Models** (each component has its own covariance matrix)
- **Multicollinearity detection** (high off-diagonal values)

#### Correlation

**Standardized covariance** — normalized to the range $[-1, 1]$:

$$\rho(X, Y) = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$$

| $\rho$ Value | Interpretation |
|:---:|:---|
| $+1$ | Perfect positive linear relationship |
| $0$ | No linear relationship |
| $-1$ | Perfect negative linear relationship |

**Important:** Correlation measures **linear** relationships only. Two variables can have $\rho = 0$ but still be strongly related non-linearly (e.g., $Y = X^2$).

> 🔑 **"Correlation does not imply causation"** — The most important principle in statistics. Ice cream sales and drowning deaths are correlated, but eating ice cream doesn't cause drowning. Both are caused by hot weather (confounding variable).

---

### 2.3.4 Maximum Likelihood Estimation (MLE)

MLE is the most widely used method for **fitting a statistical model to data**. It answers: **"What parameter values make the observed data most likely?"**

#### The Idea

Given observed data $\mathbf{x} = \{x_1, x_2, \ldots, x_n\}$ and a model with parameter $\theta$:

1. Write the **likelihood function**: $L(\theta) = P(\text{data}|\theta) = \prod_{i=1}^{n} P(x_i|\theta)$
2. Find $\theta$ that **maximizes** $L(\theta)$

Since products are hard to work with, we take the **log** (log is monotonically increasing, so maximizing log-likelihood = maximizing likelihood):

$$\ell(\theta) = \log L(\theta) = \sum_{i=1}^{n} \log P(x_i|\theta)$$

3. Take the derivative, set it to zero, and solve for $\theta$.

#### Step-by-Step Example: Coin Flip

You flip a coin 10 times: H, H, T, H, T, H, H, H, T, H (7 heads, 3 tails).

What is the MLE estimate of $p$ (probability of heads)?

**Step 1:** Write the likelihood (each flip is Bernoulli):
$$L(p) = p^7 (1-p)^3$$

**Step 2:** Take the log:
$$\ell(p) = 7\log(p) + 3\log(1-p)$$

**Step 3:** Differentiate and set to zero:
$$\frac{d\ell}{dp} = \frac{7}{p} - \frac{3}{1-p} = 0$$

$$7(1-p) = 3p \Rightarrow 7 - 7p = 3p \Rightarrow 7 = 10p \Rightarrow p = 0.7$$

So the MLE estimate is $\hat{p} = 0.7$ — which is simply the observed proportion of heads! The math confirms the intuitive answer.

#### MLE in ML

| Model | What MLE Estimates |
|-------|-------------------|
| **Linear Regression** | Minimizing MSE is equivalent to MLE when errors are Gaussian |
| **Logistic Regression** | Minimizing cross-entropy loss = MLE for Bernoulli/Binomial |
| **Naive Bayes** | MLE estimates the class-conditional probabilities |
| **Gaussian Mixture Models** | EM algorithm = iterative MLE |

> 🔑 **MLE and Loss Functions:** When you minimize MSE in linear regression, you're actually doing MLE under the assumption that errors are normally distributed. When you minimize cross-entropy in logistic regression, you're doing MLE under the Bernoulli assumption. **Most loss functions in ML are just negative log-likelihoods!**

---

### 2.3.5 Maximum A Posteriori (MAP) Estimation

MAP is like MLE but with a **prior belief** about the parameters.

#### MLE vs MAP

**MLE:** $\hat{\theta}_{MLE} = \arg\max_\theta P(\text{data}|\theta)$

Just find the parameter that makes the data most likely. No prior assumptions about $\theta$.

**MAP:** $\hat{\theta}_{MAP} = \arg\max_\theta P(\theta|\text{data}) = \arg\max_\theta P(\text{data}|\theta) \cdot P(\theta)$

Find the parameter that maximizes the **posterior** probability — which includes both the likelihood AND a prior belief about $\theta$.

In log form:
$$\hat{\theta}_{MAP} = \arg\max_\theta \left[\sum_{i} \log P(x_i|\theta) + \log P(\theta)\right]$$

The only difference from MLE is the $+ \log P(\theta)$ term (the prior).

#### The Connection to Regularization

**This is a beautiful connection:**

| Prior Distribution on $\theta$ | Regularization Equivalent |
|-------------------------------|--------------------------|
| **Gaussian prior:** $P(\theta) \propto e^{-\frac{\theta^2}{2\sigma^2}}$ | **$L_2$ regularization (Ridge):** $\lambda\|\theta\|_2^2$ |
| **Laplacian prior:** $P(\theta) \propto e^{-\frac{|\theta|}{b}}$ | **$L_1$ regularization (Lasso):** $\lambda\|\theta\|_1$ |

So:
- **Ridge regression** = MLE + Gaussian prior on weights = MAP with Gaussian prior
- **Lasso regression** = MLE + Laplacian prior on weights = MAP with Laplacian prior
- **No regularization** = pure MLE (no prior, or uniform prior)

> 🔑 **Regularization is just Bayesian prior belief in disguise.** Ridge says "I believe the weights are small and normally distributed around 0." Lasso says "I believe many weights are exactly 0." This Bayesian interpretation makes regularization feel much less ad hoc.

---

### 2.3.6 Central Limit Theorem (CLT)

**Statement:**

> The distribution of the **sample mean** (average of $n$ independent observations) approaches a **Normal distribution** as $n$ increases — regardless of the original distribution.

$$\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i \xrightarrow{d} \mathcal{N}\left(\mu, \frac{\sigma^2}{n}\right)$$

**In words:** Take any population (skewed, uniform, bimodal — whatever). Draw samples of size $n$, compute their means. The distribution of these means will be approximately Normal, even if the original data is not!

**Why it matters:**
- Justifies using Gaussian assumptions in many statistical tests
- Foundation of **confidence intervals** and **hypothesis testing**
- Explains why the Normal distribution appears so often in nature (many measurements are averages of many small effects)
- In ML: Justifies certain modeling assumptions and explains why averaging predictions (ensemble methods) works well

---

### 2.3.7 Hypothesis Testing

Hypothesis testing is a formal framework for making decisions from data. While not directly an ML algorithm, it's essential for **evaluating ML models**, **A/B testing**, and **feature selection**.

#### The Framework

1. **Null Hypothesis ($H_0$):** The default assumption (e.g., "this feature has no effect", "the two models perform equally")
2. **Alternative Hypothesis ($H_1$):** What you're trying to show (e.g., "this feature has an effect", "model A is better than model B")
3. **Test Statistic:** A number calculated from the data that measures evidence against $H_0$
4. **p-value:** The probability of observing data **at least as extreme as yours** if $H_0$ were true
5. **Decision:** If $p$-value < significance level $\alpha$ (typically 0.05), reject $H_0$

#### Understanding p-values

$$p\text{-value} = P(\text{data this extreme or more} | H_0 \text{ is true})$$

| p-value | Interpretation |
|:---:|:---|
| $p < 0.01$ | Very strong evidence against $H_0$ |
| $0.01 \leq p < 0.05$ | Strong evidence against $H_0$ |
| $0.05 \leq p < 0.10$ | Weak evidence against $H_0$ |
| $p \geq 0.10$ | Little to no evidence against $H_0$ |

> ⚠️ **The p-value is NOT the probability that $H_0$ is true!** It's the probability of seeing data this extreme IF $H_0$ were true. This is a subtle but critical distinction.

#### Type I and Type II Errors

|  | $H_0$ is actually TRUE | $H_0$ is actually FALSE |
|:---:|:---:|:---:|
| **Reject $H_0$** | **Type I Error** (False Positive) — probability = $\alpha$ | ✅ Correct (True Positive) — probability = Power |
| **Fail to reject $H_0$** | ✅ Correct (True Negative) | **Type II Error** (False Negative) — probability = $\beta$ |

- **Type I Error** ($\alpha$): Rejecting $H_0$ when it's true ("false alarm"). The significance level $\alpha$ controls this.
- **Type II Error** ($\beta$): Failing to reject $H_0$ when it's false ("missed detection").
- **Power** = $1 - \beta$: Probability of correctly detecting a true effect. Higher power = better.

**In ML:**
- This maps directly to **precision and recall** in classification!
- Type I Error = False Positive → affects Precision
- Type II Error = False Negative → affects Recall
- A/B testing for model comparison uses hypothesis testing

#### Power

The **power** of a test is the probability of correctly rejecting $H_0$ when it is false:

$$\text{Power} = 1 - \beta = P(\text{Reject } H_0 | H_0 \text{ is false})$$

Power depends on:
- **Sample size $n$:** More data → higher power
- **Effect size:** Larger effects are easier to detect
- **Significance level $\alpha$:** More lenient threshold → higher power (but more false positives)
- **Variance:** Less noisy data → higher power

---

### 2.3.8 Confidence Intervals

A **confidence interval** provides a range of plausible values for an unknown parameter.

**A 95% confidence interval** means: if you repeated the experiment many times, 95% of the computed intervals would contain the true parameter value.

$$\text{CI} = \bar{x} \pm z_{\alpha/2} \cdot \frac{\sigma}{\sqrt{n}}$$

For a 95% CI: $z_{0.025} = 1.96$

**Example:** Sample mean $\bar{x} = 50$, $\sigma = 10$, $n = 100$:

$$\text{CI} = 50 \pm 1.96 \cdot \frac{10}{\sqrt{100}} = 50 \pm 1.96 = [48.04, 51.96]$$

**In ML:**
- Confidence intervals for model performance metrics (accuracy, AUC)
- Quantifying uncertainty in predictions
- Comparing models: if confidence intervals overlap, the difference might not be significant

> ⚠️ **Common misinterpretation:** A 95% CI does NOT mean "there's a 95% probability the true value is in this interval." The true value is fixed — it either is or isn't in the interval. The 95% refers to the long-run frequency of the procedure.

---

## 2.4 Information Theory

Information theory, founded by Claude Shannon, provides a mathematical framework for quantifying **information, uncertainty, and surprise**. In ML, it's used primarily in **decision trees, loss functions, and comparing distributions**.

---

### 2.4.1 Entropy

**Entropy** measures the **uncertainty** or **disorder** in a probability distribution. The more uncertain the outcome, the higher the entropy.

$$H(X) = -\sum_{i=1}^{n} p(x_i) \log_2 p(x_i)$$

(We use $\log_2$ for bits, $\ln$ for nats. The base doesn't change the concept.)

#### Building Intuition

**Example 1: Fair coin**

$P(\text{heads}) = 0.5$, $P(\text{tails}) = 0.5$

$$H = -(0.5 \log_2 0.5 + 0.5 \log_2 0.5) = -(0.5 \times (-1) + 0.5 \times (-1)) = 1 \text{ bit}$$

Maximum uncertainty — you have absolutely no idea what the outcome will be.

**Example 2: Biased coin**

$P(\text{heads}) = 0.9$, $P(\text{tails}) = 0.1$

$$H = -(0.9 \log_2 0.9 + 0.1 \log_2 0.1) = -(0.9 \times (-0.152) + 0.1 \times (-3.322)) = 0.469 \text{ bits}$$

Lower entropy — you're pretty sure it'll be heads, so there's less surprise/uncertainty.

**Example 3: Two-headed coin**

$P(\text{heads}) = 1.0$, $P(\text{tails}) = 0.0$

$$H = -(1.0 \log_2 1.0) = 0 \text{ bits}$$

Zero entropy — no uncertainty at all. You know the outcome.

**Key insight:**
- **Maximum entropy** when all outcomes are equally likely (uniform distribution)
- **Minimum entropy (0)** when one outcome is certain
- Entropy quantifies **how much information you gain on average** from observing an outcome

#### Entropy in ML: Decision Trees

In decision trees, entropy measures the **impurity** of a node (how mixed the classes are):

- A node with 50% class A and 50% class B has **high entropy** (very impure) → needs further splitting
- A node with 100% class A has **zero entropy** (pure) → no need to split
- The tree splitting algorithm chooses the feature that **reduces entropy the most**

---

### 2.4.2 Cross-Entropy

**Cross-entropy** measures the difference between **two probability distributions**: the true distribution $p$ and the predicted distribution $q$.

$$H(p, q) = -\sum_{i} p(x_i) \log q(x_i)$$

**Interpretation:** The average number of bits needed to encode data from distribution $p$ using a code optimized for distribution $q$.

If $q$ is a good approximation of $p$, cross-entropy is low. If $q$ is a bad approximation, cross-entropy is high.

#### Cross-Entropy as a Loss Function in ML

For **binary classification** (where the true label $y$ is 0 or 1, and the prediction $\hat{y}$ is the predicted probability):

$$L = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$$

This is the **binary cross-entropy loss** — the standard loss function for logistic regression and binary classifiers.

**Why it works:**
- If $y = 1$ and $\hat{y} = 0.99$: $L = -\log(0.99) = 0.01$ (low loss — correct prediction) ✅
- If $y = 1$ and $\hat{y} = 0.01$: $L = -\log(0.01) = 4.61$ (high loss — wrong prediction) ❌
- If $y = 0$ and $\hat{y} = 0.01$: $L = -\log(0.99) = 0.01$ (low loss — correct prediction) ✅
- If $y = 0$ and $\hat{y} = 0.99$: $L = -\log(0.01) = 4.61$ (high loss — wrong prediction) ❌

The loss **penalizes confident wrong predictions very heavily** (log goes to infinity as the predicted probability approaches 0 for the wrong class).

---

### 2.4.3 KL Divergence (Kullback-Leibler Divergence)

KL Divergence measures **how much one distribution $q$ differs from a reference distribution $p$**:

$$D_{KL}(p \| q) = \sum_{i} p(x_i) \log \frac{p(x_i)}{q(x_i)} = H(p, q) - H(p)$$

**Properties:**
- $D_{KL}(p \| q) \geq 0$ always (Gibbs' inequality)
- $D_{KL}(p \| q) = 0$ if and only if $p = q$
- **Not symmetric:** $D_{KL}(p \| q) \neq D_{KL}(q \| p)$ (so it's not a true "distance")

**Relationship:** Cross-entropy = Entropy + KL Divergence

$$H(p, q) = H(p) + D_{KL}(p \| q)$$

Since $H(p)$ is constant (the true distribution doesn't change), **minimizing cross-entropy is equivalent to minimizing KL divergence**. This is why cross-entropy is used as a loss function — it drives the model's predictions $q$ to match the true distribution $p$.

**In ML:**
- **Loss functions:** Minimizing cross-entropy = minimizing KL divergence
- **Variational Autoencoders (VAEs):** The loss includes a KL divergence term between the learned distribution and a prior
- **Knowledge distillation:** Transfer knowledge from a large model to a small one by minimizing KL divergence between their outputs

---

### 2.4.4 Information Gain

**Information Gain** measures **how much entropy decreases** when we split data based on a feature. It's the key criterion for building decision trees.

$$\text{Information Gain}(S, A) = H(S) - \sum_{v \in \text{values}(A)} \frac{|S_v|}{|S|} H(S_v)$$

Where:
- $H(S)$ = entropy of the whole dataset before splitting
- $A$ = the feature we're splitting on
- $S_v$ = subset of data where feature $A$ has value $v$

**Step-by-Step Example:**

Suppose you have 14 data points: 9 "Yes" and 5 "No" for playing tennis.

**Before split (parent entropy):**
$$H(S) = -\frac{9}{14}\log_2\frac{9}{14} - \frac{5}{14}\log_2\frac{5}{14} = 0.940 \text{ bits}$$

**Split on "Outlook" (Sunny, Overcast, Rain):**
- Sunny: 5 samples (2 Yes, 3 No) → $H = 0.971$
- Overcast: 4 samples (4 Yes, 0 No) → $H = 0.0$ (pure!)
- Rain: 5 samples (3 Yes, 2 No) → $H = 0.971$

**Weighted average entropy after split:**
$$H_{after} = \frac{5}{14}(0.971) + \frac{4}{14}(0.0) + \frac{5}{14}(0.971) = 0.694$$

**Information Gain:**
$$IG = 0.940 - 0.694 = 0.246 \text{ bits}$$

This feature reduces uncertainty by 0.246 bits. The feature with the **highest information gain** is chosen for the split. The ID3 and C4.5 decision tree algorithms use this criterion.

---

### 2.4.5 Mutual Information

**Mutual Information** measures **how much knowing one variable tells you about another**:

$$I(X; Y) = \sum_{x,y} p(x,y) \log \frac{p(x,y)}{p(x)p(y)} = H(X) - H(X|Y) = H(Y) - H(Y|X)$$

**Properties:**
- $I(X; Y) \geq 0$
- $I(X; Y) = 0$ if and only if $X$ and $Y$ are independent
- $I(X; Y) = I(Y; X)$ (symmetric — unlike KL divergence!)

**In ML:**
- **Feature selection:** Select features with the highest mutual information with the target variable. Unlike correlation, mutual information captures **non-linear** dependencies too!
- **Information Gain in decision trees** is actually the mutual information between the feature and the target class.

**Comparison with Correlation:**

| | **Correlation** | **Mutual Information** |
|---|---|---|
| Captures | Linear relationships only | Any dependency (linear or non-linear) |
| Range | $[-1, +1]$ | $[0, \infty)$ |
| Direction | Shows positive/negative direction | Only shows strength, not direction |
| Use in ML | Quick feature screening | Feature selection, tree building |

---

## 2.5 Summary: Math Concepts → Where They Appear in ML

| Math Concept | ML Applications |
|-------------|----------------|
| Dot Product | Linear model predictions, cosine similarity |
| Matrix Multiplication | Dataset transformations, neural networks, PCA |
| Eigenvalues/Eigenvectors | PCA, spectral clustering, SVD |
| SVD | PCA (implementation), recommendations, dimensionality reduction |
| $L_1$ / $L_2$ Norms | Lasso / Ridge regularization, distance metrics |
| Derivatives & Gradients | Gradient descent, backpropagation |
| Chain Rule | Backpropagation through layers |
| Hessian | Newton's method, convexity analysis |
| Gradient Descent | Training virtually every ML model |
| Convexity | Guarantees for optimization (linear/logistic regression) |
| Lagrange Multipliers | SVM derivation, constrained optimization |
| Gaussian Distribution | LDA, Naive Bayes, GMMs, assumptions in linear regression |
| Bayes' Theorem | Naive Bayes, Bayesian inference, MAP estimation |
| MLE | Deriving loss functions (MSE, cross-entropy) |
| MAP | Regularization (Ridge = Gaussian prior, Lasso = Laplacian prior) |
| CLT | Justifies Gaussian assumptions, ensemble methods |
| Hypothesis Testing | A/B testing, feature selection, model comparison |
| Entropy | Decision tree splitting criterion |
| Cross-Entropy | Loss function for classification |
| KL Divergence | Comparing distributions, VAEs |
| Information Gain | Feature splitting in decision trees |
| Mutual Information | Feature selection |

---

## 2.6 Interview Questions You Should Be Able to Answer

1. **What is the dot product and where is it used in ML?**
2. **Explain eigenvalues and eigenvectors. How are they used in PCA?**
3. **What is SVD? How is it different from eigendecomposition?**
4. **What is the difference between $L_1$ and $L_2$ norms? Why does $L_1$ lead to sparsity?**
5. **Explain gradient descent. What are the three variants?**
6. **What is the learning rate and what happens if it's too high or too low?**
7. **Compare SGD, Momentum, RMSProp, and Adam.** When would you use each?
8. **What is the difference between convex and non-convex optimization?** Which ML models have convex loss functions?
9. **What is Bayes' Theorem?** Walk through the medical test example.
10. **What is MLE?** How does minimizing MSE relate to MLE?
11. **What is the connection between MAP estimation and regularization?**
12. **Explain entropy. What is its role in decision trees?**
13. **What is cross-entropy loss?** Why is it used instead of MSE for classification?
14. **What is KL divergence? Why is it not a distance metric?**
15. **What is information gain? How is it computed?**
16. **What is mutual information and how does it compare to correlation?**
17. **Explain the Central Limit Theorem.** Why is it important?
18. **What is a p-value?** What is a common misinterpretation?
19. **What is the difference between Type I and Type II errors?** How do they relate to precision and recall?
20. **What are Lagrange multipliers?** Where do they appear in ML?

---

*← Previous: Module 1 — Foundations of Machine Learning | Next: Module 3 — Data Preprocessing & Feature Engineering →*
