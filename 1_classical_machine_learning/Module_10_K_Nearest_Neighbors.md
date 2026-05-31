# Module 10: K-Nearest Neighbors (KNN)

---

> 📝 **KNN is the simplest ML algorithm** — and that's both its strength and weakness. It's the perfect starting point for understanding instance-based learning.

---

## 10.1 Instance-Based (Lazy) Learning

### The Key Difference

| | **Eager Learning** (most algorithms) | **Lazy Learning** (KNN) |
|---|---|---|
| **Training phase** | Builds a model from data | **No training!** Just stores the data |
| **Prediction phase** | Uses the stored model | Computes everything at prediction time |
| **Examples** | Linear Regression, SVM, Trees, NNs | KNN, Kernel Density Estimation |

**KNN's philosophy:** "Tell me who your neighbors are, and I'll tell you who you are."

**Algorithm for prediction:**
1. Given a new point $\mathbf{x}$
2. Find the $K$ closest training points (neighbors) based on some distance metric
3. **Classification:** Take a majority vote of the neighbors' labels
4. **Regression:** Take the mean (or weighted mean) of the neighbors' values

```
New point = ★

K=3:  Find 3 nearest neighbors
      ★ is surrounded by 2 × ● and 1 × ○
      Majority vote → predict ●

  ○       ●
     ○  ● ★  ●      ← 3 nearest: ●, ●, ○
  ○      ●           → predict ●
       ○
```

---

## 10.2 Distance Metrics

The choice of distance metric is **critical** — it defines what "nearest" means.

### 10.2.1 Euclidean Distance ($L_2$)

$$d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{i=1}^{p}(x_i - y_i)^2}$$

**Straight-line distance.** The most common and default choice.

**When to use:** Continuous features, data is roughly spherically distributed, features are on similar scales.

### 10.2.2 Manhattan Distance ($L_1$)

$$d(\mathbf{x}, \mathbf{y}) = \sum_{i=1}^{p}|x_i - y_i|$$

**Grid/city-block distance.** Sum of absolute differences along each axis.

**When to use:** Features are on different scales (more robust than Euclidean), or when you want a distance metric that's less sensitive to outliers.

### 10.2.3 Minkowski Distance (Generalized)

$$d(\mathbf{x}, \mathbf{y}) = \left(\sum_{i=1}^{p}|x_i - y_i|^q\right)^{1/q}$$

Euclidean = Minkowski with $q=2$. Manhattan = Minkowski with $q=1$.

### 10.2.4 Cosine Similarity

$$\text{similarity}(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|}$$

$$\text{distance} = 1 - \text{similarity}$$

**Measures the angle** between vectors, not their magnitude.

**When to use:** Text data (TF-IDF vectors), recommendation systems, high-dimensional sparse data. Two documents about the same topic have similar word distributions (small angle) regardless of document length.

### 10.2.5 Hamming Distance

$$d(\mathbf{x}, \mathbf{y}) = \sum_{i=1}^{p}\mathbb{1}(x_i \neq y_i)$$

**Count of features that differ.** Used for categorical/binary features.

### Choosing the Right Distance Metric

| Data Type | Recommended Distance |
|-----------|---------------------|
| Continuous, similar scales | Euclidean |
| Continuous, different scales or outliers | Manhattan |
| Sparse, high-dimensional (text) | Cosine |
| Categorical/Binary | Hamming |
| Mixed | Gower distance |

---

## 10.3 Choosing $K$

$K$ is the **only major hyperparameter** in KNN, and it has a profound effect:

### Small $K$ (e.g., $K = 1$)

- Very complex, **wiggly decision boundary**
- Sensitive to noise (a single mislabeled point changes the prediction)
- **Low bias, high variance** → overfitting

### Large $K$ (e.g., $K = n$)

- Very smooth boundary (at $K = n$, always predicts the majority class)
- Misses local patterns
- **High bias, low variance** → underfitting

```
K = 1:                    K = 5:                   K = n:
·╱·╲·╱·╲·╱·             ·───·───·───·              ─────────────
(very wiggly,            (smoother,               (just predicts
 overfitting)             balanced)                majority class)
```

### How to Choose $K$

1. **Cross-validation:** Try $K = 1, 3, 5, 7, \ldots$ and pick the one with best CV score
2. **Rule of thumb:** $K = \sqrt{n}$ where $n$ is the number of training samples
3. **Use odd $K$** for binary classification to avoid ties
4. **Start with $K = 5$** as a reasonable default

---

## 10.4 Weighted KNN

In standard KNN, all $K$ neighbors vote equally. But closer neighbors should have more influence!

**Distance-weighted voting:**
$$w_i = \frac{1}{d(\mathbf{x}, \mathbf{x}_i)^2}$$

Closer neighbors get **higher weight**.

```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')  # Distance-weighted
```

**Advantage:** Less sensitive to the choice of $K$. Even with large $K$, distant neighbors barely influence the prediction.

---

## 10.5 Curse of Dimensionality

### The Problem

KNN relies on the concept of "nearness." But in high-dimensional spaces, the concept of distance **breaks down**.

**Key phenomena in high dimensions:**

1. **All points become equidistant:** As dimensions increase, the difference between the nearest and farthest point shrinks:
   $$\frac{d_{max} - d_{min}}{d_{min}} \to 0 \quad \text{as } p \to \infty$$
   
   If all points are roughly the same distance apart, "nearest neighbor" loses meaning.

2. **The volume explodes:** The volume of a unit hypercube grows exponentially ($2^p$). To maintain the same **density** of data, you need exponentially more samples.

3. **Most of the volume is at the surface:** In a high-dimensional hypersphere, almost all the volume is concentrated near the surface, not the center. This makes sampling very difficult.

### The Practical Implication

| Dimensions | Samples Needed (rough guide) |
|:---:|:---:|
| 2 | 100 |
| 10 | 10,000 |
| 50 | Millions |
| 100 | More than exist in most datasets |

> 🔑 **KNN performs poorly in high dimensions** unless you: (1) reduce dimensionality first (PCA), (2) use feature selection, or (3) have a very large dataset.

---

## 10.6 Efficient Neighbor Search

Naive KNN computes the distance to **all** $n$ training points for each prediction: $O(np)$. This is slow for large datasets.

### KD-Tree

A **binary tree** that recursively partitions the feature space along alternating dimensions.

- **Build time:** $O(n \log n)$
- **Query time:** $O(\log n)$ on average (much faster than brute force!)
- **Limitation:** Performance degrades in high dimensions ($p > 20$). Falls back to brute force.

### Ball Tree

Partitions data into nested **hyperspheres** (balls) instead of hyperrectangles.

- Better than KD-Tree for **moderately high dimensions**
- Still struggles in very high dimensions
- Build time: $O(n \log n)$

```python
from sklearn.neighbors import KNeighborsClassifier
# sklearn auto-selects the best algorithm
knn = KNeighborsClassifier(algorithm='auto')  # Chooses brute, kd_tree, or ball_tree
```

---

## 10.7 KNN: Classification vs Regression

| | **KNN Classification** | **KNN Regression** |
|---|---|---|
| **Prediction** | Majority vote of neighbors' labels | Mean (or weighted mean) of neighbors' values |
| **Output** | Class label | Continuous value |
| **Use case** | Predict category | Predict number |

---

## 10.8 Feature Scaling is MANDATORY

Since KNN uses distances, **features with larger scales dominate the distance calculation.**

```
Without scaling:                With scaling:
Income: $20,000 - $500,000      Income: 0 - 1  (StandardScaler)
Age:    18 - 90                 Age:    0 - 1

Income difference of $1,000     Both features contribute
completely drowns out an         equally to distance
age difference of 10 years!
```

> ⚠️ **Always scale features before KNN.** StandardScaler or MinMaxScaler. No exceptions.

---

## 10.9 KNN: Strengths & Weaknesses

| ✅ Strengths | ❌ Weaknesses |
|---|---|
| Simple, intuitive | Slow prediction ($O(np)$ brute force) |
| No training phase | Stores entire dataset (memory) |
| Non-parametric (no assumptions) | Curse of dimensionality |
| Naturally handles multi-class | Sensitive to irrelevant features |
| Can model complex boundaries | Requires feature scaling |
| Good baseline model | Not interpretable (why this prediction?) |

---

## 10.10 Interview Questions

1. **How does KNN make predictions?** What's different about "lazy learning"?
2. **What happens when $K = 1$? When $K = n$?** Relate to bias-variance.
3. **How do you choose $K$?**
4. **Why is feature scaling mandatory for KNN?**
5. **Explain the curse of dimensionality.** Why does KNN fail in high dimensions?
6. **Compare Euclidean, Manhattan, and Cosine distances.** When would you use each?
7. **What are KD-Trees and Ball Trees?** Why are they needed?
8. **What is weighted KNN?** How does it improve over standard KNN?

---

*← Previous: Module 9 — SVM | Next: Module 11 — Naive Bayes →*
