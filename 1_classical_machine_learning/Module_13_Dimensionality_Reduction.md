# Module 13: Dimensionality Reduction

---

> 📝 **Why reduce dimensions?** Real-world datasets often have hundreds or thousands of features. Many are redundant, noisy, or irrelevant. Dimensionality reduction makes data **easier to visualize, faster to process, and often improves model performance** by removing noise.

---

## 13.1 Principal Component Analysis (PCA)

### 13.1.1 Motivation

- **Curse of Dimensionality:** More features → need exponentially more data → models degrade
- **Noise Reduction:** Many features contain noise. PCA captures the signal, discards the noise.
- **Visualization:** Can't plot 50-dimensional data. PCA reduces to 2D or 3D for visualization.
- **Speed:** Fewer features → faster training

### 13.1.2 The Core Idea

PCA finds new axes (called **principal components**) that capture the **maximum variance** in the data. The first component captures the most variance, the second captures the next most (perpendicular to the first), and so on.

```
Original features:              After PCA:
y │  · · ·                      PC2 │   ·
  │ ·  · ··                         │  · ·
  │· · · · ·                        │·· ·  ·
  │ · ·  ·· · ·                     │ ·  · · ·
  │  · · · ·                        │  · · ·
  └──────────── x                   └──────────── PC1
  (correlated features)             (uncorrelated components)
```

### 13.1.3 Mathematical Foundation: Eigendecomposition of Covariance Matrix

**Step-by-step algorithm:**

**Step 1: Standardize the data** (mean = 0, std = 1)
$$\mathbf{X}_{scaled} = \frac{\mathbf{X} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$$

> ⚠️ **PCA is sensitive to scale.** A feature with range [0, 1000000] will dominate one with range [0, 1]. Always standardize first.

**Step 2: Compute the covariance matrix**
$$\boldsymbol{\Sigma} = \frac{1}{n-1}\mathbf{X}^T\mathbf{X}$$

**Step 3: Compute eigenvalues and eigenvectors of $\boldsymbol{\Sigma}$**
$$\boldsymbol{\Sigma}\mathbf{v}_k = \lambda_k\mathbf{v}_k$$

- Eigenvectors ($\mathbf{v}_k$) = directions of principal components
- Eigenvalues ($\lambda_k$) = amount of variance captured by each component

**Step 4: Sort by eigenvalues (descending) and select top $k$**

**Step 5: Transform the data**
$$\mathbf{Z} = \mathbf{X} \mathbf{V}_k$$

Where $\mathbf{V}_k$ is the matrix of the top $k$ eigenvectors.

### 13.1.4 Explained Variance Ratio & Scree Plot

Each principal component explains a fraction of the total variance:

$$\text{Explained Variance Ratio}_k = \frac{\lambda_k}{\sum_{i=1}^{p}\lambda_i}$$

**Scree Plot:** Plot explained variance ratio vs. component number. Look for the "elbow":

```
Explained Var
  0.4 │█
      │█
  0.3 │█ █
      │█ █
  0.2 │█ █ █
      │█ █ █
  0.1 │█ █ █ █ ← Elbow (keep 3 components)
      │█ █ █ █ █ █ █ █
  0.0 └────────────────
       1  2  3  4  5  6  7  8  Component
```

**Common choice:** Keep enough components to explain **95%** (or 90%) of the total variance:

```python
from sklearn.decomposition import PCA
pca = PCA(n_components=0.95)  # Keep 95% of variance
X_reduced = pca.fit_transform(X_scaled)
print(f"Reduced to {pca.n_components_} components")
```

### 13.1.5 PCA Assumptions & Limitations

| Assumption/Limitation | Explanation |
|----------------------|-------------|
| **Linear relationships only** | PCA finds linear combinations. Non-linear patterns are missed. |
| **Requires centered/scaled data** | Must standardize first |
| **Components are hard to interpret** | PC1 = 0.4×feature1 + 0.3×feature2 - 0.5×feature3... What does that mean? |
| **Variance ≠ Importance** | The highest-variance direction might be noise, not signal |
| **Sensitive to outliers** | Outliers can dominate variance → distort components |

### 13.1.6 Kernel PCA

For **non-linear** dimensionality reduction, apply the kernel trick to PCA:

$$K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i) \cdot \phi(\mathbf{x}_j)$$

Uses the same kernels as SVM (RBF, polynomial). Can capture non-linear structure.

### 13.1.7 Incremental PCA

For datasets **too large to fit in memory**. Processes data in mini-batches:

```python
from sklearn.decomposition import IncrementalPCA
ipca = IncrementalPCA(n_components=50, batch_size=200)
```

---

## 13.2 t-SNE (t-Distributed Stochastic Neighbor Embedding)

### 13.2.1 What It Does

t-SNE is a **non-linear** dimensionality reduction technique designed for **visualization** (reducing to 2D or 3D).

### 13.2.2 How It Works (Intuition)

1. In the **high-dimensional space:** Compute the probability that two points are "neighbors" (using Gaussian distributions centered on each point)
2. In the **low-dimensional space:** Compute similar probabilities (using t-distributions)
3. **Minimize** the difference between these two probability distributions (KL divergence)

The result: points that are close in high dimensions remain close in the low-dimensional plot.

### 13.2.3 Perplexity Parameter

Controls the balance between local and global structure:

| Perplexity | Behavior |
|:---:|:---|
| Low (5-10) | Focuses on very local structure → small tight clusters |
| Medium (30-50) | **Default range.** Balances local and global |
| High (100+) | More global structure → clusters may merge |

> ⚠️ **The shape and size of t-SNE clusters are NOT meaningful!** t-SNE distorts distances. Only the **relative positions** (which points are neighbors) are meaningful.

### 13.2.4 Limitations

| Limitation | Explanation |
|-----------|-------------|
| **Non-deterministic** | Different runs give different results (random initialization) |
| **Doesn't preserve global distances** | Relative cluster positions may not be meaningful |
| **Can't transform new data** | No `transform()` method — only `fit_transform()` |
| **Slow** | $O(n^2)$ — impractical for very large datasets |
| **Only for visualization** | Don't use t-SNE features as input to a classifier |

---

## 13.3 UMAP (Uniform Manifold Approximation and Projection)

### 13.3.1 How It Compares to t-SNE

UMAP is the **modern alternative to t-SNE**:

| | **t-SNE** | **UMAP** |
|---|---|---|
| **Speed** | Slow ($O(n^2)$) | **Much faster** |
| **Global structure** | Poorly preserved | **Better preserved** |
| **Scalability** | < 10K points | Works with millions |
| **New data** | Can't transform new points | **Can transform new data** |
| **Use as preprocessing** | ❌ Not recommended | ✅ Can use as features for ML |
| **Deterministic** | No | Mostly (with random_state) |

> 🔑 **Prefer UMAP over t-SNE** for most visualization and dimensionality reduction tasks.

---

## 13.4 LDA — As Dimensionality Reduction (Recap)

LDA (from Module 5) can also be used for dimensionality reduction:

- **Supervised:** Uses class labels to find projections that maximize class separation
- **Max dimensions:** $K - 1$ (where $K$ = number of classes)
- **Advantage over PCA:** PCA maximizes variance (unsupervised); LDA maximizes class discrimination (supervised)

---

## 13.5 Feature Selection vs. Feature Extraction

| | **Feature Selection** | **Feature Extraction** |
|---|---|---|
| **What** | Choose a subset of original features | Create new features (combinations) |
| **Methods** | Lasso, RFE, Mutual Information | PCA, LDA, t-SNE, UMAP, Autoencoders |
| **Interpretability** | ✅ High | ❌ Low |
| **Information loss** | Features are dropped entirely | Information is compressed |
| **When to use** | Need interpretability | High dimensionality, visualization |

---

## 13.6 Interview Questions

1. **What is PCA?** Walk through the algorithm step by step.
2. **Why must you standardize data before PCA?**
3. **How do you choose the number of principal components?**
4. **What is explained variance ratio?** How do you read a scree plot?
5. **What are the limitations of PCA?**
6. **What is Kernel PCA?** When would you use it?
7. **What is t-SNE?** What does the perplexity parameter control?
8. **Why can't you use t-SNE cluster sizes/distances for inference?**
9. **Compare PCA, t-SNE, and UMAP.**
10. **Compare PCA (unsupervised) and LDA (supervised)** for dimensionality reduction.

---

*← Previous: Module 12 — Clustering | Next: Module 14 — Anomaly Detection →*
