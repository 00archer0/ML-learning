# Module 10: K-Nearest Neighbors (KNN)

---

> 📝 **KNN is the simplest ML algorithm** — and that's both its strength and weakness. It's the perfect starting point for understanding instance-based learning.

---

## 🗺️ The End-to-End KNN Journey

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ Phase 1: The     │ ──> │ Phase 2: Distance│ ──> │ Phase 3: Choosing│ ──> │ Phase 4: Curse   │
│ Algorithm        │     │ Metrics          │     │ K & Weighting    │     │ of Dimensionality│
└──────────────────┘     └──────────────────┘     └──────────────────┘     └──────────────────┘
```

---

### Phase 1: The Algorithm — "Tell Me Your Neighbors, I'll Tell You Who You Are"

#### 1.1 Lazy Learning — No Training Phase!

| | **Eager Learning** (most algorithms) | **Lazy Learning** (KNN) |
|:---|:---|:---|
| **Training** | Builds a model from data | **No training!** Just stores the data |
| **Prediction** | Uses the stored model | Computes everything at prediction time |
| **Examples** | Linear Regression, SVM, Trees | KNN |

#### 1.2 How KNN Predicts
1. Given a new point, find the $K$ closest training points based on some distance metric.
2. **Classification:** Majority vote of the neighbors' labels.
3. **Regression:** Average of the neighbors' values.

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

> 🗣️ **How to explain in an interview:**
> *"KNN is an instance-based or lazy learning algorithm — it doesn't build a model during training, it just stores the data. At prediction time, it finds the K nearest training points using a distance metric and predicts the majority class (for classification) or the mean value (for regression). Its simplicity makes it a great baseline model."*

---

### Phase 2: Distance Metrics — Defining "Nearest"

The choice of distance metric is **critical** — it defines what "close" means.

#### 2.1 Euclidean Distance ($L_2$) — The Default
$$d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum(x_i - y_i)^2}$$

**In simple terms:** The straight-line "as-the-crow-flies" distance. Same formula as the Pythagorean theorem, extended to many dimensions.

**Best for:** Continuous features on similar scales.

#### 2.2 Manhattan Distance ($L_1$) — The City-Block Distance
$$d(\mathbf{x}, \mathbf{y}) = \sum|x_i - y_i|$$

**In simple terms:** Walk along a grid, like navigating city blocks. 3 blocks East + 4 blocks North = 7 blocks total (vs. Euclidean straight line of 5).

**Best for:** Features on different scales (more robust than Euclidean), or when outliers are present.

#### 2.3 Cosine Similarity — The Angle, Not the Length
$$\text{similarity} = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|}, \quad \text{distance} = 1 - \text{similarity}$$

**In simple terms:** Measures the **angle** between two vectors, ignoring their length. Two documents about the same topic have similar word distributions (small angle) regardless of document length.

**Best for:** Text data (TF-IDF), recommendation systems, high-dimensional sparse data.

#### 2.4 Hamming Distance — Counting Differences
$$d(\mathbf{x}, \mathbf{y}) = \sum \mathbb{1}(x_i \neq y_i)$$

**In simple terms:** Count how many features don't match.

**Best for:** Categorical or binary features.

#### 2.5 Quick Reference: Which Distance to Use

| Data Type | Best Distance |
|:---|:---|
| Continuous, similar scales | Euclidean |
| Continuous, different scales or outliers | Manhattan |
| Sparse, high-dimensional (text) | Cosine |
| Categorical / Binary | Hamming |
| Mixed types | Gower distance |

> 🗣️ **How to explain in an interview:**
> *"The distance metric defines what 'nearest' means in KNN. I use Euclidean distance for continuous features on similar scales, Manhattan distance when features have different scales or there are outliers, Cosine similarity for text and sparse high-dimensional data where the direction matters more than magnitude, and Hamming distance for categorical features."*

---

### Phase 3: Choosing K & Weighted KNN

#### 3.1 The Effect of K — The Only Major Hyperparameter

| K Value | Boundary | Bias-Variance |
|:---|:---|:---|
| **Small K** (e.g., K=1) | Very wiggly, complex | Low bias, high variance → **overfitting** |
| **Large K** (e.g., K=n) | Very smooth (just predicts majority class) | High bias, low variance → **underfitting** |

```
K = 1:                    K = 5:                   K = n:
·╱·╲·╱·╲·╱·             ·───·───·───·              ─────────────
(very wiggly,            (smoother,               (just predicts
 overfitting)             balanced)                majority class)
```

#### 3.2 How to Choose K
1. **Cross-validation:** Try K = 1, 3, 5, 7, ... and pick the best CV score.
2. **Rule of thumb:** $K = \sqrt{n}$ (where $n$ = number of training samples).
3. **Use odd K** for binary classification to avoid ties.
4. **Default:** Start with K = 5.

#### 3.3 Weighted KNN — Closer Neighbors Get Louder Votes
In standard KNN, all K neighbors vote equally. But a neighbor 1 unit away should count more than one 100 units away!

**Distance-weighted voting:** $w_i = \frac{1}{d(\mathbf{x}, \mathbf{x}_i)^2}$

```python
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
```

**Advantage:** Less sensitive to the choice of K. Even with large K, distant neighbors barely matter.

> 🗣️ **How to explain in an interview:**
> *"K is KNN's key hyperparameter controlling the bias-variance tradeoff. Small K creates complex, wiggly boundaries that overfit, while large K creates smooth boundaries that underfit. I select K using cross-validation, typically starting with K=5 or $\sqrt{n}$. I also use distance-weighted voting, which gives closer neighbors more influence and makes the model less sensitive to the exact choice of K."*

---

### Phase 4: The Curse of Dimensionality — KNN's Biggest Weakness

#### 4.1 The Problem
KNN relies on the concept of "nearness." But in high-dimensional spaces, distance **breaks down**.

**What happens as dimensions increase:**
1. **All points become equidistant:** The difference between the nearest and farthest point shrinks to zero. If everything is the same distance, "nearest neighbor" is meaningless.
2. **Data becomes incredibly sparse:** The volume of space grows exponentially. To maintain the same density, you need exponentially more data.

| Dimensions | Samples Needed (rough guide) |
|:---:|:---:|
| 2 | 100 |
| 10 | 10,000 |
| 50 | Millions |
| 100+ | More than most datasets have |

> 🔑 **KNN performs poorly in high dimensions** unless you: (1) reduce dimensions first (PCA), (2) select relevant features, or (3) have a very large dataset.

#### 4.2 Efficient Neighbor Search
Naive KNN computes distance to **all** $n$ training points: $O(np)$. This is slow for large datasets.

| Method | How It Works | Query Time |
|:---|:---|:---:|
| **Brute Force** | Compare to every point | $O(np)$ |
| **KD-Tree** | Binary tree partitioning space along dimensions | $O(\log n)$ average |
| **Ball Tree** | Nested hyperspheres | Better than KD-Tree for moderate dimensions |

> ⚠️ Both KD-Tree and Ball Tree degrade to brute-force in high dimensions (>20 features).

---

### Phase 5: Feature Scaling is MANDATORY

Since KNN uses distances, features with larger scales **completely dominate**:

```
Without scaling:                With scaling:
Income: $20,000 - $500,000      Income: 0 - 1
Age:    18 - 90                 Age:    0 - 1

Income difference of $1,000     Both features contribute
completely drowns out an         equally to distance
age difference of 10 years!
```

> ⚠️ **Always scale features before KNN.** StandardScaler or MinMaxScaler. No exceptions.

---

### Phase 6: Strengths & Weaknesses Summary

| ✅ Strengths | ❌ Weaknesses |
|:---|:---|
| Simple, intuitive, easy to explain | Slow prediction (computes at inference time) |
| No training phase | Stores entire dataset in memory |
| Non-parametric (no assumptions about data) | Curse of dimensionality |
| Naturally handles multi-class | Sensitive to irrelevant features |
| Can model arbitrarily complex boundaries | Requires feature scaling |
| Great baseline model | Not interpretable (why this prediction?) |

---

### Phase 7: High-Yield Interview Prep Questions

#### Q1: How does KNN make predictions? What's "lazy learning"?
> *"KNN is a lazy learner — it doesn't build a model during training, it just stores the data. At prediction time, it finds the K nearest training points using a distance metric and predicts the majority class for classification or the mean value for regression. All computation happens at inference time, making training instant but prediction slow."*

#### Q2: What happens when K=1? When K=n?
> *"K=1 creates the most complex boundary — each prediction matches its single nearest neighbor, resulting in a wiggly boundary that overfits to noise (low bias, high variance). K=n uses all training points, always predicting the majority class — the smoothest possible boundary that ignores all local structure (high bias, low variance)."*

#### Q3: Why is feature scaling mandatory for KNN?
> *"KNN computes distances between data points. If features are on different scales, like income ($20K–$500K) and age (18–90), income dominates the distance calculation simply because its numbers are larger, not because it's more important. Scaling ensures all features contribute equally to distance."*

#### Q4: Explain the curse of dimensionality.
> *"In high dimensions, all points become approximately equidistant, destroying the concept of 'nearness' that KNN relies on. The volume of feature space grows exponentially with dimensions, requiring exponentially more data to maintain the same density. KNN typically fails beyond 20-30 dimensions without dimensionality reduction."*

#### Q5: Compare Euclidean, Manhattan, and Cosine distances.
> *"Euclidean is the straight-line distance, best for continuous features on similar scales. Manhattan sums absolute differences along each axis, more robust to outliers and different scales. Cosine measures the angle between vectors, ignoring magnitude — ideal for text data where document length shouldn't affect similarity."*

#### Q6: What is weighted KNN and why is it better?
> *"Weighted KNN assigns each neighbor a vote weight inversely proportional to its distance. Closer neighbors get louder votes, distant ones get quieter votes. This makes predictions less sensitive to the choice of K because even with a large K, distant neighbors barely influence the result."*

---

*← Previous: Module 9 — SVM | Next: Module 11 — Naive Bayes →*
