# Module 14: Anomaly Detection

---

> 📝 **Why anomaly detection matters:** Fraud detection, network intrusion, manufacturing defects, medical diagnosis — in all these domains, the "interesting" events are **rare**. Anomaly detection is the art of finding needles in haystacks, and it's one of the most practically valuable skills in ML.

---

## 14.1 What Is an Anomaly?

An **anomaly** (also called an **outlier**) is a data point that **deviates significantly** from the expected pattern.

> 🔑 **Key insight:** Anomalies are not always "bad." A spike in website traffic could be an attack (bad) or a viral marketing success (good). Context matters.

### 14.1.1 Types of Anomalies

| Type | Definition | Example |
|------|-----------|---------|
| **Point Anomaly** | A single data point is abnormal compared to the rest | A transaction of $50,000 when the average is $200 |
| **Contextual Anomaly** | A point is abnormal **in a specific context**, but normal otherwise | A temperature of 35°C is normal in summer, anomalous in winter |
| **Collective Anomaly** | A **group** of data points is anomalous together, even if individual points are normal | A series of small $1 transactions in rapid succession (credit card testing fraud) |

**Visual intuition:**

```
Point Anomaly:                  Contextual Anomaly:           Collective Anomaly:
                                  
  ·                               Temp                          Network Traffic
  · · ·  ·                        │    · ·                       │    ___
 · ·· · · ·                       │ · ·   · ·                    │   |   |___
· · ·· · · · ·              ★     │·         · ·     ★           │___|       |___
 · · · · · ·                      │           · · ·              │               |
  · ·  · ·                        └──────────────── Month        └──────────────── Time
                                   Jan  Jul  Jan                      ↑↑↑↑↑↑
  ★ = point anomaly               ★ = 35°C in January              Collective anomaly
                                  (contextual anomaly)             (normal individually)
```

---

## 14.2 Anomaly Detection vs. Classification

Why not just use a classifier?

| Challenge | Explanation |
|-----------|-------------|
| **Extreme class imbalance** | Anomalies are often <1% of data. A classifier saying "always normal" gets 99%+ accuracy. |
| **Lack of labeled anomalies** | You may have millions of normal samples but only a handful of known anomalies |
| **Novel anomalies** | You need to detect anomaly types **never seen before** |
| **Evolving patterns** | What's "normal" changes over time (concept drift) |

> 🔑 **Rule of thumb:** If you have plenty of labeled anomalies, use a classifier (with imbalanced techniques from Module 7). If anomalies are rare/unlabeled/unknown, use anomaly detection.

---

## 14.3 Statistical Methods

These are the simplest anomaly detection approaches — compute a statistic, set a threshold.

### 14.3.1 Z-Score Method

The Z-score measures how many **standard deviations** a point is from the mean:

$$z_i = \frac{x_i - \mu}{\sigma}$$

**Decision rule:** If $|z_i| > 3$, flag as anomaly (the "3-sigma rule").

**Step-by-step example:**

```
Data: [10, 12, 11, 13, 10, 12, 11, 200]

Step 1: Compute mean: μ = (10+12+11+13+10+12+11+200)/8 = 34.875
Step 2: Compute std: σ = 63.87 (approx)
Step 3: Z-scores:
  z(10)  = (10 - 34.875) / 63.87  = -0.39  → Normal
  z(12)  = (12 - 34.875) / 63.87  = -0.36  → Normal
  z(200) = (200 - 34.875) / 63.87 =  2.58  → Hmm, close to threshold

Problem: The outlier (200) inflates μ and σ, making itself look less extreme!
```

> ⚠️ **Z-score assumes Gaussian distribution.** It's also **not robust** — the outlier itself distorts the mean and standard deviation.

### 14.3.2 Modified Z-Score (MAD-based)

Uses the **Median Absolute Deviation (MAD)** instead of mean and standard deviation:

$$M_i = \frac{0.6745 \cdot (x_i - \text{median})}{\text{MAD}}$$

Where: $\text{MAD} = \text{median}(|x_i - \text{median}(x)|)$

The constant 0.6745 makes MAD consistent with standard deviation for normal distributions.

**Decision rule:** If $|M_i| > 3.5$, flag as anomaly.

**Step-by-step with the same data:**

```
Data: [10, 12, 11, 13, 10, 12, 11, 200]

Step 1: Median = 11.5
Step 2: |x - median| = [1.5, 0.5, 0.5, 1.5, 1.5, 0.5, 0.5, 188.5]
Step 3: MAD = median of deviations = 0.5 + (1.5-0.5)/2 = 1.0
Step 4: Modified Z-scores:
  M(10)  = 0.6745 × (10 - 11.5) / 1.0  = -1.01  → Normal
  M(200) = 0.6745 × (200 - 11.5) / 1.0  = 127.1  → ANOMALY! ✅
```

> 🔑 **MAD is robust.** The outlier doesn't contaminate the median. This is why Modified Z-score is preferred over standard Z-score.

### 14.3.3 Grubbs' Test

A **formal hypothesis test** for a single outlier in a univariate dataset.

**Hypotheses:**
- $H_0$: There are no outliers
- $H_1$: There is exactly one outlier

**Test statistic:**

$$G = \frac{\max_i |x_i - \bar{x}|}{s}$$

Compare $G$ to a critical value from the Grubbs table (depends on sample size and significance level).

**Limitation:** Tests for only **one** outlier at a time. For multiple outliers, you need to apply it iteratively (masking effect can hide additional outliers).

### 14.3.4 IQR Method

Uses the **Interquartile Range** — the range between the 25th and 75th percentiles:

$$\text{IQR} = Q_3 - Q_1$$

**Anomaly bounds:**
- Lower bound: $Q_1 - 1.5 \times \text{IQR}$
- Upper bound: $Q_3 + 1.5 \times \text{IQR}$

Any point outside these bounds is an anomaly.

```
                IQR
         ┌──────────────┐
    ─────┤     ┃        ├─────
         │     ┃        │
    ─────┤     ┃        ├─────
         └──────────────┘
   ↑     Q1    Q2       Q3    ↑
   Lower                     Upper
   Fence                     Fence

   Q1 - 1.5×IQR              Q3 + 1.5×IQR

   Points beyond the fences = Anomalies
```

> ⚠️ **Use 3.0 × IQR** instead of 1.5 for "extreme outliers" (far outliers).

### 14.3.5 When to Use Statistical Methods

| Method | Best For | Limitation |
|--------|----------|-----------|
| Z-Score | Quick check, Gaussian data | Sensitive to outliers themselves |
| Modified Z-Score | Robust single-variable check | Univariate only |
| Grubbs' Test | Formal test, single outlier | One outlier at a time |
| IQR | Non-parametric, any distribution | Univariate, fixed threshold |

> ⚠️ **All statistical methods are univariate.** They check each feature independently. Real anomalies are often only visible when you consider **multiple features together** (e.g., a normal salary + a normal age, but together they're anomalous: $500K salary for a 22-year-old).

---

## 14.4 Proximity-Based Methods

These methods detect anomalies by looking at how **far away** a point is from its neighbors.

### 14.4.1 KNN-Based Anomaly Detection

**Idea:** Anomalies are far from their neighbors.

**Algorithm:**
1. For each point, find its $k$ nearest neighbors
2. Compute the anomaly score as the **distance to the $k$-th nearest neighbor** (or the average distance to all $k$ neighbors)
3. Points with the largest distances = anomalies

```
Normal point:                    Anomaly:
     · ·                              ★
    · · ·                              
     · ·                              · ·
   Small distance to                 · · ·
   k-th neighbor                      · ·
                                    
                                  Large distance to
                                  k-th neighbor
```

**Choosing $k$:**
- Small $k$ (e.g., 1-5): Sensitive to local structure, but noisy
- Large $k$ (e.g., 20-50): Smoother scores, but may miss local anomalies
- Common: $k = 10$ to $20$

**Limitation:** Assumes anomalies are **globally far** from all data. Fails when the dataset has regions of varying density.

### 14.4.2 Local Outlier Factor (LOF)

**The problem with KNN:** In a dataset with dense and sparse regions, a point in a sparse region might have large KNN distances but still be "normal" for that region.

**LOF's solution:** Compare each point's density to **its neighbors' density**. An anomaly is a point that is in a **locally less dense** region than its neighbors.

**Step-by-step:**

**Step 1: Compute $k$-distance** — distance to the $k$-th nearest neighbor

**Step 2: Compute reachability distance** between points $A$ and $B$:
$$\text{reachability-distance}_k(A, B) = \max(k\text{-distance}(B), \; d(A, B))$$

This smooths out very small distances (prevents instability).

**Step 3: Compute Local Reachability Density (LRD):**
$$\text{LRD}_k(A) = \frac{1}{\frac{1}{|N_k(A)|}\sum_{B \in N_k(A)} \text{reachability-distance}_k(A, B)}$$

This is the inverse of the average reachability distance to $A$'s neighbors. Higher LRD = denser region.

**Step 4: Compute LOF:**
$$\text{LOF}_k(A) = \frac{1}{|N_k(A)|}\sum_{B \in N_k(A)} \frac{\text{LRD}_k(B)}{\text{LRD}_k(A)}$$

**Interpretation:**
| LOF Score | Meaning |
|:---------:|---------|
| $\approx 1$ | Point has **similar density** to its neighbors → **Normal** |
| $\gg 1$ | Point is in a **much less dense** region than its neighbors → **Anomaly** |
| $< 1$ | Point is denser than its neighbors (unlikely to be an anomaly) |

```python
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
labels = lof.fit_predict(X)  # -1 = anomaly, 1 = normal
scores = lof.negative_outlier_factor_  # More negative = more anomalous
```

> 🔑 **LOF is density-aware.** It can detect anomalies in datasets with clusters of different densities — something KNN alone cannot do.

---

## 14.5 Model-Based Methods

These methods **learn** what "normal" looks like and flag deviations.

### 14.5.1 Isolation Forest

**Core intuition:** Anomalies are **easier to isolate** than normal points.

Think of it this way: if you randomly draw lines to split data points, an anomaly (which is far from everything else) will be isolated in **fewer splits** than a normal point (which is surrounded by others).

**Algorithm:**

**Step 1: Build Isolation Trees (iTrees)**
```
For each tree:
  1. Take a random subsample of the data
  2. Pick a random feature
  3. Pick a random split point between the min and max of that feature
  4. Split the data recursively
  5. Stop when: point is isolated (alone in a node) or max depth reached
```

**Step 2: Compute Anomaly Score**

For each point, the **path length** $h(x)$ is the number of splits needed to isolate it.

$$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$

Where:
- $E[h(x)]$ = average path length across all trees
- $c(n)$ = average path length in a Binary Search Tree (normalization)

| Anomaly Score | Interpretation |
|:---:|---|
| $\approx 1$ | Short path → **Anomaly** (easily isolated) |
| $\approx 0.5$ | Average path → **Normal** |
| $\ll 0.5$ | Long path → Very normal (dense cluster) |

**Why Isolation Forest is powerful:**

```
Normal points:               Anomaly:
  ● ● ● ● ● ●                    ★
  ● ● ● ● ● ●
  ● ● ● ● ● ●               Isolated in 2 splits!
  ● ● ● ● ● ●
                             Normal points take ~8 splits
  Need many splits to 
  isolate any single point
```

```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(
    n_estimators=100,       # Number of trees
    contamination=0.05,     # Expected fraction of anomalies
    max_samples='auto',     # Subsample size (default: 256)
    random_state=42
)
labels = iso.fit_predict(X)  # -1 = anomaly, 1 = normal
scores = iso.decision_function(X)  # Lower = more anomalous
```

**Key hyperparameters:**

| Parameter | What it controls | Guidance |
|-----------|-----------------|----------|
| `n_estimators` | Number of trees | 100-300, more is generally better |
| `contamination` | Expected anomaly fraction | Estimate from domain knowledge |
| `max_samples` | Subsample size per tree | 256 (default) works well; increase for complex data |
| `max_features` | Features per tree | 1.0 (all features) is typical |

**Advantages of Isolation Forest:**

| ✅ Advantage | Explanation |
|---|---|
| **Fast** | $O(n \log n)$ — much faster than LOF/KNN-based |
| **Scales well** | Subsampling makes it efficient for large datasets |
| **No distance computation** | Doesn't suffer from curse of dimensionality as badly |
| **Handles high dimensions** | Works well even with many features |
| **Few assumptions** | No distributional assumptions |

### 14.5.2 One-Class SVM

**Idea:** Learn a boundary around "normal" data. Points outside the boundary are anomalies.

**How it works:**
1. Map data to a high-dimensional space using a kernel (typically RBF)
2. Find the **smallest hypersphere** that contains most of the normal data
3. New points outside the sphere = anomalies

**Mathematical formulation:**

Maximize the margin between the origin and the data in the feature space:

$$\min_{\mathbf{w}, \rho, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + \frac{1}{\nu n}\sum_i \xi_i - \rho$$

Subject to: $\mathbf{w} \cdot \phi(\mathbf{x}_i) \geq \rho - \xi_i$ and $\xi_i \geq 0$

Where $\nu$ controls the fraction of support vectors (and approximately the fraction of anomalies).

```python
from sklearn.svm import OneClassSVM

ocsvm = OneClassSVM(
    kernel='rbf',
    gamma='scale',    # Kernel width
    nu=0.05           # Upper bound on anomaly fraction
)
ocsvm.fit(X_train_normal)  # Train on NORMAL data only!
labels = ocsvm.predict(X_test)  # -1 = anomaly, 1 = normal
```

**When to use One-Class SVM:**

| ✅ Good for | ❌ Not good for |
|---|---|
| Clean normal training data available | Large datasets (slow: $O(n^2)$ to $O(n^3)$) |
| Well-defined "normal" boundary | Very high-dimensional data |
| Moderate dataset size | When normal data is noisy/contaminated |

### 14.5.3 Autoencoders (for Anomaly Detection)

**Idea:** Train a neural network to **compress and reconstruct** normal data. Anomalies will have **high reconstruction error** because the network has never seen similar patterns.

**Architecture:**
```
Input → [Encoder] → Bottleneck (compressed representation) → [Decoder] → Output
  x                        z (latent space)                        x̂

  Normal:  x ≈ x̂  (low reconstruction error)
  Anomaly: x ≠ x̂  (high reconstruction error — never learned this pattern)
```

**Anomaly score:** Reconstruction error per sample:

$$\text{score}(x) = \|x - \hat{x}\|^2$$

Set a threshold (e.g., 95th percentile of reconstruction errors on normal training data).

**When to use:**
- Very high-dimensional data (images, sequences)
- Complex normal patterns that simpler methods can't capture
- Large amounts of normal data available for training

### 14.5.4 Gaussian Mixture Models (GMM)

**Idea:** Fit a GMM to normal data (from Module 12). Points with **low probability** under the model are anomalies.

**Anomaly score:** Negative log-likelihood:

$$\text{score}(x) = -\log P(x) = -\log \left[\sum_{k=1}^{K} \pi_k \mathcal{N}(x | \mu_k, \Sigma_k)\right]$$

High score (low probability) → anomaly.

```python
from sklearn.mixture import GaussianMixture

gmm = GaussianMixture(n_components=3, covariance_type='full')
gmm.fit(X_train_normal)
log_likelihoods = gmm.score_samples(X_test)
anomalies = log_likelihoods < threshold  # Low probability = anomaly
```

**Advantage:** Provides a principled **probability** rather than just a score. You can say "this point has a 0.001% chance of being normal."

---

## 14.6 Comparison of Anomaly Detection Methods

| Method | Type | Handles High Dims | Scalability | Key Parameter | Assumes |
|--------|------|:-:|---|---|---|
| **Z-Score / IQR** | Statistical | ❌ Univariate | $O(n)$ | Threshold | Distribution |
| **Modified Z-Score** | Statistical | ❌ Univariate | $O(n)$ | Threshold | None (robust) |
| **KNN-based** | Proximity | ⚠️ Struggles | $O(n^2)$ | $k$ | Global density |
| **LOF** | Proximity | ⚠️ Struggles | $O(n^2)$ | $k$, contamination | Local density |
| **Isolation Forest** | Model-based | ✅ Good | $O(n \log n)$ | contamination | None |
| **One-Class SVM** | Model-based | ⚠️ Moderate | $O(n^2)$–$O(n^3)$ | $\nu$, $\gamma$ | Normal boundary |
| **Autoencoder** | Model-based | ✅ Excellent | $O(n)$ | Architecture, threshold | Learned patterns |
| **GMM** | Model-based | ⚠️ Moderate | $O(nK)$ | $K$, threshold | Gaussian mixture |

> 🔑 **Default choice:** Start with **Isolation Forest** — it's fast, scales well, makes few assumptions, and works across many domains. Use **LOF** when you suspect varying densities. Use **autoencoders** for very complex, high-dimensional data.

---

## 14.7 Evaluation of Anomaly Detection

Evaluating anomaly detectors is tricky because anomalies are rare and labels are often incomplete.

### 14.7.1 When Labels Are Available

Use the same classification metrics from Module 7, but with care:

| Metric | How to Use |
|--------|-----------|
| **Precision@$k$** | Of the top $k$ flagged anomalies, how many are true? |
| **Recall@$k$** | Of all true anomalies, how many are in the top $k$? |
| **ROC AUC** | Ranking quality — does the detector rank anomalies higher than normals? |
| **PR AUC** | Preferred for imbalanced data (most anomaly datasets) |
| **F1 at optimal threshold** | Best balance of precision and recall |

> ⚠️ **Never use accuracy** for anomaly detection. With 1% anomaly rate, always predicting "normal" gives 99% accuracy.

### 14.7.2 When Labels Are NOT Available

| Approach | How |
|----------|-----|
| **Visual inspection** | Plot data in 2D (PCA/t-SNE), color by anomaly score. Do flagged points look "different"? |
| **Domain expert review** | Have an expert manually check the top-$k$ flagged anomalies |
| **Silhouette-like analysis** | How well-separated are the detected anomalies from normal data? |
| **Stability analysis** | Run with different hyperparameters. Do the same points keep getting flagged? |

---

## 14.8 Practical Workflow for Anomaly Detection

**Step-by-step pipeline:**

```
1. UNDERSTAND THE DOMAIN
   └─ What constitutes an "anomaly" in this context?
   └─ What's the expected anomaly rate?
   └─ Are there any labeled anomalies available?

2. EXPLORATORY ANALYSIS
   └─ Visualize distributions, look for obvious outliers
   └─ Check feature scales, correlations

3. PREPROCESS
   └─ Scale features (critical for distance-based methods)
   └─ Handle missing values
   └─ Engineer features if needed

4. CHOOSE METHOD(S)
   └─ Start simple (IQR, Z-score for univariate)
   └─ Try Isolation Forest (general purpose)
   └─ Try LOF (if varying densities suspected)
   └─ Combine multiple methods (ensemble approach)

5. SET THRESHOLD
   └─ If labels: optimize F1 or business cost
   └─ If no labels: use domain knowledge or contamination estimate

6. EVALUATE
   └─ Labeled: PR AUC, Precision@k
   └─ Unlabeled: expert review, visual inspection

7. DEPLOY & MONITOR
   └─ Monitor for concept drift (what's "normal" changes!)
   └─ Regularly retrain/recalibrate thresholds
```

---

## 14.9 Interview Questions

1. **What are the three types of anomalies?** Give an example of each.
2. **Why not just use a classifier for anomaly detection?**
3. **Explain the difference between Z-Score and Modified Z-Score.** Why is MAD more robust?
4. **How does LOF work?** What does an LOF score of 1 mean? What about >> 1?
5. **Explain Isolation Forest.** Why do anomalies have shorter path lengths?
6. **How would you set the contamination parameter** if you don't know the anomaly rate?
7. **Compare Isolation Forest, LOF, and One-Class SVM.** When would you use each?
8. **How do you evaluate an anomaly detector** when you have no labels?
9. **What is the difference between KNN-based and LOF-based anomaly detection?**
10. **Design an anomaly detection system** for credit card fraud detection. Walk through each step.

---

*← Previous: Module 13 — Dimensionality Reduction | Next: Module 15 — Recommendation Systems →*
