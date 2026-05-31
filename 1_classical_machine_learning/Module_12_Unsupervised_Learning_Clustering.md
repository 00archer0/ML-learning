# Module 12: Unsupervised Learning — Clustering

---

> 📝 **Why clustering matters:** In the real world, most data is **unlabeled**. Clustering helps discover hidden structure — customer segments, anomaly groups, data organization — without any human labels.

---

## 12.1 K-Means Clustering

### 12.1.1 The Algorithm

K-Means is the most popular clustering algorithm. Simple, fast, and intuitive.

**Algorithm:**
```
1. Choose K (number of clusters)
2. Initialize K centroids (randomly or via K-Means++)
3. REPEAT until convergence:
   a. ASSIGN: Each point → nearest centroid
   b. UPDATE: Each centroid → mean of assigned points
4. STOP when assignments no longer change
```

**Step-by-step visual:**
```
Step 1: Random centroids      Step 2: Assign points
   ×₁        ×₂                ●●●|    ○○○
   ·  ·  ·    · ·              ●●●|  ○ ○○○
  · ·  ·  · ·  ·              ● ● |○ ○  ○
  ·    ·    ·  ·               ● ● |  ○  ○

Step 3: Update centroids      Step 4: Re-assign
   ●●●    ×₁  ○○○            (repeat until stable)
   ●●●   ○ ○○○
   ● ●  ×₂ ○  ○
   ● ●    ○  ○
```

### 12.1.2 Objective: Minimize Within-Cluster Sum of Squares (WCSS)

$$\text{WCSS} = \sum_{k=1}^{K}\sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$

Also called **inertia** in sklearn. Lower = tighter clusters = better.

**Properties:**
- WCSS always decreases with each iteration (guaranteed)
- Algorithm always converges (but may converge to a **local minimum**, not global)
- The objective is **non-convex** → different initializations can give different results

### 12.1.3 Initialization

#### Random Initialization
Pick $K$ random data points as initial centroids.

**Problem:** Bad initialization → bad final clusters. Results vary between runs.

#### K-Means++ (Smart Initialization)

The **default in sklearn** and much better than random:

1. Choose the first centroid randomly from the data
2. For each subsequent centroid:
   - Compute the distance from each point to its nearest existing centroid
   - Choose the next centroid with probability proportional to $d^2$ (far points are more likely)
3. Repeat until $K$ centroids are chosen

**Why it works:** Spreads out initial centroids → much closer to the true cluster centers → faster convergence, better results.

#### Multiple Restarts
Run K-Means multiple times with different initializations, keep the result with the **lowest WCSS**.

```python
kmeans = KMeans(n_clusters=5, n_init=10, init='k-means++')  # 10 restarts, default
```

### 12.1.4 Choosing $K$

#### Elbow Method

Plot WCSS vs. $K$. Look for an "elbow" — where adding more clusters stops significantly reducing WCSS:

```
WCSS │\
     │ \
     │  \
     │   \__ ← Elbow at K=3
     │      \____
     │           \______
     └────────────────── K
      1  2  3  4  5  6
```

**Problem:** The elbow is often subjective and hard to identify.

#### Silhouette Score

For each point, measure how well it fits its own cluster vs. the nearest other cluster:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Where:
- $a(i)$ = mean distance to other points in the **same cluster** (cohesion)
- $b(i)$ = mean distance to points in the **nearest other cluster** (separation)

| $s(i)$ | Interpretation |
|:---:|:---|
| $\approx +1$ | Point is well-matched to its cluster, far from others ✅ |
| $\approx 0$ | Point is on the boundary between clusters |
| $\approx -1$ | Point is likely in the wrong cluster ❌ |

**Average silhouette score** across all points gives an overall clustering quality measure. Choose $K$ with the **highest average silhouette score**.

#### Gap Statistic

Compares the WCSS of your clustering to the WCSS of a **random uniform distribution** (no clusters). The optimal $K$ is where the gap is largest.

#### Domain Knowledge

Sometimes the best approach is to use **business context** to decide $K$ (e.g., "we want to create 5 customer segments for our marketing team").

### 12.1.5 Limitations of K-Means

| Limitation | Explanation |
|-----------|-------------|
| **Assumes spherical clusters** | Can't find elongated, irregular, or ring-shaped clusters |
| **Assumes equal-size clusters** | Tends to create clusters of similar size |
| **Sensitive to outliers** | A single outlier can pull a centroid far away |
| **Sensitive to initialization** | Different starts → different results (mitigated by K-Means++) |
| **Must specify $K$** | The number of clusters must be chosen in advance |
| **Only convex clusters** | Cannot discover non-convex shapes |

### 12.1.6 K-Medoids (PAM)

K-Medoids uses **actual data points (medoids)** as cluster centers instead of means.

**Advantage:** More robust to outliers (medoid < mean sensitivity to extremes).
**Disadvantage:** Slower than K-Means ($O(n^2 k)$ per iteration).

---

## 12.2 Hierarchical Clustering

### 12.2.1 Agglomerative (Bottom-Up)

**Algorithm:**
1. Start: each point is its own cluster ($n$ clusters)
2. Find the two closest clusters
3. Merge them into one cluster
4. Repeat steps 2-3 until all points are in one cluster

**Result:** A tree structure (**dendrogram**) showing the entire merging history.

### 12.2.2 Divisive (Top-Down)

**Algorithm:** Start with all points in one cluster, recursively split. Less common in practice.

### 12.2.3 Linkage Criteria

How do you measure distance between **clusters** (not just points)?

| Linkage | Distance between clusters $A$ and $B$ | Properties |
|---------|---------------------------------------|------------|
| **Single** | $\min_{a \in A, b \in B} d(a, b)$ (closest pair) | Can find elongated clusters, but chaining problem |
| **Complete** | $\max_{a \in A, b \in B} d(a, b)$ (farthest pair) | Compact, spherical clusters |
| **Average** | $\frac{1}{|A||B|}\sum_{a,b} d(a, b)$ (average of all pairs) | Balanced approach |
| **Ward's** | Minimize increase in total WCSS after merge | Most similar to K-Means. Usually the best default. |

### 12.2.4 Dendrograms

A **dendrogram** visualizes the merge history. The height of each merge represents the distance between the merged clusters.

```
Height (distance)
  │
  │          ┌───────┐
  │      ┌───┤       │
  │  ┌───┤   │   ┌───┤
  │  │   │   │   │   │
  └──┴───┴───┴───┴───┘
     A   B   C   D   E
```

**To get $K$ clusters:** Cut the dendrogram horizontally at an appropriate height. The number of vertical lines cut = number of clusters.

**How to choose where to cut:** Look for the **largest vertical gap** (biggest jump in merge distance) — this suggests a natural clustering structure.

### 12.2.5 Advantages of Hierarchical Clustering

| ✅ Advantage | Explanation |
|---|---|
| **No need to specify $K$** | The dendrogram shows all possible clusterings |
| **Produces a hierarchy** | Can examine clustering at multiple levels of granularity |
| **Deterministic** | No random initialization (unlike K-Means) |
| **Flexible linkage** | Different linkage criteria for different cluster shapes |

**Disadvantage:** $O(n^2)$ memory and $O(n^3)$ time → not suitable for large datasets.

---

## 12.3 DBSCAN (Density-Based Spatial Clustering)

### 12.3.1 The Idea

Unlike K-Means (distance to centers) and Hierarchical (distance between clusters), DBSCAN finds clusters as **dense regions** separated by **sparse regions**.

### 12.3.2 Key Concepts

**Parameters:**
- $\epsilon$ (eps): Radius of the neighborhood around each point
- $\text{minPts}$: Minimum number of points within $\epsilon$ radius to form a dense region

**Point classifications:**

| Type | Condition | Role |
|------|-----------|------|
| **Core Point** | Has $\geq \text{minPts}$ neighbors within $\epsilon$ | Heart of a cluster |
| **Border Point** | Has < minPts neighbors but is within $\epsilon$ of a core point | Edge of a cluster |
| **Noise Point** | Neither core nor border | **Outlier** |

```
          ● ● ●              ● = Core points (≥ minPts neighbors)
         ● ● ● ●             ○ = Border points
        ● ● ● ● ○            × = Noise points (outliers)
         ● ● ●
              ○

    ×                    × = outliers!

                ● ● ●
               ● ● ● ●
                ● ●
```

### 12.3.3 The Algorithm

```
1. For each point, count neighbors within ε
2. Label as core, border, or noise
3. For each unvisited core point:
   a. Create a new cluster
   b. Add all density-reachable points (recursively expand through connected core points)
4. Assign border points to the nearest core point's cluster
5. Noise points remain unassigned
```

### 12.3.4 Choosing $\epsilon$ and minPts

**minPts:** Rule of thumb: $\text{minPts} \geq d + 1$ where $d$ is the number of dimensions. Common default: $\text{minPts} = 5$.

**$\epsilon$:** Use the **k-distance plot**:
1. For each point, compute its distance to its $k$-th nearest neighbor (where $k$ = minPts)
2. Sort these distances in ascending order and plot
3. Look for the "elbow" — the point where the curve bends sharply. Use this distance as $\epsilon$.

### 12.3.5 Advantages & Limitations

| ✅ Advantages | ❌ Limitations |
|---|---|
| **Finds arbitrary-shaped clusters** | Sensitive to $\epsilon$ and minPts |
| **Detects outliers/noise automatically** | Struggles with **varying densities** |
| **No need to specify $K$** | Not great for high-dimensional data |
| **Robust to outliers** | Can't handle clusters that touch/overlap |

---

## 12.4 Gaussian Mixture Models (GMM)

### 12.4.1 Soft Clustering

Unlike K-Means (which assigns each point to **exactly one** cluster — hard assignment), GMM assigns each point a **probability** of belonging to each cluster — **soft assignment**.

$$P(\text{point } i \in \text{cluster } k) = 0.7 \text{ (cluster 1)}, 0.2 \text{ (cluster 2)}, 0.1 \text{ (cluster 3)}$$

### 12.4.2 The Model

GMM assumes data is generated from a **mixture of $K$ Gaussian distributions**:

$$P(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \mathcal{N}(\mathbf{x} | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$$

Parameters:
- $\pi_k$ = mixing coefficient (weight) of component $k$ ($\sum \pi_k = 1$)
- $\boldsymbol{\mu}_k$ = mean of component $k$
- $\boldsymbol{\Sigma}_k$ = covariance matrix of component $k$

### 12.4.3 Expectation-Maximization (EM) Algorithm

GMM is trained using the **EM algorithm** — an iterative approach:

**E-step (Expectation):** For each point, compute the probability of belonging to each cluster (using current parameters):

$$\gamma_{ik} = \frac{\pi_k \mathcal{N}(\mathbf{x}_i | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_j \pi_j \mathcal{N}(\mathbf{x}_i | \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)}$$

**M-step (Maximization):** Update parameters using the weighted assignments:

$$\boldsymbol{\mu}_k = \frac{\sum_i \gamma_{ik} \mathbf{x}_i}{\sum_i \gamma_{ik}}, \quad \boldsymbol{\Sigma}_k = \frac{\sum_i \gamma_{ik}(\mathbf{x}_i - \boldsymbol{\mu}_k)(\mathbf{x}_i - \boldsymbol{\mu}_k)^T}{\sum_i \gamma_{ik}}$$

**Repeat** E and M steps until convergence.

### 12.4.4 Connection to K-Means

K-Means is a **special case** of GMM where:
- All covariance matrices are equal and spherical ($\boldsymbol{\Sigma}_k = \sigma^2 \mathbf{I}$)
- Assignments are **hard** (each point belongs to exactly one cluster, $\gamma_{ik} \in \{0, 1\}$)
- As $\sigma^2 \to 0$, GMM converges to K-Means

### 12.4.5 Choosing the Number of Components

Use **BIC (Bayesian Information Criterion)** or **AIC**:
- Try different values of $K$
- Pick the $K$ that minimizes BIC (penalizes complexity)

---

## 12.5 Cluster Evaluation Metrics

### Internal Metrics (No Ground Truth)

| Metric | What it measures | Higher/Lower is better |
|--------|-----------------|:---:|
| **Silhouette Score** | Cohesion vs separation | Higher [-1, 1] |
| **Calinski-Harabasz** | Between-cluster / within-cluster variance | Higher |
| **Davies-Bouldin** | Average cluster similarity | **Lower** |

### External Metrics (With Ground Truth Labels)

| Metric | What it measures | Range |
|--------|-----------------|:---:|
| **Adjusted Rand Index (ARI)** | Agreement between predicted and true labels (chance-corrected) | [-1, 1] |
| **Normalized Mutual Information (NMI)** | Mutual information between predicted and true, normalized | [0, 1] |
| **Fowlkes-Mallows Index** | Geometric mean of precision and recall for pairs | [0, 1] |

---

## 12.6 Comparison of Clustering Algorithms

| | **K-Means** | **Hierarchical** | **DBSCAN** | **GMM** |
|---|---|---|---|---|
| **Cluster shape** | Spherical | Depends on linkage | Arbitrary | Elliptical |
| **Must specify $K$** | ✅ Yes | ❌ No (cut dendrogram) | ❌ No | ✅ Yes |
| **Handles outliers** | ❌ No | ❌ No | ✅ Yes | Partially |
| **Assignment** | Hard | Hard | Hard + noise | **Soft** (probabilities) |
| **Scalability** | $O(nkT)$ — fast | $O(n^3)$ — slow | $O(n \log n)$ | $O(nk T)$ |
| **Best for** | Large, spherical clusters | Small data, hierarchies | Irregular shapes, noise | Overlapping, elliptical |

---

## 12.7 Interview Questions

1. **Explain K-Means step by step.** What objective does it minimize?
2. **What is K-Means++?** Why is it better than random initialization?
3. **How do you choose $K$?** Compare elbow method and silhouette score.
4. **What are the limitations of K-Means?** When would it fail?
5. **Explain hierarchical clustering.** What are the different linkage methods?
6. **How do you read a dendrogram?** How do you determine the number of clusters?
7. **How does DBSCAN work?** What are core, border, and noise points?
8. **Compare K-Means and DBSCAN.** When would you use each?
9. **What is a Gaussian Mixture Model?** How does EM work?
10. **What is soft vs hard clustering?** When would you prefer soft clustering?

---

*← Previous: Module 11 — Naive Bayes | Next: Module 13 — Dimensionality Reduction →*
