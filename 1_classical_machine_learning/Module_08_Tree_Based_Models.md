# Module 8: Tree-Based Models

---

> 📝 **Why this is the most practically important module:** Tree-based models — especially **XGBoost, LightGBM, and CatBoost** — dominate tabular data problems. They win the majority of Kaggle competitions and are the workhorses of industry ML. Understanding them deeply is non-negotiable.

---

## 8.1 Decision Trees (CART)

### 8.1.1 The Intuition

A decision tree makes predictions by asking a **sequence of yes/no questions** about the features, like a flowchart:

```
                    Is income > $50K?
                   /              \
                 Yes               No
                /                    \
        Is age > 30?            Is student?
        /        \              /         \
      Yes        No           Yes         No
       |          |            |           |
   Approve    Approve       Approve     Reject
   (Conf: 90%) (Conf: 60%)  (Conf: 70%) (Conf: 85%)
```

Each **internal node** = a question (split on a feature)
Each **branch** = an answer (yes/no)
Each **leaf node** = a prediction (class label for classification, mean value for regression)

### 8.1.2 Splitting Criteria — How Does the Tree Decide Where to Split?

At each node, the algorithm tries **every possible split** on every feature and picks the one that best **separates the classes** (classification) or **reduces error** (regression).

#### For Classification

**Gini Impurity:**

$$\text{Gini}(p) = 1 - \sum_{k=1}^{K} p_k^2$$

Where $p_k$ = proportion of class $k$ at the node.

| Distribution | Gini | Interpretation |
|:---:|:---:|:---|
| [100%, 0%] | 0.0 | Pure — perfect split |
| [50%, 50%] | 0.5 | Maximum impurity (binary) |
| [90%, 10%] | 0.18 | Mostly pure |

**Entropy (Information Gain):**

$$H(p) = -\sum_{k=1}^{K} p_k \log_2 p_k$$

**Information Gain** = parent entropy - weighted average of children entropy. (Covered in detail in Module 2.)

**Gini vs Entropy:**

| | **Gini** | **Entropy** |
|---|---|---|
| Computation | Slightly faster (no log) | Slightly slower |
| Range | [0, 0.5] for binary | [0, 1] for binary |
| Default in sklearn | ✅ Yes | No |
| Behavior | Tends to isolate the most frequent class | Tends to produce more balanced trees |
| **In practice** | **Almost identical results** | **Almost identical results** |

> 🔑 **Don't overthink Gini vs Entropy.** They produce nearly identical trees in practice. Gini is default and fine for almost all cases.

**Misclassification Rate:** $1 - \max(p_k)$. Rarely used for splitting (not differentiable) but sometimes used for pruning.

#### For Regression

**MSE (Variance Reduction):**

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \bar{y})^2$$

The tree splits to minimize the weighted average MSE of the children.

**MAE:** More robust to outliers, but slower to compute and less commonly used.

---

### 8.1.3 The Recursive Binary Splitting Algorithm

```
function BuildTree(data):
    if stopping_condition_met:
        return LeafNode(prediction = most_common_class or mean_y)
    
    best_split = None
    best_score = worst_possible
    
    for each feature f:
        for each threshold t in unique_values(f):
            left  = data where f <= t
            right = data where f > t
            score = impurity_reduction(left, right)
            if score > best_score:
                best_split = (f, t)
                best_score = score
    
    left_data, right_data = split(data, best_split)
    left_child  = BuildTree(left_data)
    right_child = BuildTree(right_data)
    
    return InternalNode(feature=f, threshold=t, left=left_child, right=right_child)
```

**Time complexity:** $O(n \cdot p \cdot \log n)$ per split (for each feature, sort values and try all thresholds).

---

### 8.1.4 Pruning — Preventing Overfitting

Without pruning, a decision tree will grow until every leaf is pure — perfectly memorizing the training data but **severely overfitting**.

#### Pre-Pruning (Early Stopping)

Stop growing the tree **before** it's fully grown:

| Hyperparameter | What it does | Effect |
|---------------|-------------|--------|
| `max_depth` | Maximum depth of tree | Lower = simpler, less overfitting |
| `min_samples_split` | Minimum samples to split a node | Higher = more conservative |
| `min_samples_leaf` | Minimum samples in a leaf | Higher = smoother predictions |
| `max_leaf_nodes` | Maximum number of leaves | Lower = simpler tree |
| `max_features` | Max features considered per split | Lower = more randomness |

#### Post-Pruning (Cost-Complexity Pruning)

Grow the full tree, then **prune back** branches that don't improve generalization:

$$R_\alpha(T) = R(T) + \alpha |T|$$

Where:
- $R(T)$ = training error of tree $T$
- $|T|$ = number of leaf nodes
- $\alpha$ = complexity parameter (higher → more pruning)

Find the subtree that minimizes this cost-complexity criterion using cross-validation.

```python
# In sklearn
tree = DecisionTreeClassifier(ccp_alpha=0.01)  # cost-complexity pruning
```

---

### 8.1.5 Advantages & Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|---|---|
| **Interpretable** — visualize the tree, explain decisions | **High variance** — small data changes → very different tree |
| **No feature scaling** needed | **Overfitting** — grows too deep without pruning |
| **Handles non-linear** relationships | **Axis-aligned splits** — can't capture diagonal boundaries |
| **Handles mixed types** (numeric + categorical) | **Unstable** — single tree is unreliable |
| **Fast** to train and predict | **Greedy** — locally optimal splits, not globally optimal |
| **Built-in feature importance** | **Biased** toward high-cardinality features |

> 🔑 **A single decision tree is almost never used in practice** because of high variance. Instead, we use **ensembles of trees** — which bring us to the most powerful algorithms in classical ML.

---

## 8.2 Ensemble Methods: Bagging

### 8.2.1 The Idea

**Problem:** Single decision trees have high variance (unstable).

**Solution:** Train **many trees** on slightly different data, then **average** their predictions. This reduces variance without increasing bias.

**Analogy:** Instead of asking one expert (who might be biased), ask 100 experts and take a vote. The crowd's wisdom is more reliable.

#### Bootstrap Aggregating (Bagging)

1. Create $B$ **bootstrap samples** (random samples with replacement from the training data, each of size $n$)
2. Train a decision tree on each bootstrap sample
3. For prediction:
   - **Classification:** Majority vote across all trees
   - **Regression:** Average prediction across all trees

```
Original data: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

Bootstrap sample 1: [2, 5, 5, 8, 1, 3, 7, 2, 9, 4]  → Tree 1
Bootstrap sample 2: [1, 1, 4, 6, 8, 3, 10, 5, 7, 2] → Tree 2
Bootstrap sample 3: [3, 7, 9, 2, 5, 1, 8, 4, 6, 6]  → Tree 3
...

Final prediction = majority_vote(Tree1, Tree2, Tree3, ...)
```

**Why it works:** Each tree sees slightly different data → each tree makes different errors → when averaged, the errors cancel out → variance is reduced.

**Mathematically:** If each tree has variance $\sigma^2$ and trees are uncorrelated, the variance of the average is $\sigma^2 / B$. More trees = less variance.

---

### 8.2.2 Random Forest

Random Forest = Bagging + **Feature Randomness**

**The problem with plain bagging:** If one feature is very strong, **all trees will split on it first** → trees are correlated → averaging correlated predictions doesn't reduce variance as much.

**Random Forest's solution:** At each split, only consider a **random subset** of features:

$$m = \begin{cases} \sqrt{p} & \text{for classification (default)} \\ p/3 & \text{for regression (default)} \end{cases}$$

Where $p$ = total number of features.

This **decorrelates** the trees → averaging them reduces variance more effectively.

#### Out-of-Bag (OOB) Error — Free Validation!

In each bootstrap sample, about **37% of the original data is NOT included** (because sampling is with replacement). These unused samples are called **Out-of-Bag** samples.

**Key insight:** Use OOB samples as a **validation set** — predict each sample using only the trees that did NOT see it during training.

$$\text{OOB Error} \approx \text{Test Error}$$

This gives you a **free validation score** without needing a separate validation set or cross-validation!

```python
rf = RandomForestClassifier(oob_score=True)
rf.fit(X_train, y_train)
print(rf.oob_score_)  # Free validation accuracy!
```

#### Feature Importance in Random Forest

**Mean Decrease in Impurity (MDI):**
Sum of impurity decreases (weighted by samples) for each feature across all trees and all splits.

```python
importances = rf.feature_importances_  # Built-in, fast
```

> ⚠️ **MDI is biased toward high-cardinality features** (features with many unique values, like IDs). A random number column can appear "important" by MDI!

**Permutation Importance (Recommended):**
For each feature, randomly shuffle its values and measure the drop in performance:

```python
from sklearn.inspection import permutation_importance
result = permutation_importance(rf, X_test, y_test, n_repeats=10)
```

More reliable than MDI, but slower.

#### Key Hyperparameters

| Hyperparameter | What it controls | Typical values | Effect of increasing |
|---------------|-----------------|----------------|---------------------|
| `n_estimators` | Number of trees | 100-1000 | More = better (diminishing returns), slower |
| `max_depth` | Tree depth | None, 10-30 | More complex trees, more overfitting risk |
| `max_features` | Features per split | `sqrt`, `log2`, 0.3-0.8 | Lower = more random, less overfitting |
| `min_samples_split` | Min samples to split | 2-20 | Higher = simpler trees |
| `min_samples_leaf` | Min samples in leaf | 1-10 | Higher = smoother predictions |

> 🔑 **Random Forests rarely overfit as you add more trees.** Performance plateaus but doesn't degrade. So `n_estimators=500` or `1000` is usually safe. The main cost is computation time.

---

## 8.3 Ensemble Methods: Boosting

### 8.3.1 The Idea

**Bagging** reduces variance by training trees **in parallel** on different data.

**Boosting** reduces **bias** by training trees **sequentially**, where each new tree focuses on the **mistakes** of the previous ones.

```
Bagging (parallel):           Boosting (sequential):
Tree 1 ──→ ┐                  Tree 1 → errors → Tree 2 → errors → Tree 3
Tree 2 ──→ ├─→ Average        Each new tree corrects mistakes of previous
Tree 3 ──→ ┘
```

---

### 8.3.2 AdaBoost (Adaptive Boosting)

**Algorithm:**
1. Initialize all sample weights equally: $w_i = 1/n$
2. For each round $t = 1, \ldots, T$:
   a. Train a **weak learner** (typically a shallow tree, "stump") on weighted data
   b. Compute weighted error: $\epsilon_t = \sum_{misclassified} w_i$
   c. Compute learner weight: $\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$
   d. Update sample weights:
      - **Increase** weights for misclassified samples (focus on them next round)
      - **Decrease** weights for correctly classified samples
3. Final prediction: **weighted majority vote** using learner weights $\alpha_t$

$$H(\mathbf{x}) = \text{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(\mathbf{x})\right)$$

**Intuition:** Each subsequent weak learner pays more attention to the hard examples that previous learners got wrong. The ensemble gradually builds up a strong model from many weak ones.

---

### 8.3.3 Gradient Boosting Machines (GBM)

Gradient Boosting generalizes AdaBoost by framing boosting as **gradient descent in function space**.

**Key idea:** Instead of re-weighting samples, each new tree fits the **negative gradient (residuals)** of the loss function:

1. Initialize: $F_0(\mathbf{x}) = \bar{y}$ (or optimal constant)
2. For each round $t = 1, \ldots, T$:
   a. Compute **pseudo-residuals**: $r_i = -\frac{\partial L(y_i, F_{t-1}(\mathbf{x}_i))}{\partial F_{t-1}(\mathbf{x}_i)}$
   b. Fit a tree $h_t$ to the pseudo-residuals
   c. Update: $F_t(\mathbf{x}) = F_{t-1}(\mathbf{x}) + \eta \cdot h_t(\mathbf{x})$
3. Final prediction: $F_T(\mathbf{x})$

For MSE loss, the pseudo-residuals are simply $r_i = y_i - F_{t-1}(\mathbf{x}_i)$ — the actual residuals!

**Shrinkage (Learning Rate $\eta$):**
Each tree's contribution is multiplied by $\eta \in (0, 1]$:
- Small $\eta$ (0.01 - 0.1) → needs more trees but generalizes better
- Large $\eta$ (0.3 - 1.0) → fewer trees needed but overfitting risk

> 🔑 **The learning rate and number of trees are inversely related.** Smaller learning rate needs more trees. The combination of small $\eta$ + many trees usually gives the best results.

**Stochastic Gradient Boosting:** Use only a random subset of data (subsample) and/or features (colsample) for each tree. Adds randomness → reduces overfitting, similar to Random Forest's idea.

---

### 8.3.4 XGBoost (Extreme Gradient Boosting)

XGBoost is the **optimized, production-ready** implementation of gradient boosting. It added several key innovations:

#### Regularized Objective Function

$$\text{Obj} = \sum_{i=1}^{n} L(y_i, \hat{y}_i) + \sum_{t=1}^{T}\Omega(f_t)$$

Where:
$$\Omega(f) = \gamma |T| + \frac{1}{2}\lambda \sum_{j=1}^{|T|} w_j^2$$

- $\gamma |T|$: Penalty on the number of leaves (controls tree complexity)
- $\frac{1}{2}\lambda \|w\|^2$: $L_2$ regularization on leaf weights
- Also supports $L_1$ regularization ($\alpha \sum |w_j|$)

**This is what makes XGBoost less prone to overfitting** compared to vanilla GBM.

#### Approximate Split Finding

For large datasets, exact split finding is too slow. XGBoost uses a **weighted quantile sketch** to find approximate split points, making it much faster.

#### Sparsity-Aware Split Finding

XGBoost **handles missing values natively** by learning the optimal default direction (left or right) for missing values at each split. No imputation needed!

#### System Optimizations

- **Cache-aware access:** Optimizes memory access patterns
- **Out-of-core computing:** Can handle datasets larger than RAM
- **Parallel tree building:** Parallelizes split finding across features
- **Column block structure:** Efficient data storage

#### Key Hyperparameters

| Parameter | Controls | Default | Typical Range |
|-----------|----------|:---:|:---|
| `learning_rate` (eta) | Step size | 0.3 | 0.01 - 0.3 |
| `max_depth` | Tree depth | 6 | 3 - 10 |
| `n_estimators` | Number of trees | 100 | 100 - 10000 |
| `reg_alpha` ($\alpha$) | $L_1$ regularization | 0 | 0 - 10 |
| `reg_lambda` ($\lambda$) | $L_2$ regularization | 1 | 0 - 10 |
| `subsample` | Row sampling | 1 | 0.5 - 1.0 |
| `colsample_bytree` | Column sampling per tree | 1 | 0.5 - 1.0 |
| `min_child_weight` | Min sum of instance weight in child | 1 | 1 - 10 |
| `gamma` | Min loss reduction for split | 0 | 0 - 5 |

---

### 8.3.5 LightGBM (Light Gradient Boosting Machine)

LightGBM by Microsoft focuses on **speed and memory efficiency** for large datasets.

#### Leaf-Wise Growth (vs Level-Wise)

```
Level-wise (XGBoost default):     Leaf-wise (LightGBM):
Grows all nodes at each level     Grows the leaf with max loss reduction

Level 1:    [A]                   Step 1: [A]
Level 2:   [B] [C]               Step 2: [B]    [A→C]
Level 3: [D][E][F][G]            Step 3: [B→D]  [A→C]
                                 (asymmetric, deeper where needed)
```

**Leaf-wise advantages:** Faster convergence, lower loss for the same number of leaves.
**Risk:** Can overfit on small datasets (grows very deep in one direction). Use `max_depth` to control.

#### GOSS (Gradient-Based One-Side Sampling)

Keep all samples with **large gradients** (poorly predicted → informative) and randomly sample from small-gradient samples (well-predicted → less informative).

**Result:** Faster training with minimal accuracy loss.

#### EFB (Exclusive Feature Bundling)

Many features are **mutually exclusive** (never non-zero simultaneously, like one-hot encoded features). LightGBM bundles these into a single feature to reduce dimensionality.

#### Categorical Feature Handling

LightGBM handles categorical features natively using an **optimal split** algorithm instead of requiring one-hot encoding. This is both faster and more accurate.

---

### 8.3.6 CatBoost (Categorical Boosting)

CatBoost by Yandex specializes in **handling categorical features** and reducing target leakage.

#### Ordered Target Statistics

Instead of simple target encoding (which leaks information), CatBoost uses a special ordering-based encoding where each sample's encoding only uses target values from **samples that appear before it** in a random ordering.

#### Ordered Boosting

Standard boosting has a subtle **prediction shift** problem: the model's predictions used to compute residuals are based on the same data the model was trained on. CatBoost uses ordered boosting to eliminate this bias.

#### Symmetric Trees

CatBoost builds **oblivious (symmetric) decision trees** where all nodes at the same depth use the same split condition. This:
- Makes prediction very fast (can be done with bit operations)
- Acts as regularization (restricts tree flexibility)

---

### 8.3.7 Comparison: XGBoost vs LightGBM vs CatBoost

| | **XGBoost** | **LightGBM** | **CatBoost** |
|---|---|---|---|
| **Tree growth** | Level-wise | Leaf-wise | Symmetric (oblivious) |
| **Speed** | Moderate | **Fastest** | Moderate |
| **Memory** | Moderate | **Lowest** | Moderate |
| **Categorical features** | Need encoding | Native support | **Best native support** |
| **Missing values** | Native handling | Native handling | Native handling |
| **Default performance** | Good | Good | **Often best out-of-box** |
| **Overfitting control** | Good (regularization) | Needs tuning (leaf-wise) | Good (symmetric trees) |
| **When to use** | General purpose | Large datasets, speed | Many categorical features |

---

## 8.4 Ensemble Methods: Stacking

### The Idea

Use the **predictions** of multiple models as **input features** to a meta-learner:

```
Level 0 (Base Learners):
├── Random Forest    → predictions_RF
├── XGBoost         → predictions_XGB
├── Logistic Reg    → predictions_LR
└── SVM             → predictions_SVM

Level 1 (Meta-Learner):
predictions_RF, predictions_XGB, predictions_LR, predictions_SVM → Logistic Regression → Final Prediction
```

**Critical:** Use **cross-validated predictions** for Level 0 to avoid data leakage:
1. Use K-fold CV to generate out-of-fold predictions for each base learner
2. These out-of-fold predictions become training data for the meta-learner

**Blending:** Simplified stacking — use a held-out validation set instead of cross-validated predictions. Faster but wastes data.

---

## 8.5 Ensemble Methods: Voting

**Hard Voting:** Majority vote of class labels.
```
Model 1: Class A
Model 2: Class B    → Majority vote → Class A
Model 3: Class A
```

**Soft Voting:** Average predicted probabilities, pick the class with highest average probability.
```
Model 1: [0.7, 0.3]
Model 2: [0.4, 0.6]  → Average: [0.57, 0.43] → Class A
Model 3: [0.6, 0.4]
```

> 🔑 **Soft voting is usually better** than hard voting because it uses more information (probabilities vs. just labels).

---

## 8.6 Summary & Interview Questions

### Interview Questions

1. **How does a Decision Tree make splits?** Explain Gini impurity and information gain.
2. **What is the difference between pre-pruning and post-pruning?**
3. **What is bagging?** How does it reduce variance?
4. **How does Random Forest improve upon plain bagging?**
5. **What is the OOB error?** Why is it "free" validation?
6. **Explain the difference between bagging and boosting.**
7. **How does Gradient Boosting work?** What are pseudo-residuals?
8. **What makes XGBoost better than vanilla GBM?**
9. **How does LightGBM achieve faster training?** Explain leaf-wise vs level-wise growth.
10. **Why is CatBoost good for categorical features?** What is ordered target statistics?
11. **Compare XGBoost, LightGBM, and CatBoost.** When would you choose each?
12. **What is stacking?** Why must you use cross-validated predictions?
13. **Why is feature importance from trees (MDI) biased?** What's a better alternative?

---

*← Previous: Module 7 — Classification Metrics | Next: Module 9 — Support Vector Machines →*
