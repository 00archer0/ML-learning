# 📐 The Ultimate Guide to ML Loss Functions & Evaluation Metrics

Welcome to your central reference cheat sheet. This guide aggregates **every loss function, regularization penalty, and evaluation metric** from across your machine learning modules into a single, clean, mathematical, and intuitive dashboard.

---

## 🧭 Loss Functions vs. Evaluation Metrics
Before diving in, remember the core distinction:
*   **Loss Functions (Optimization):** Must be **differentiable** (or sub-differentiable) so that optimization algorithms (like Gradient Descent) can calculate gradients to update model weights.
*   **Evaluation Metrics (Performance):** Used to assess the model's actual business or operational value. They do **not** need to be differentiable (e.g., Accuracy, F1-Score, ROC-AUC).

---

## 📈 1. Regression

### Loss Functions

#### A. Mean Squared Error (MSE / $L_2$ Loss)
*   **Formula:**
    $$L_{\text{MSE}}(y, \hat{y}) = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$
*   **Intuition:** Penalizes larger errors quadratically.
*   **When to Use:** Standard choice for regression when errors are normally distributed and you want to heavily penalize large mistakes.
*   **⚠️ Danger/Trade-off:** Extremely sensitive to **outliers** (a single massive error will dominate the entire loss and skew the model).

#### B. Mean Absolute Error (MAE / $L_1$ Loss)
*   **Formula:**
    $$L_{\text{MAE}}(y, \hat{y}) = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
*   **Intuition:** Penalizes errors linearly.
*   **When to Use:** When your data contains **outliers** that you don't want to overly skew the model.
*   **⚠️ Danger/Trade-off:** The derivative is discontinuous at $y - \hat{y} = 0$, requiring sub-gradient methods to optimize. It can also lead to instability near the optimum.

#### C. Huber Loss (Robust Regression)
*   **Formula:**
    $$L_{\delta}(y, \hat{y}) = \begin{cases} 
      \frac{1}{2}(y - \hat{y})^2 & \text{for } |y - \hat{y}| \le \delta \\
      \delta(|y - \hat{y}| - \frac{1}{2}\delta) & \text{otherwise}
   \end{cases}$$
*   **Intuition:** Behaves like MSE when the error is small (smooth gradient near zero), and like MAE when the error is large (robust to outliers).
*   **When to Use:** The best of both worlds for noisy regression datasets with significant outliers.

#### D. Regularization Penalties (Added to Loss)
*   **Ridge ($L_2$ Regularization):**
    $$\text{Penalty} = \lambda \sum_{j=1}^p \beta_j^2$$
    *   *Effect:* Shrinks coefficients towards zero, reducing variance. Well-suited for handling multicollinearity.
*   **Lasso ($L_1$ Regularization):**
    $$\text{Penalty} = \lambda \sum_{j=1}^p |\beta_j|$$
    *   *Effect:* Produces **sparse solutions** (drives coefficients exactly to zero), performing automatic feature selection.
*   **Elastic Net (Combined $L_1$ + $L_2$):**
    $$\text{Penalty} = r \lambda \sum_{j=1}^p |\beta_j| + \frac{1-r}{2} \lambda \sum_{j=1}^p \beta_j^2$$
    *   *Effect:* Balances feature selection (Lasso) and coefficient grouping/collinearity robustness (Ridge).

---

### Evaluation Metrics

| Metric | Formula | Best Used For | Key Characteristic |
| :--- | :--- | :--- | :--- |
| **MSE** | $\frac{1}{n} \sum (y_i - \hat{y}_i)^2$ | Penalizing large deviations | In squared units of the target variable. |
| **RMSE** | $\sqrt{\frac{1}{n} \sum (y_i - \hat{y}_i)^2}$ | Standard error analysis | In the **same units** as the target variable; easier to interpret than MSE. |
| **MAE** | $\frac{1}{n} \sum \|y_i - \hat{y}_i\|$ | General performance (robust) | Average absolute error size. |
| **MAPE** | $\frac{100\%}{n} \sum \left\|\frac{y_i - \hat{y}_i}{y_i}\right\|$ | Business/Management reports | Expressed as a percentage. Caution: Undefined if any $y_i = 0$. |
| **$R^2$ (Coeff. of Determination)** | $1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ | Measuring variance explained | Ranges from $-\infty$ to $1$. $0$ means acting as a mean predictor. |
| **Adjusted $R^2$** | $1 - (1-R^2)\frac{n-1}{n-p-1}$ | Multi-variable comparisons | Penalizes adding irrelevant features ($p$). |

---

## 🎯 2. Classification (Binary & Multi-Class)

### Loss Functions

#### A. Binary Cross-Entropy Loss (Log Loss)
*   **Formula:**
    $$L_{\text{BCE}}(y, \hat{y}) = -\frac{1}{n} \sum_{i=1}^n \left[ y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i) \right]$$
*   **Intuition:** Penalizes wrong predictions logarithmically based on confidence. A confident wrong prediction (e.g., predicting $0.99$ probability for actual class $0$) triggers a near-infinite loss penalty.
*   **When to Use:** Standard loss function for binary classification (combined with a Sigmoid output activation).

#### B. Multi-Class Cross-Entropy Loss (Categorical Cross-Entropy)
*   **Formula:**
    $$L_{\text{CCE}}(y, \hat{y}) = -\frac{1}{n} \sum_{i=1}^n \sum_{c=1}^C y_{i,c} \log(\hat{y}_{i,c})$$
*   **Intuition:** Generalization of Binary Cross-Entropy to $C$ classes using one-hot encoded targets.
*   **When to Use:** Standard loss for multi-class classification (combined with a Softmax output activation).

#### C. Hinge Loss (Margin-Based Classifier)
*   **Formula:**
    $$L_{\text{Hinge}}(y, f(x)) = \max(0, 1 - y_i \cdot f(x_i)) \quad \text{where } y_i \in \{-1, 1\}$$
*   **Intuition:** Used in Support Vector Machines (SVM). It penalizes not only incorrect predictions but also correct predictions that are "too close" to the decision boundary (within the margin).
*   **When to Use:** Maximum-margin classification.

---

### Evaluation Metrics

```mermaid
graph TD
    classDef metric fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef root fill:#eceff1,stroke:#37474f,stroke-width:2px;
    
    A[Classification Metrics]:::root --> B[Threshold-Dependent]
    A --> C[Threshold-Independent / Probabilistic]
    
    B --> B1[Accuracy]:::metric
    B --> B2[Precision]:::metric
    B --> B3[Recall / Sensitivity]:::metric
    B --> B4[F1 Score]:::metric
    
    C --> C1[ROC-AUC]:::metric
    C --> C2[PR-AUC]:::metric
    C --> C3[Brier Score]:::metric
    C --> C4[Log Loss]:::metric
```

#### Threshold-Dependent Metrics

*   **Confusion Matrix Foundation:**
    *   **True Positive (TP):** Predicted Positive, Actual Positive
    *   **False Positive (FP):** Predicted Positive, Actual Negative (Type I Error)
    *   **False Negative (FN):** Predicted Negative, Actual Positive (Type II Error)
    *   **True Negative (TN):** Predicted Negative, Actual Negative

*   **Accuracy:**
    $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
    *   *When to Use:* Only when classes are **highly balanced**. Avoid entirely on imbalanced datasets.
*   **Precision (Positive Predictive Value):**
    $$\text{Precision} = \frac{TP}{TP + FP}$$
    *   *Focus:* Minimizing False Positives.
    *   *Use Case:* Spam filter (predicting spam incorrectly loses critical emails).
*   **Recall (Sensitivity / True Positive Rate):**
    $$\text{Recall} = \frac{TP}{TP + FN}$$
    *   *Focus:* Minimizing False Negatives (finding all positives).
    *   *Use Case:* Cancer detection (missing a positive case is catastrophic).
*   **F1 Score:**
    $$F_1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
    *   *Focus:* Harmonic mean of Precision and Recall. Excellent for general imbalanced classification.
*   **$F_{\beta}$ Score:**
    $$F_{\beta} = (1 + \beta^2) \frac{\text{Precision} \times \text{Recall}}{\beta^2 \text{Precision} + \text{Recall}}$$
    *   *Focus:* Adjusts importance of Precision vs. Recall.
    *   *$\beta = 2$ (Recall-focused):* Favors Recall (e.g., medical diagnoses).
    *   *$\beta = 0.5$ (Precision-focused):* Favors Precision (e.g., ad clicks).

#### Threshold-Independent & Probabilistic Metrics

*   **ROC-AUC (Area Under ROC Curve):**
    *   Plots **True Positive Rate (Recall)** against **False Positive Rate ($1 - \text{Specificity}$)** across all possible probability thresholds.
    *   *Interpretation:* The probability that a randomly chosen positive sample will be ranked higher than a randomly chosen negative sample.
    *   *When to Use:* General classification quality, balanced datasets.
*   **PR-AUC (Area Under Precision-Recall Curve):**
    *   Plots **Precision** against **Recall** across all possible thresholds.
    *   *When to Use:* **Highly imbalanced datasets** (e.g., fraud detection with 0.1% positive class). Far more informative than ROC-AUC in these scenarios.
*   **Brier Score (Probability Calibration):**
    $$BS = \frac{1}{n} \sum_{i=1}^n (f_i - y_i)^2$$
    *   *Interpretation:* MSE applied directly to predicted probabilities vs. actual labels.
    *   *When to Use:* Evaluating how well-calibrated your model's probabilities are (a predicted probability of 80% should match 80% real-world accuracy).

---

## 🗃️ 3. Unsupervised (Clustering)

*   **Inertia / Within-Cluster Sum of Squares (WCSS):**
    $$\text{WCSS} = \sum_{k=1}^K \sum_{i \in C_k} \|x_i - \mu_k\|^2$$
    *   *Goal:* Minimize distance from points to their assigned cluster centroid $\mu_k$. Used in the **Elbow Method** to select $K$.
*   **Silhouette Coefficient:**
    $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
    *   *where:* $a(i)$ is mean intra-cluster distance; $b(i)$ is mean nearest-cluster distance.
    *   *Interpretation:* Ranges from $-1$ to $1$. Scores near $1$ indicate dense, well-separated clusters.
*   **Adjusted Rand Index (ARI):**
    *   *Range:* $-1$ to $1$ ($1$ represents perfect clustering match).
    *   *When to Use:* Evaluating clustering performance against ground-truth labels, adjusted for random chance.

---

## 🏆 4. Ranking & Recommendations

*   **Mean Average Precision at K (MAP@K):**
    $$\text{MAP@K} = \frac{1}{U} \sum_{u=1}^U \text{AP@K}_u$$
    *   *Intuition:* Measures precision at each threshold step up to $K$, heavily penalizing relevant items placed lower in the recommended list.
*   **Normalized Discounted Cumulative Gain at K (NDCG@K):**
    $$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}} \quad \text{where } \text{DCG@K} = \sum_{i=1}^K \frac{2^{rel_i} - 1}{\log_2(i + 1)}$$
    *   *Intuition:* Evaluates recommendation list quality by factoring in both item relevance grades ($rel_i$) and their exact ranking position. IDCG is the Ideal DCG (sorted perfectly).

---

## 💡 Quick-Reference Interview Matrix

| Model | Loss Function Optimized | Default Evaluation Metric(s) | Key Regularization Controls |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | MSE ($L_2$ Loss) | RMSE, MAE, $R^2$ | Lasso ($\alpha / \lambda$), Ridge ($\alpha / \lambda$) |
| **Logistic Regression** | Binary Cross-Entropy | F1-Score, ROC-AUC, PR-AUC | $C$ (Inverse regularization strength) |
| **Decision Trees** | Gini Impurity, Entropy, MSE | Accuracy, F1, RMSE | `max_depth`, `min_samples_split`, `ccp_alpha` |
| **Random Forest** | Gini Impurity, Entropy, MSE | Accuracy, Out-of-Bag (OOB) | `n_estimators`, `max_features` |
| **XGBoost / LightGBM** | Regularized LogLoss / MSE | LogLoss, AUC, MAP@K | `reg_alpha` ($L_1$), `reg_lambda` ($L_2$), `gamma` |
| **SVM** | Hinge Loss (Classification) | Accuracy, F1-Score | $C$ (Violation penalty), $\gamma$ (RBF width) |
| **K-Means** | Inertia (WCSS) | Silhouette Score | Number of clusters $K$ |
