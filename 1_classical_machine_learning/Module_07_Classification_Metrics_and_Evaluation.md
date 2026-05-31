# Module 7: Classification Metrics & Evaluation

---

> 📝 **Why this module matters:** Choosing the right metric can be the difference between a useful model and a dangerous one. A model with 99% accuracy on fraud detection might miss 90% of actual fraud. This module teaches you to pick the right metric for your problem.

---

## 🗺️ The End-to-End Evaluation Journey

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ Phase 1: The     │ ──> │ Phase 2: Core    │ ──> │ Phase 3: Prob-   │ ──> │ Phase 4: Handling│
│ Confusion Matrix │     │ Metrics          │     │ abilistic Metrics│     │ Imbalanced Data  │
└──────────────────┘     └──────────────────┘     └──────────────────┘     └──────────────────┘
```

---

### Phase 1: The Confusion Matrix — The Foundation of Everything

The confusion matrix is a **2×2 table** that summarizes all possible prediction outcomes:

```
                        PREDICTED
                    Positive    Negative
                 ┌───────────┬───────────┐
    ACTUAL  Pos  │    TP      │    FN     │
                 │  (Correct) │ (Missed!) │
                 ├───────────┼───────────┤
            Neg  │    FP      │    TN     │
                 │  (False    │ (Correct) │
                 │   Alarm!)  │           │
                 └───────────┴───────────┘
```

| Outcome | Plain English | Also Called |
|:---|:---|:---|
| **TP** (True Positive) | Predicted positive, and it IS positive | Hit |
| **TN** (True Negative) | Predicted negative, and it IS negative | Correct rejection |
| **FP** (False Positive) | Predicted positive, but it's actually negative | **Type I Error**, False Alarm |
| **FN** (False Negative) | Predicted negative, but it's actually positive | **Type II Error**, Miss |

**Memory trick:** First word (True/False) = is the prediction correct? Second word (Positive/Negative) = what was predicted.

#### Which Error Is Worse? — It Depends on the Problem!

| Error | Example | When to minimize it |
|:---|:---|:---|
| **FP (Type I)** | Healthy person told they have cancer | When false alarms are expensive |
| **FN (Type II)** | Cancer patient told they're healthy | When missing positives is dangerous |

> 🔑 **Always ask: "Which error is more costly?"** This determines which metric to optimize.

> 🗣️ **How to explain in an interview:**
> *"The confusion matrix breaks down predictions into four categories: True Positives, True Negatives, False Positives (Type I errors), and False Negatives (Type II errors). The business context determines which error type is more costly — in fraud detection, missing actual fraud (FN) is worse; in spam filtering, marking legitimate email as spam (FP) is worse."*

---

### Phase 2: Core Metrics — Measuring What Matters

#### 2.1 Accuracy — Simple but Often Misleading

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{\text{Correct Predictions}}{\text{Total Predictions}}$$

**When it's fine:** Balanced classes (roughly 50/50).

**When it's DANGEROUS:** Imbalanced classes. If 99% of transactions are legitimate, a model that always predicts "not fraud" gets 99% accuracy but catches **zero fraud**.

> ⚠️ **Never use accuracy alone for imbalanced datasets.**

---

#### 2.2 Precision — "Of the ones I flagged, how many are actually positive?"

$$\text{Precision} = \frac{TP}{TP + FP}$$

**High precision = few false alarms.** Important when:
* Spam filter (don't send real emails to spam)
* Search results (most results should be relevant)
* Recommendations (don't recommend bad products)

---

#### 2.3 Recall (Sensitivity) — "Of all actual positives, how many did I catch?"

$$\text{Recall} = \frac{TP}{TP + FN}$$

**High recall = few missed positives.** Important when:
* Cancer detection (must catch all actual cancer cases)
* Fraud detection (must catch all actual fraud)
* Security threats (can't afford to miss any)

---

#### 2.4 The Precision-Recall Tradeoff

You can almost always increase one by sacrificing the other. The **threshold** controls this:

```
High threshold (0.9): Very selective → High Precision, Low Recall
Default (0.5):        Balanced
Low threshold (0.1):  Catch everything → Low Precision, High Recall
```

> 🔑 **There is no universal "right" threshold.** The business cost of each error type determines the optimal balance.

---

#### 2.5 F1 Score — Balancing Precision and Recall

$$F_1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

The **harmonic mean** of precision and recall. It's high only when **both** are high.

**Why harmonic mean, not regular average?**
* Regular average of 0.99 and 0.01 = 0.50 (misleadingly high!)
* Harmonic mean of 0.99 and 0.01 = 0.02 (correctly shows the problem)

#### 2.6 F-beta Score — Adjustable Balance

$$F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \times \text{Recall}}{(\beta^2 \cdot \text{Precision}) + \text{Recall}}$$

| $\beta$ | What It Emphasizes | Use When |
|:---:|:---|:---|
| $\beta = 0.5$ | Precision 2× more important | False positives are very costly (spam filter) |
| $\beta = 1$ | Equal importance (standard F1) | Balanced tradeoff |
| $\beta = 2$ | Recall 2× more important | False negatives are very costly (cancer detection) |

#### 2.7 Specificity (True Negative Rate)

$$\text{Specificity} = \frac{TN}{TN + FP}$$

"Of all actual negatives, how many did I correctly reject?" Complementary to recall.

> 🗣️ **How to explain in an interview:**
> *"Precision measures how many of the predicted positives are actually positive — important when false alarms are costly. Recall measures how many actual positives we caught — important when missing positives is dangerous. The F1 score balances both using the harmonic mean, which punishes extreme imbalance. I choose the metric based on business cost: for cancer detection I'd optimize recall (F2 score), for spam filtering I'd optimize precision (F0.5 score)."*

---

### Phase 3: Probabilistic Metrics — Evaluating Predicted Probabilities

These metrics evaluate the quality of predicted probabilities, not just the final yes/no decision.

---

#### 3.1 ROC Curve & AUC-ROC

The ROC curve plots **True Positive Rate (Recall)** vs **False Positive Rate** at every possible threshold:

```
TPR (Recall)
1.0 │         ╱──────────
    │       ╱
    │     ╱     (good model)
    │   ╱
0.5 │ ╱   ╱╱╱╱╱ (random = diagonal)
    │╱  ╱
    │ ╱
    │╱
0.0 └────────────────── 1.0
    0.0                 FPR
```

**AUC-ROC** summarizes the entire curve into one number:

| AUC Value | Quality |
|:---:|:---|
| 1.0 | Perfect |
| 0.9–1.0 | Excellent |
| 0.8–0.9 | Good |
| 0.7–0.8 | Fair |
| 0.5 | Random (useless) |

**Intuitive meaning:** AUC = the probability that a random positive example is ranked higher than a random negative example by the model.

---

#### 3.2 Precision-Recall Curve & PR AUC — Better for Imbalanced Data

```
Precision
1.0 │\
    │ \
    │  \      (good model)
    │   \___
    │       \_____
0.5 │             \
    │              \
    │
0.0 └────────────────── 1.0
    0.0                Recall
```

**Why PR is better than ROC for imbalanced data:** ROC uses FPR, which includes TN in its denominator. When there are tons of true negatives (majority class), FPR barely moves even with many false positives → ROC looks misleadingly good. PR doesn't have this problem because precision is directly affected by false positives.

> 🔑 **Use AUC-ROC for balanced data. Use PR AUC for imbalanced data.**

---

#### 3.3 Log Loss — Penalizing Confident Wrong Predictions

$$\text{Log Loss} = -\frac{1}{n}\sum\left[y_i \log(\hat{p}_i) + (1-y_i)\log(1-\hat{p}_i)\right]$$

| True Label | Predicted Prob | Loss |
|:---:|:---:|:---:|
| 1 | 0.99 | 0.01 ✅ |
| 1 | 0.51 | 0.67 ⚠️ |
| 1 | 0.01 | 4.60 ❌ (confident AND wrong!) |

**Use when** you care about the quality of the probability values, not just correct/incorrect.

#### 3.4 Brier Score
$$\text{Brier} = \frac{1}{n}\sum(\hat{p}_i - y_i)^2$$

Mean squared error for probabilities. Range: 0 (perfect) to 1 (worst). Penalizes all errors roughly equally (unlike log loss, which harshly penalizes confident errors).

---

#### 3.5 Calibration — Do the Probabilities Mean What They Say?

A model is **well-calibrated** if "70% probability" means it's right about 70% of the time.

| Model | Naturally Calibrated? |
|:---|:---:|
| Logistic Regression | ✅ Yes |
| Decision Trees | ❌ No |
| SVM | ❌ No |
| Random Forest | ⚠️ Somewhat (pushes toward 0.5) |
| XGBoost | ⚠️ Usually OK |
| Naive Bayes | ❌ No (extreme probabilities) |

**Fixing calibration:** Platt Scaling (fit a logistic regression on outputs) or Isotonic Regression (non-parametric mapping).

> 🗣️ **How to explain in an interview:**
> *"AUC-ROC measures overall ranking quality across all thresholds — it's the probability that a random positive is ranked higher than a random negative. For imbalanced data, I prefer PR AUC because ROC can be misleadingly optimistic when there are many true negatives. Log loss evaluates predicted probabilities directly, heavily penalizing confident wrong predictions. For probability calibration, Logistic Regression is naturally well-calibrated, while tree-based models and SVMs often need post-hoc calibration via Platt Scaling."*

---

### Phase 4: Multi-Class Metrics

When you have more than 2 classes, you need to **aggregate** per-class metrics:

| Averaging | How It Works | When to Use |
|:---|:---|:---|
| **Macro** | Simple average across all classes (each class counts equally) | All classes equally important |
| **Micro** | Compute TP/FP/FN globally, then calculate metric | Care about overall performance |
| **Weighted** | Average weighted by class size | Account for imbalance while considering all classes |

#### Cohen's Kappa
Measures agreement beyond what's expected by chance:
$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

| $\kappa$ | Agreement |
|:---:|:---|
| < 0 | Worse than random |
| 0.61–0.80 | Substantial |
| 0.81–1.00 | Almost perfect |

---

### Phase 5: Handling Class Imbalance

#### 5.1 The Problem
```
Balanced:                    Imbalanced:
Class A: ████████ (50%)      Class A: ████████████████ (99%)
Class B: ████████ (50%)      Class B: █ (1%)
```

A model that always predicts the majority class gets 99% accuracy but is completely useless.

#### 5.2 Data-Level Solutions

| Method | How It Works | Watch Out |
|:---|:---|:---|
| **Random Oversampling** | Duplicate minority samples | Overfitting to exact copies |
| **SMOTE** | Create **synthetic** minority samples by interpolating between existing ones | Can create noisy samples in overlapping regions |
| **ADASYN** | Like SMOTE but focuses on harder-to-learn regions | Same as SMOTE |
| **Random Undersampling** | Remove majority samples | Loses useful data |
| **Tomek Links** | Remove majority samples too close to minority (clean boundary) | Conservative; removes few samples |

#### 5.3 Algorithm-Level Solutions

**Class Weights:** Tell the model to penalize mistakes on the minority class more heavily.
```python
model = LogisticRegression(class_weight='balanced')
```

**Cost-Sensitive Learning:** Define a specific cost for each error type (e.g., missing fraud costs 100× more than a false alarm).

#### 5.4 Threshold Tuning
Instead of the default 0.5 threshold, **optimize it** for your metric of choice:
```python
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
```

> 🔑 **For imbalanced data: Use PR AUC (not ROC AUC), use F1/F2 (not accuracy), and always consider SMOTE + class weights + threshold tuning.**

> 🗣️ **How to explain in an interview:**
> *"For imbalanced datasets, I use a combination of strategies. At the data level, I apply SMOTE to create synthetic minority samples by interpolating between existing neighbors. At the algorithm level, I set class_weight='balanced' to penalize minority class errors more heavily. I optimize the classification threshold based on the business-relevant metric rather than using the default 0.5. For evaluation, I use PR AUC and F1 or F2 score instead of accuracy, which would be misleading."*

---

### Phase 6: Regression Metrics Quick Reference

| Metric | Formula | Outlier Sensitivity | Best For |
|:---|:---|:---:|:---|
| **MAE** | $\frac{1}{n}\sum\lvert y_i - \hat{y}_i\rvert$ | Low | Robust general-purpose |
| **MSE** | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ | **High** | When large errors matter more |
| **RMSE** | $\sqrt{\text{MSE}}$ | High | Same units as target |
| **MAPE** | $\frac{100}{n}\sum\lvert\frac{y_i - \hat{y}_i}{y_i}\rvert$ | Moderate | Percentage interpretation |
| **$R^2$** | $1 - \frac{SS_{res}}{SS_{tot}}$ | Moderate | "How much variance is explained?" |

---

### Phase 7: High-Yield Interview Prep Questions

#### Q1: When is accuracy a bad metric?
> *"Accuracy is misleading for imbalanced datasets. If 99% of data is the negative class, a model that always predicts negative gets 99% accuracy but catches zero positives. In such cases, I use precision, recall, F1 score, or PR AUC instead."*

#### Q2: Explain precision vs recall with a concrete example.
> *"For a spam filter: Precision is 'of the emails I moved to spam, what fraction are actually spam?' — high precision means few legitimate emails wrongly filtered. Recall is 'of all actual spam emails, what fraction did I catch?' — high recall means few spam emails slip through. You typically can't maximize both simultaneously."*

#### Q3: What is AUC-ROC and what does it mean probabilistically?
> *"AUC-ROC is the area under the Receiver Operating Characteristic curve, which plots True Positive Rate versus False Positive Rate across all classification thresholds. Probabilistically, AUC equals the probability that a randomly chosen positive example receives a higher predicted score than a randomly chosen negative example. An AUC of 0.5 means random, and 1.0 means perfect ranking."*

#### Q4: Why is PR AUC better than ROC AUC for imbalanced data?
> *"ROC uses FPR, which includes TN in the denominator. With many true negatives in imbalanced data, even a large number of false positives barely changes FPR, making the ROC curve look deceptively good. PR uses precision, which is directly impacted by false positives, giving a more honest picture of performance on the minority class."*

#### Q5: What is SMOTE and how does it work?
> *"SMOTE creates synthetic minority class samples by interpolating between existing minority examples. For each minority sample, it finds its k nearest minority neighbors, picks one at random, and creates a new sample at a random point along the line connecting them. This addresses class imbalance without simply duplicating existing samples, which would cause overfitting."*

#### Q6: How would you choose a metric for a medical diagnosis system?
> *"For medical diagnosis, missing a true positive (failing to detect disease) is typically far more costly than a false alarm (referring a healthy person for further tests). I would optimize for high recall using the F2 score, which weights recall twice as heavily as precision. I'd also monitor the PR curve and adjust the classification threshold to achieve the minimum acceptable recall level before considering precision."*

---

*← Previous: Module 6 — Bias-Variance Tradeoff | Next: Module 8 — Tree-Based Models →*
