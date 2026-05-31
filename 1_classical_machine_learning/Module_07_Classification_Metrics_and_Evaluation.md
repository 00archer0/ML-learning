# Module 7: Classification Metrics & Evaluation

---

> 📝 **Why this module matters:** Choosing the right metric can be the difference between a useful model and a dangerous one. A model with 99% accuracy on fraud detection might miss 90% of actual fraud cases. This module teaches you to pick the right metric for your problem.

---

## 7.1 Confusion Matrix (The Foundation)

The confusion matrix is a **2×2 table** (for binary classification) that summarizes all possible outcomes of predictions:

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

| Outcome | Meaning | Also Called |
|---------|---------|-------------|
| **TP** (True Positive) | Model predicted positive, actually positive | Hit |
| **TN** (True Negative) | Model predicted negative, actually negative | Correct rejection |
| **FP** (False Positive) | Model predicted positive, actually negative | **Type I Error**, False Alarm |
| **FN** (False Negative) | Model predicted negative, actually positive | **Type II Error**, Miss |

**Memory trick:** The first word (True/False) tells you if the prediction is **correct or not**. The second word (Positive/Negative) tells you **what was predicted**.

### Type I vs Type II Errors

| | Cost Example | Priority |
|---|---|---|
| **Type I (FP):** Healthy person told they have cancer | Unnecessary stress, tests, treatment | Minimize if false alarms are expensive |
| **Type II (FN):** Cancer patient told they're healthy | Missed diagnosis, potentially fatal | Minimize if missing positives is dangerous |

> 🔑 **You almost never have equal tolerance for both error types.** The business context determines which is worse. Always ask: "Which error is more costly?"

---

## 7.2 Core Metrics

### 7.2.1 Accuracy

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{\text{Correct Predictions}}{\text{Total Predictions}}$$

**When accuracy is good:** Balanced classes (roughly equal positive and negative).

**When accuracy is MISLEADING:**

Imagine a dataset with 99% negative, 1% positive (e.g., fraud detection):

$$\text{A model that ALWAYS predicts "No Fraud"} = \frac{0 + 9900}{0 + 9900 + 0 + 100} = 99\% \text{ accuracy!}$$

This model catches **zero fraud cases** but has 99% accuracy. Accuracy is useless here.

> ⚠️ **Never use accuracy as the sole metric for imbalanced datasets.** It will mislead you into thinking your model is great when it's just predicting the majority class.

---

### 7.2.2 Precision

$$\text{Precision} = \frac{TP}{TP + FP}$$

**Question it answers:** "Of all the samples the model **predicted as positive**, how many are **actually positive**?"

**Analogy:** If the model sends 100 emails to the spam folder, precision tells you how many are actually spam.

**High precision → few false positives.** When precision matters:
- **Spam filter:** High precision = few legitimate emails marked as spam
- **Search engine:** High precision = most results are relevant
- **Recommendation system:** Don't recommend bad products

---

### 7.2.3 Recall (Sensitivity / True Positive Rate)

$$\text{Recall} = \frac{TP}{TP + FN}$$

**Question it answers:** "Of all the **actual positive** samples, how many did the model **correctly identify**?"

**Analogy:** If there are 100 actual spam emails, recall tells you how many the model caught.

**High recall → few false negatives.** When recall matters:
- **Cancer detection:** Must catch all actual cancer cases (missing one could be fatal)
- **Fraud detection:** Must catch all actual fraud (missing fraud = financial loss)
- **Security threat detection:** Must identify all threats

---

### 7.2.4 The Precision-Recall Tradeoff

You can almost always increase one by sacrificing the other:

- **Increase threshold** (require more confidence to predict positive):
  - Precision ↑ (fewer false positives — only predict positive when very sure)
  - Recall ↓ (more false negatives — miss borderline positives)

- **Decrease threshold** (predict positive more easily):
  - Recall ↑ (catch more positives)
  - Precision ↓ (more false positives)

```
Threshold = 0.9:   Very selective → High Precision, Low Recall
Threshold = 0.5:   Default → Balanced
Threshold = 0.1:   Catch everything → Low Precision, High Recall
```

> 🔑 **There is no universal "right" threshold.** It depends on the business cost of Type I vs Type II errors.

---

### 7.2.5 Specificity (True Negative Rate)

$$\text{Specificity} = \frac{TN}{TN + FP}$$

**Question it answers:** "Of all the **actual negative** samples, how many did the model correctly identify as negative?"

**Complementary to recall:** Recall measures how well you find positives; specificity measures how well you correctly reject negatives.

---

### 7.2.6 F1 Score

$$F_1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

The **harmonic mean** of precision and recall. It's high only when **both** precision and recall are high.

**Why harmonic mean instead of arithmetic mean?**

Arithmetic mean of 0.99 and 0.01 = 0.50 (misleadingly high)
Harmonic mean of 0.99 and 0.01 = 0.02 (correctly shows the problem)

The harmonic mean penalizes extreme imbalance between precision and recall.

**When to use F1:** When you need a single metric that balances precision and recall, and both types of errors are roughly equally important.

---

### 7.2.7 F-beta Score

$$F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \times \text{Recall}}{(\beta^2 \cdot \text{Precision}) + \text{Recall}}$$

$\beta$ controls the **relative importance** of recall vs precision:

| $\beta$ | Emphasis | Use when |
|:---:|:---:|:---|
| $\beta = 0.5$ | **Precision** is 2× more important than recall | False positives are very costly (spam filter) |
| $\beta = 1$ | Equal importance (= standard F1) | Balanced tradeoff |
| $\beta = 2$ | **Recall** is 2× more important than precision | False negatives are very costly (cancer detection) |

---

## 7.3 Probabilistic Metrics

These metrics evaluate the **quality of predicted probabilities**, not just the final class labels.

### 7.3.1 ROC Curve (Receiver Operating Characteristic)

The ROC curve plots **TPR (Recall) vs FPR** at every possible classification threshold:

$$\text{TPR} = \frac{TP}{TP + FN} = \text{Recall}$$

$$\text{FPR} = \frac{FP}{FP + TN} = 1 - \text{Specificity}$$

```
TPR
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

**How to read it:**
- **Perfect model:** Goes straight up then straight right (area = 1.0)
- **Random model:** Diagonal line (area = 0.5)
- **Worse than random:** Below diagonal (area < 0.5) — flip predictions!

### 7.3.2 AUC-ROC (Area Under the ROC Curve)

**AUC** summarizes the ROC curve into a single number:

$$\text{AUC} = \int_0^1 \text{TPR}(t) \, d(\text{FPR}(t))$$

| AUC Value | Interpretation |
|:---:|:---|
| 1.0 | Perfect model |
| 0.9 - 1.0 | Excellent |
| 0.8 - 0.9 | Good |
| 0.7 - 0.8 | Fair |
| 0.5 - 0.7 | Poor |
| 0.5 | Random (no discrimination) |

**Probabilistic interpretation:** AUC = the probability that a randomly chosen positive example is ranked higher (given a higher predicted probability) than a randomly chosen negative example.

**Pros:** Threshold-independent. Good for comparing models overall.
**Cons:** Can be misleading for **imbalanced datasets** (a model can have high AUC-ROC by doing well on the majority class).

---

### 7.3.3 Precision-Recall Curve & Average Precision

For **imbalanced datasets**, the PR curve is more informative than ROC:

```
Precision
1.0 │\
    │ \
    │  \      (good model)
    │   \___
    │       \_____
0.5 │             \
    │              \
    │               \___
    │
0.0 └────────────────── 1.0
    0.0                Recall
```

**Average Precision (AP):** Area under the PR curve. Similar concept to AUC-ROC but for the PR curve.

**Why PR > ROC for imbalanced data:**

ROC uses FPR = FP/(FP+TN). When there are many true negatives (majority class), even a large number of false positives barely changes FPR → ROC looks optimistic.

PR uses Precision = TP/(TP+FP). False positives directly impact precision → PR gives a more realistic picture.

> 🔑 **Rule of thumb:** Use **AUC-ROC** for balanced datasets. Use **PR AUC** for imbalanced datasets.

---

### 7.3.4 Log Loss (Cross-Entropy Loss)

$$\text{Log Loss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{p}_i) + (1-y_i)\log(1-\hat{p}_i)\right]$$

**What it measures:** How good the predicted **probabilities** are, not just the class labels. Penalizes **confident wrong predictions** extremely harshly.

| True label | Predicted prob | Loss |
|:---:|:---:|:---:|
| 1 | 0.99 | 0.01 (great ✅) |
| 1 | 0.51 | 0.67 (borderline) |
| 1 | 0.01 | 4.60 (terrible ❌ — confident and wrong) |

**When to use:** When you care about the **quality of probabilities**, not just correct/incorrect classifications.

### 7.3.5 Brier Score

$$\text{Brier Score} = \frac{1}{n}\sum_{i=1}^{n}(\hat{p}_i - y_i)^2$$

The mean squared error applied to probabilities. Range: 0 (perfect) to 1 (worst).

**Comparison with Log Loss:** Brier Score penalizes all errors roughly equally. Log Loss penalizes confident wrong predictions much more harshly.

---

## 7.4 Calibration

A model is **well-calibrated** if its predicted probabilities match the actual frequencies.

If the model says "70% chance of rain" for 100 different days, it should actually rain on approximately 70 of those days.

### 7.4.1 Calibration Curves (Reliability Diagrams)

Plot **predicted probability** vs **actual frequency**:

```
Actual freq
1.0 │           /
    │         /
    │       /  ·  (overly confident)
    │     / ·
0.5 │   / ·        ← Perfect calibration
    │  ·               would be on this
    │ ·                 diagonal line
    │·
0.0 └────────────────── 1.0
    0.0          Predicted probability
```

- Points above the diagonal: Model is **underconfident** (predicts 40%, actual is 60%)
- Points below the diagonal: Model is **overconfident** (predicts 80%, actual is 50%)

### 7.4.2 Calibration Methods

#### Platt Scaling (Sigmoid Calibration)

Fit a logistic regression on the model's raw output to recalibrate probabilities:

$$P_{calibrated} = \frac{1}{1 + \exp(A \cdot f(x) + B)}$$

**Best for:** Models that produce sigmoid-shaped calibration curves (e.g., SVM, boosted trees).

#### Isotonic Regression Calibration

Fit a non-parametric, monotonic function to map raw outputs to calibrated probabilities.

**Best for:** When the calibration curve is not sigmoid-shaped. More flexible but needs more data.

**Which models need calibration?**

| Model | Naturally Calibrated? |
|-------|:---:|
| Logistic Regression | ✅ Yes (well-calibrated by design) |
| Decision Trees | ❌ No (outputs are frequency estimates in leaves) |
| Random Forest | ⚠️ Somewhat (tends toward 0.5) |
| SVM | ❌ No (outputs margins, not probabilities) |
| XGBoost/LightGBM | ⚠️ Usually OK, but can benefit from calibration |
| Naive Bayes | ❌ No (probabilities are often extreme) |

---

## 7.5 Multi-Class Metrics

When you have more than 2 classes, you need to aggregate per-class metrics:

### Macro Average

$$\text{Macro-F1} = \frac{1}{K}\sum_{k=1}^{K} F1_k$$

**Unweighted average** across classes. Each class contributes equally.

**Use when:** All classes are equally important, regardless of their size.

### Micro Average

Compute TP, FP, FN **globally** (sum across all classes), then compute the metric.

$$\text{Micro-Precision} = \frac{\sum_{k} TP_k}{\sum_{k} (TP_k + FP_k)}$$

**Use when:** You care more about overall performance (favors majority classes).

### Weighted Average

Like macro, but weighted by the **number of samples** in each class:

$$\text{Weighted-F1} = \sum_{k=1}^{K} \frac{n_k}{n} F1_k$$

**Use when:** You want to account for class imbalance but still consider all classes.

### Cohen's Kappa

Measures agreement beyond what would be expected by chance:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Where $p_o$ = observed agreement (accuracy), $p_e$ = expected agreement by chance.

| $\kappa$ | Interpretation |
|:---:|:---|
| < 0 | Worse than random |
| 0 - 0.20 | Slight agreement |
| 0.21 - 0.40 | Fair |
| 0.41 - 0.60 | Moderate |
| 0.61 - 0.80 | Substantial |
| 0.81 - 1.00 | Almost perfect |

---

## 7.6 Regression Metrics (Recap)

| Metric | Formula | Interpretation | Sensitivity to Outliers |
|--------|---------|---------------|:---:|
| **MAE** | $\frac{1}{n}\sum\|y_i - \hat{y}_i\|$ | Average absolute error | Low |
| **MSE** | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ | Average squared error | **High** |
| **RMSE** | $\sqrt{MSE}$ | Same units as target | High |
| **MAPE** | $\frac{100}{n}\sum\|\frac{y_i - \hat{y}_i}{y_i}\|$ | Percentage error | Problems when $y_i \approx 0$ |
| **$R^2$** | $1 - \frac{SS_{res}}{SS_{tot}}$ | Variance explained | Moderate |
| **Adj $R^2$** | Penalizes for features | Better for comparison | Moderate |

---

## 7.7 Handling Class Imbalance

### 7.7.1 The Problem

```
Balanced:                    Imbalanced:
Class A: ████████ (50%)      Class A: ████████████████ (99%)
Class B: ████████ (50%)      Class B: █ (1%)
```

With 99% class A, a model that always predicts A gets 99% accuracy. This is useless.

### 7.7.2 Data-Level Solutions

#### Oversampling the Minority Class

**Random Oversampling:** Duplicate random minority samples.
**Problem:** Exact copies → overfitting to specific minority examples.

**SMOTE (Synthetic Minority Over-sampling Technique):**
Creates **new synthetic** minority samples by interpolating between existing ones:
1. Pick a minority sample
2. Find its $k$ nearest minority neighbors
3. Create a new sample at a random point along the line connecting them

```
Original: ○         ○
SMOTE:    ○    ●    ○    (● = synthetic)
```

**ADASYN (Adaptive Synthetic Sampling):**
Like SMOTE but generates more synthetic samples in **harder-to-learn** regions (near the decision boundary).

#### Undersampling the Majority Class

**Random Undersampling:** Remove random majority samples.
**Problem:** Loses potentially useful data.

**Tomek Links:** Remove majority samples that are too close to minority samples (cleaning the boundary).

**NearMiss:** Keep only the majority samples that are closest to minority samples (most informative).

### 7.7.3 Algorithm-Level Solutions

#### Class Weights

Tell the model to **penalize mistakes on the minority class more heavily**:

```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(class_weight='balanced')
# Automatically adjusts weights inversely proportional to class frequencies
```

**Effect:** A false negative (missing minority) costs more than a false positive. The model becomes more cautious about missing minority cases.

#### Cost-Sensitive Learning

Explicitly define a **cost matrix** for different error types:

|  | Predict Fraud | Predict Legit |
|---|:---:|:---:|
| **Actually Fraud** | 0 (correct) | 1000 (missed fraud!) |
| **Actually Legit** | 10 (false alarm) | 0 (correct) |

The model minimizes expected cost instead of expected error.

### 7.7.4 Ensemble-Level Solutions

- **BalancedBagging:** Each bootstrap sample is balanced (undersample majority in each bag)
- **EasyEnsemble:** Train multiple models, each on a different undersampled majority subset

### 7.7.5 Threshold Tuning

Instead of using the default 0.5 threshold, **optimize the threshold** based on the business cost function or desired precision/recall balance.

```python
# Find threshold that maximizes F1 (or any metric you care about)
from sklearn.metrics import f1_score
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
```

> 🔑 **For imbalanced data: Always use PR AUC (not ROC AUC), always use F1/F2 (not accuracy), and always consider SMOTE + class weights + threshold tuning.**

---

## 7.8 Interview Questions

1. **What is a confusion matrix?** Explain TP, FP, TN, FN.
2. **When is accuracy a bad metric?** Give a concrete example.
3. **Explain precision vs recall.** When would you prioritize each?
4. **What is the precision-recall tradeoff?** How does the threshold affect it?
5. **What is the F1 score?** Why use harmonic mean instead of arithmetic mean?
6. **Explain the ROC curve and AUC.** What does AUC represent probabilistically?
7. **Why is PR AUC better than ROC AUC for imbalanced data?**
8. **What is log loss?** Why does it penalize confident wrong predictions heavily?
9. **What is model calibration?** How do you check and fix it?
10. **Explain macro, micro, and weighted averaging** for multi-class metrics.
11. **What is SMOTE?** How does it work?
12. **How do class weights help with imbalanced data?**
13. **How would you choose the right evaluation metric** for a medical diagnosis system?

---

*← Previous: Module 6 — Bias-Variance Tradeoff | Next: Module 8 — Tree-Based Models →*
