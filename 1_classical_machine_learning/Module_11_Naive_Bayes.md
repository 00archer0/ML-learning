# Module 11: Naive Bayes

---

> 📝 **Naive Bayes is deceptively simple — and surprisingly powerful.** It's fast, works with little data, and is the go-to algorithm for text classification. Understanding it deeply teaches you about generative models and Bayesian thinking.

---

## 11.1 Bayes' Theorem (Recap)

The foundation of Naive Bayes:

$$P(y|\mathbf{X}) = \frac{P(\mathbf{X}|y) \cdot P(y)}{P(\mathbf{X})}$$

For classification, we want the class $y$ that **maximizes the posterior**:

$$\hat{y} = \arg\max_y P(y|\mathbf{X}) = \arg\max_y P(\mathbf{X}|y) \cdot P(y)$$

(We can drop $P(\mathbf{X})$ because it's the same for all classes.)

**The challenge:** Computing $P(\mathbf{X}|y) = P(x_1, x_2, \ldots, x_p | y)$ requires knowing the joint distribution of all features given each class. With continuous features, this is essentially impossible to estimate without **exponentially many** data points.

---

## 11.2 The "Naive" Conditional Independence Assumption

**The key simplification:** Assume all features are **conditionally independent** given the class:

$$P(\mathbf{X}|y) = P(x_1|y) \cdot P(x_2|y) \cdot \ldots \cdot P(x_p|y) = \prod_{j=1}^{p} P(x_j|y)$$

**This is a strong (and usually wrong) assumption.** In reality, features are almost always correlated. But it makes the math tractable:

$$\hat{y} = \arg\max_y P(y) \prod_{j=1}^{p} P(x_j|y)$$

In log form (to avoid numerical underflow from multiplying many small probabilities):

$$\hat{y} = \arg\max_y \left[\log P(y) + \sum_{j=1}^{p} \log P(x_j|y)\right]$$

Now we only need to estimate **one-dimensional distributions** $P(x_j|y)$ for each feature-class pair — much easier!

---

## 11.3 Variants of Naive Bayes

The variants differ in **what distribution they assume for $P(x_j|y)$**:

### 11.3.1 Gaussian Naive Bayes

**Assumption:** Each feature follows a **Normal (Gaussian) distribution** within each class:

$$P(x_j|y=k) = \frac{1}{\sqrt{2\pi\sigma_{jk}^2}} \exp\left(-\frac{(x_j - \mu_{jk})^2}{2\sigma_{jk}^2}\right)$$

**Parameters to estimate:** Mean $\mu_{jk}$ and variance $\sigma_{jk}^2$ for each feature $j$ in each class $k$. Simply compute these from the training data.

**When to use:** **Continuous features** that are roughly normally distributed.

**Example:** Classifying flowers by petal length and width (Iris dataset). Each feature is approximately Gaussian within each species.

### 11.3.2 Multinomial Naive Bayes

**Assumption:** Features are **counts or frequencies** that follow a multinomial distribution.

$$P(\mathbf{x}|y=k) \propto \prod_{j=1}^{p} \theta_{jk}^{x_j}$$

Where $\theta_{jk}$ is the probability of feature $j$ in class $k$, estimated as:

$$\theta_{jk} = \frac{\text{count of feature } j \text{ in class } k}{\text{total count in class } k}$$

**When to use:** **Text classification** where features are word counts (Bag of Words) or TF-IDF scores.

**Example — Spam Detection:**
- Compute word frequencies in spam and non-spam emails
- For a new email, compute $P(\text{spam}) \times \prod P(\text{word}_j|\text{spam})$ vs. $P(\text{not spam}) \times \prod P(\text{word}_j|\text{not spam})$
- Predict the class with higher probability

### 11.3.3 Bernoulli Naive Bayes

**Assumption:** Features are **binary** (0 or 1 — presence/absence).

$$P(x_j|y=k) = \theta_{jk}^{x_j} (1 - \theta_{jk})^{1-x_j}$$

**When to use:** Binary feature data, such as whether specific words appear in a document (vs. how many times they appear).

**Key difference from Multinomial:** Bernoulli explicitly models the **absence** of features (a word NOT appearing is evidence too). Multinomial only models presence.

### 11.3.4 Complement Naive Bayes

**Problem:** Standard Multinomial NB is biased when classes are **imbalanced** — it over-estimates the likelihood of the majority class.

**Solution:** Complement NB estimates parameters using data from the **complement** (all classes except $k$):

$$\hat{\theta}_{jk} = \frac{\text{count of feature } j \text{ in NOT class } k}{\text{total count in NOT class } k}$$

**When to use:** Imbalanced text classification. Often outperforms standard Multinomial NB.

---

## 11.4 Laplace Smoothing

### The Zero-Probability Problem

If a word **never appears** in the training data for a class, its probability estimate is 0:

$$P(\text{"lottery"}|\text{not spam}) = 0$$

Since we multiply probabilities, **a single zero kills the entire product** — the posterior becomes 0 regardless of other evidence!

### The Fix: Additive (Laplace) Smoothing

Add a small constant $\alpha$ (typically 1) to all counts:

$$\theta_{jk} = \frac{\text{count}_{jk} + \alpha}{\text{total count}_k + \alpha \cdot p}$$

Where $p$ = number of features (vocabulary size).

- $\alpha = 1$: **Laplace smoothing** (add 1 to each count)
- $\alpha = 0$: No smoothing (risk of zero probabilities)
- $\alpha < 1$: **Lidstone smoothing** (less aggressive)

> 🔑 **Always use Laplace smoothing.** It's the default in sklearn ($\alpha = 1$) and prevents the catastrophic zero-probability problem.

---

## 11.5 Why Naive Bayes Works Despite Violated Assumptions

The conditional independence assumption is **almost always violated**. Yet Naive Bayes often performs **surprisingly well**. Why?

### Reason 1: Classification Doesn't Need Correct Probabilities

Naive Bayes only needs to get the **ranking** right — which class has the highest posterior. Even if the actual probability values are wrong, the ranking can still be correct.

The decision boundary is all that matters, not the exact probabilities.

### Reason 2: Errors Cancel Out

When features are positively correlated:
- The probability of seeing them together is **overestimated** (because NB treats them as independent)
- But this overestimation happens **equally** for all classes
- So the relative ranking of classes is preserved

### Reason 3: It Works as a Low-Variance Model

Naive Bayes has very **few parameters** (means and variances, or word counts per class). With limited data, a model with fewer parameters and higher bias (Naive Bayes) can outperform a model with lower bias but higher variance (Logistic Regression).

> 🔑 **Naive Bayes gives biased probability estimates but often correct classifications.** If you need calibrated probabilities, don't rely on Naive Bayes — use calibration techniques.

---

## 11.6 When Naive Bayes Outperforms Complex Models

| Scenario | Why NB Wins |
|----------|-------------|
| **Very small training data** | Few parameters → low variance → doesn't overfit |
| **Very high-dimensional, sparse data** (text) | Handles high dimensionality naturally |
| **Real-time classification** | Extremely fast prediction |
| **Many classes** | Scales linearly with number of classes |
| **Features are roughly independent** | Assumption is approximately met |

---

## 11.7 Practical Use Cases

| Application | NB Variant | Why |
|-------------|-----------|-----|
| **Spam Detection** | Multinomial | Word counts in emails |
| **Sentiment Analysis** | Multinomial or Bernoulli | Text classification |
| **Document Classification** | Multinomial | TF-IDF features |
| **Medical Diagnosis** | Gaussian | Continuous test measurements |
| **Real-Time Classification** | Any | Extremely fast — $O(p)$ prediction |

---

## 11.8 Naive Bayes vs Logistic Regression

| | **Naive Bayes** | **Logistic Regression** |
|---|---|---|
| **Type** | Generative | Discriminative |
| **Assumption** | Conditional independence | None on features |
| **Training** | Compute counts/statistics | Gradient descent (iterative) |
| **Speed** | Very fast (one pass) | Slower |
| **Small data** | Often better | May overfit |
| **Large data** | LR catches up and surpasses | Better asymptotically |
| **Probabilities** | Often poorly calibrated | Well-calibrated |
| **Correlated features** | Handles poorly | Handles well |

> 🔑 **As a rough rule:** Naive Bayes with small data, Logistic Regression with more data. For text, start with NB as a baseline, then try LR.

---

## 11.9 Interview Questions

1. **How does Naive Bayes classify?** Walk through the math.
2. **What is the "naive" assumption?** Why is it usually violated?
3. **Why does Naive Bayes still work well despite the violated assumption?**
4. **Compare Gaussian, Multinomial, and Bernoulli Naive Bayes.** When to use each?
5. **What is Laplace smoothing?** Why is it necessary?
6. **When would Naive Bayes outperform Logistic Regression?**
7. **Is Naive Bayes a generative or discriminative model?** Explain the difference.
8. **What are the probabilities that Naive Bayes needs to estimate?**

---

*← Previous: Module 10 — KNN | Next: Module 12 — Unsupervised Learning: Clustering →*
