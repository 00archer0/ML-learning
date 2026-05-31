# Module 3: Data Preprocessing & Feature Engineering

---

> 📝 **Why this is the most important module:** Data scientists spend **60–80% of their time** on data preprocessing and feature engineering. A great model on bad data will always lose to an average model on great data. This module teaches you how to transform raw, messy data into clean, informative features.

> 🔑 **The golden rule:** Garbage In = Garbage Out. No algorithm can save you from bad data.

---

## 🗺️ The End-to-End Data Preprocessing Journey

Before any model sees your data, it must go through a systematic cleaning and transformation pipeline:

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ Phase 1: EDA     │ ──> │ Phase 2: Missing  │ ──> │ Phase 3: Outlier │ ──> │ Phase 4: Feature │
│ (Explore Data)   │     │ Values Treatment  │     │ Detection/Fix    │     │ Scaling          │
└──────────────────┘     └──────────────────┘     └──────────────────┘     └──────────────────┘
                                                                                    │
                                                                                    ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ Phase 7: Feature │ <── │ Phase 6: Feature │ <── │ Phase 5: Encode  │
│ Selection        │     │ Engineering      │     │ Categoricals     │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

---

### Phase 1: Exploratory Data Analysis (EDA) — Your First Date with the Data

Before cleaning, transforming, or modeling anything, you need to **understand** what you're working with. EDA is about asking questions, spotting problems, and identifying patterns.

#### 1.1 The EDA Checklist

Every time you get a new dataset, run through this list:

```
1. ✅ What is the shape? (rows, columns)
2. ✅ What are the data types? (int, float, string, datetime)
3. ✅ Are there missing values? How many? Where?
4. ✅ What are the summary statistics? (mean, median, std, min, max)
5. ✅ What do the distributions look like? (histograms)
6. ✅ Are there outliers? (box plots)
7. ✅ How are features correlated? (correlation heatmap)
8. ✅ Is the target balanced? (for classification problems)
```

---

#### 1.2 Summary Statistics

##### Measures of Central Tendency (Where is the center?):

| Statistic | What It Tells You | When to Use |
|:---|:---|:---|
| **Mean** | The average value | When data is symmetric, no extreme outliers |
| **Median** | The middle value (50th percentile) | When data is skewed or has outliers (much more robust!) |
| **Mode** | The most frequent value | For categorical data or identifying peaks |

**Quick tip:** When mean ≠ median, your data is skewed. Mean > Median = right-skewed (e.g., income data). Mean < Median = left-skewed.

##### Measures of Spread (How spread out is the data?):

| Statistic | What It Measures |
|:---|:---|
| **Variance / Std Dev** | Average squared deviation from the mean |
| **Range** | Max − Min (very sensitive to outliers) |
| **IQR** ($Q_3 - Q_1$) | Spread of the middle 50% (robust to outliers) |

##### Measures of Shape:
* **Skewness:** Measures asymmetry. Skewness > 0 = long right tail. Skewness < 0 = long left tail.
* **Kurtosis:** Measures "tailedness." High kurtosis = more outliers than a Normal distribution.

> 🗣️ **How to explain in an interview:**
> *"In EDA, I start by checking shape, data types, and missing values. Then I compute summary statistics — mean, median, standard deviation, skewness, and kurtosis. If skewness is high, I'll consider log or Box-Cox transforms. If kurtosis is high, I'll expect more outliers and plan treatment accordingly."*

---

#### 1.3 Correlation Analysis

Correlation tells you how features relate to each other and to the target.

| Type | What It Captures | When to Use |
|:---|:---|:---|
| **Pearson ($r$)** | Linear relationships | Both continuous, no outliers |
| **Spearman ($\rho_s$)** | Monotonic relationships (not just linear) | Ordinal data, non-linear but monotonic |
| **Kendall ($\tau$)** | Monotonic relationships | Small samples, many tied values |
| **Mutual Information** | Any dependency (including non-linear) | When relationships are non-monotonic |

> 🔑 **Practical tip:** If two features have correlation > 0.9, consider removing one — they carry nearly identical information and can cause multicollinearity in linear models.

---

### Phase 2: Missing Value Treatment

Missing data is everywhere in real-world datasets. Handling it correctly is crucial because most ML algorithms can't handle missing values, and wrong handling introduces **bias** or **data leakage**.

#### 2.1 Types of Missing Data — Why Data is Missing Matters!

| Type | What It Means | Example | Danger Level |
|:---|:---|:---|:---:|
| **MCAR** (Missing Completely At Random) | Missingness is totally random, unrelated to any data | A lab tech drops random test tubes | ✅ Safe |
| **MAR** (Missing At Random) | Missingness depends on *other observed* variables | Men skip a depression survey question more often | ⚠️ Moderate |
| **MNAR** (Missing Not At Random) | Missingness depends on *the missing value itself* | Rich people don't report their income | ❌ Dangerous |

> 🗣️ **How to explain in an interview:**
> *"Before imputing, I identify why data is missing. If MCAR, simple deletion is safe. If MAR, I use imputation conditioned on observed variables. If MNAR, it's the most dangerous because the missingness is informative — no simple imputation can fully fix it, and domain expertise is needed."*

---

#### 2.2 Imputation Methods

| Method | How It Works | Best For |
|:---|:---|:---|
| **Mean/Median** | Fill with the column's average or middle value | Quick, simple — use median for skewed data |
| **Mode** | Fill with the most common value | Categorical features |
| **KNN Imputation** | Find the $K$ most similar rows and average their values | When features are correlated; considers relationships |
| **MICE** (Iterative Imputation) | Iteratively build regression models to predict each missing feature from the rest | State-of-the-art when features have complex relationships |

> ⚠️ **Critical rule:** Always compute imputation statistics (mean, median) from the **training set only**. Never use the test set — that's **data leakage**!

#### 2.3 Missing Indicator Features

A powerful trick: create a **binary flag column** that says "this value was originally missing."

```
Original:  [5.2, NaN, 3.1, NaN, 7.8]
Imputed:   [5.2, 5.4, 3.1, 5.4, 7.8]    ← (mean imputed)
Indicator: [  0,   1,   0,   1,   0]     ← NEW feature: was_missing
```

**Why?** Sometimes the *fact* that data is missing is itself informative. For example, if "income" is missing, it might mean the person refused to answer, which correlates with the target.

> 🗣️ **How to explain in an interview:**
> *"I handle missing values by first diagnosing the mechanism — MCAR, MAR, or MNAR. For imputation, I typically use median for skewed numerical features and mode for categoricals. For complex relationships, I use MICE or KNN imputation. I also add a binary missing indicator feature because the fact that data is missing can itself be predictive. Critically, I always fit imputation statistics on the training set only to prevent data leakage."*

---

### Phase 3: Outlier Detection & Treatment

An **outlier** is a data point that is significantly different from others. It can be **genuine** (a billionaire's income — keep it) or **erroneous** (age = 999 — fix or remove it).

#### 3.1 Detection Methods

| Method | How It Works | Strength |
|:---|:---|:---|
| **Z-Score** | Flag if $\|z\| > 3$ (more than 3 std devs from mean) | Simple, but the mean/std are themselves affected by outliers |
| **Modified Z-Score (MAD)** | Uses median instead of mean — robust to outliers | Better than Z-Score for data with extreme values |
| **IQR Method** | Flag if below $Q_1 - 1.5 \times \text{IQR}$ or above $Q_3 + 1.5 \times \text{IQR}$ | What box plots use. No distribution assumptions |
| **Isolation Forest** | Randomly splits data; outliers are isolated in fewer splits | Works in high dimensions, very effective |
| **Local Outlier Factor (LOF)** | Compares a point's density to its neighbors' density | Detects outliers in datasets with multiple clusters |

#### 3.2 Treatment — What to Do After Finding Outliers

| Treatment | When to Use |
|:---|:---|
| **Remove** | Clearly erroneous data (age = −5, temperature = 9999°C) |
| **Winsorize / Cap** | Want to keep the data but reduce its influence (cap at 1st/99th percentile) |
| **Transform** | Genuine extreme values (income, population) — use log or sqrt |
| **Keep as-is** | Tree-based models (they're robust to outliers — they split, not scale) |

> 🔑 **Key rule:** Linear models, KNN, SVM, and K-Means are **sensitive** to outliers → treat them. Tree-based models (Random Forest, XGBoost) are **robust** → usually leave them.

> 🗣️ **How to explain in an interview:**
> *"I detect outliers using the IQR method or Isolation Forest. The treatment depends on the model: for linear models, KNN, and SVM, which are sensitive to outliers, I apply capping at the 1st and 99th percentiles or log transforms. For tree-based models like XGBoost, outliers don't affect performance significantly because trees split on thresholds rather than computing distances, so I typically leave them."*

---

### Phase 4: Feature Scaling & Normalization

Different features often have **wildly different scales** (e.g., Income: \$20K–500K vs. Age: 18–90). Models that use **distances or gradients** will be dominated by features with larger numbers.

#### 4.1 Scaling Methods

| Method | Formula | Best For |
|:---|:---|:---|
| **StandardScaler** (Z-Score) | $x' = \frac{x - \mu}{\sigma}$ → mean=0, std=1 | General-purpose default. Required for regularization (Ridge, Lasso) |
| **MinMaxScaler** | $x' = \frac{x - x_{min}}{x_{max} - x_{min}}$ → range [0, 1] | Neural networks, bounded ranges. Sensitive to outliers! |
| **RobustScaler** | $x' = \frac{x - \text{median}}{\text{IQR}}$ | When outliers exist — uses median/IQR instead of mean/std |
| **MaxAbsScaler** | $x' = \frac{x}{\|x_{max}\|}$ → range [−1, 1] | Sparse data (preserves zeros) |

#### 4.2 Power Transforms (Making Data More Gaussian-Shaped)

| Transform | When to Use |
|:---|:---|
| **Log** $\log(x+1)$ | Right-skewed data with positive values (income, counts) |
| **Square Root** $\sqrt{x}$ | Count data, moderately skewed |
| **Box-Cox** | Strictly positive data. Automatically finds the best transformation |
| **Yeo-Johnson** | Works with zeros and negatives too |

#### 4.3 Which Models Need Scaling?

This is a **critical interview topic:**

| Model Type | Needs Scaling? | Why |
|:---|:---:|:---|
| **SVM, KNN, K-Means, PCA** | ✅ **Critical!** | Distance-based — unscaled features dominate |
| **Linear/Logistic Regression (with regularization)** | ✅ Yes | Regularization penalizes large weights; features must be comparable |
| **Neural Networks** | ✅ Yes | Gradient descent converges faster with scaled inputs |
| **Decision Trees, Random Forest, XGBoost** | ❌ No | Split-based — scale doesn't affect split points |
| **Naive Bayes** | ❌ No | Uses probabilities, not distances |

> 🔑 **Rule of thumb:** If the model uses **distances or gradients** → scale. If it uses **splits** (trees) → don't bother.

> ⚠️ **Critical:** Always **fit** the scaler on **training data only**, then **transform** both train and test. Never fit on the full dataset!

```python
# CORRECT ✅
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Uses TRAINING stats

# WRONG ❌
scaler.fit(X_all)  # Leaks test info into training!
```

> 🗣️ **How to explain in an interview:**
> *"Feature scaling is critical for distance-based models like SVM, KNN, and K-Means, and for gradient-based models like neural networks and regularized linear models. I use StandardScaler as the default, switching to RobustScaler when outliers are present. Tree-based models don't need scaling because they make binary threshold splits that are scale-invariant. I always fit the scaler on training data only to prevent data leakage."*

---

### Phase 5: Encoding Categorical Variables

ML models work with **numbers**, not text. Categorical variables like "color = red/blue/green" must be converted to numerical form.

#### 5.1 Encoding Methods

| Method | How It Works | Best For | Watch Out |
|:---|:---|:---|:---|
| **Label Encoding** | Assign integers: Red=0, Blue=1, Green=2 | **Ordinal** categories only (Small < Medium < Large) | Implies false ordering for nominal data! |
| **One-Hot Encoding (OHE)** | Create a binary column per category | **Nominal** categories — the safe default | Explodes with many categories; drop one column for linear models |
| **Target / Mean Encoding** | Replace category with the mean of the target for that category | **High-cardinality** features (zip codes, product IDs) | **Data leakage risk!** Use cross-validated encoding |
| **Frequency Encoding** | Replace category with its count/proportion | When frequency itself is predictive | Different categories with same count collide |
| **Binary Encoding** | Label encode → convert to binary → one column per bit | Medium-cardinality (100 categories → 7 columns) | Introduces some artificial structure |

> ⚠️ **For linear models, never use label encoding for nominal features** — the model will treat the arbitrary numbers as meaningful distances. Tree-based models are fine with label encoding because they only make threshold splits.

> 🗣️ **How to explain in an interview:**
> *"For nominal categories, I use one-hot encoding as the default, dropping one column to avoid multicollinearity in linear models. For ordinal categories, I use label encoding to preserve the natural order. For high-cardinality features with hundreds of categories, one-hot encoding creates too many columns, so I use target encoding with cross-validation to prevent data leakage, or frequency encoding if the count itself is predictive."*

---

### Phase 6: Feature Engineering — The Art of Creating Powerful Features

Feature engineering is **creating new features** from existing ones to better capture the underlying patterns. This is often the **highest-impact** activity in any ML project.

> 🔑 **"Applied machine learning is basically feature engineering."** — Andrew Ng

#### 6.1 Domain-Based Feature Creation

Use **business knowledge** to create features that capture meaningful relationships:
* **Real estate:** `price_per_sqft = price / area`
* **E-commerce:** `days_since_last_purchase` (recency), `total_purchases_last_30_days` (frequency)
* **Finance:** `debt_to_income_ratio = total_debt / income`
* **Healthcare:** `BMI = weight / height²`

#### 6.2 Polynomial Features & Interaction Terms

* **Polynomial features:** Add $x^2, x^3$ to let linear models capture curves.
* **Interaction terms:** Add $x_1 \times x_2$ to capture how features interact.

> ⚠️ With $d$ features, degree-2 polynomials create $O(d^2)$ features. Use with regularization!

#### 6.3 Date/Time Feature Extraction

From a timestamp `"2024-03-15 14:30:00"`, extract:
* year, month, day, day_of_week, hour, is_weekend, is_holiday, quarter, season
* **Cyclical encoding** for periodic features: $x_{sin} = \sin(2\pi x / \text{period})$, $x_{cos} = \cos(2\pi x / \text{period})$ — so January and December are treated as neighbors.

#### 6.4 Text Feature Extraction

* **Bag of Words (Count Vectorizer):** Count word frequencies per document.
* **TF-IDF:** Like Bag of Words, but down-weights common words like "the" and "is":
  $$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\frac{N}{\text{DF}(t)}$$

#### 6.5 Aggregation Features

When data has natural groupings (customer ID, store ID), compute group-level statistics:
```python
# Per customer:
total_transactions = count
avg_order_value = mean
max_order_value = max
days_between_purchases = diff().mean()
```

> 🗣️ **How to explain in an interview:**
> *"Feature engineering is the most impactful step in an ML pipeline. I focus on domain-specific features like ratios and rates, interaction terms for capturing synergies between features, cyclical sin/cos encoding for periodic time features, and TF-IDF for text data. For tabular data with grouping keys, aggregation features like mean, max, and standard deviation per group are extremely powerful."*

---

### Phase 7: Feature Selection — Picking the Most Useful Features

Not all features are useful. Irrelevant or redundant features increase overfitting, slow down training, and hurt performance.

#### 7.1 Three Approaches to Feature Selection

| Approach | How It Works | Speed | Accuracy |
|:---|:---|:---:|:---:|
| **Filter Methods** | Score each feature independently using statistics (Correlation, Chi-square, Mutual Information, ANOVA) | 🚀 Fast | ⚠️ Misses interactions |
| **Wrapper Methods** | Try different feature subsets and measure model performance (Forward Selection, Backward Elimination, RFE) | 🐌 Slow | ✅ High |
| **Embedded Methods** | Feature selection is built into training (Lasso's $L_1$ sparsity, Tree-based feature importance) | ⚡ Balanced | ✅ High |

#### 7.2 Key Filter Methods

* **Variance Threshold:** Remove features that are nearly constant (no information).
* **Correlation with Target:** Keep features highly correlated with the target.
* **Chi-Square ($\chi^2$):** Tests independence between categorical features and target. Higher $\chi^2$ = stronger relationship.
* **Mutual Information:** Captures non-linear dependencies (better than correlation).
* **ANOVA F-test:** Tests if a continuous feature differs significantly across target classes.

#### 7.3 Key Wrapper Methods

* **Forward Selection:** Start empty, add the best feature one at a time.
* **Backward Elimination:** Start with all features, remove the least useful one at a time.
* **RFE (Recursive Feature Elimination):** Train the model, remove the weakest feature, repeat.

#### 7.4 Key Embedded Methods

* **Lasso ($L_1$):** Drives coefficients to exactly zero → automatic feature selection.
* **Tree-Based Importance:** Random Forest and XGBoost compute feature importance during training.
  * **Mean Decrease in Impurity (MDI):** How much each feature reduces Gini/entropy across all splits. ⚠️ Biased toward high-cardinality features!
  * **Permutation Importance:** Shuffle a feature and measure performance drop. More reliable than MDI.

#### 7.5 Feature Selection vs. Feature Extraction

| | **Feature Selection** | **Feature Extraction** |
|:---|:---|:---|
| **What** | Choose a subset of original features | Create new features as combinations of originals |
| **Examples** | Lasso, RFE, Mutual Information | PCA, LDA, Autoencoders |
| **Interpretability** | ✅ High — features are original | ❌ Low — new features are abstract |
| **When** | Need interpretability, fewer features | Need dimensionality reduction, many features |

> 🗣️ **How to explain in an interview:**
> *"I use a combination of feature selection methods. First, I apply filter methods like variance threshold and mutual information for quick screening. Then I use embedded methods — Lasso for linear models, which automatically zeros out irrelevant features, and permutation importance for tree-based models, which is more reliable than mean decrease in impurity because MDI is biased toward high-cardinality features. Wrapper methods like RFE are more accurate but computationally expensive, so I use them when the feature set is manageable."*

---

### Phase 8: High-Yield Interview Prep Questions

#### Q1: What are MCAR, MAR, and MNAR?
> *"MCAR means missingness is completely random, unrelated to any data. MAR means missingness depends on other observed variables but not the missing value itself. MNAR means missingness depends on the missing value itself — the most dangerous scenario. For example, rich people not reporting income is MNAR because the missingness depends on the income value, which is the variable that's missing."*

#### Q2: Why must you fit the scaler on training data only?
> *"If you fit the scaler on the entire dataset including the test set, the training data's scaling parameters will be influenced by test set statistics. This is data leakage — the model indirectly sees test set information during training, leading to overly optimistic performance estimates that won't hold in production."*

#### Q3: Which models require feature scaling and which don't?
> *"Distance-based models like KNN, SVM, and K-Means require scaling because unscaled features with larger numeric ranges will dominate distance calculations. Gradient-based models like neural networks and regularized linear models also benefit from scaling for faster convergence. Tree-based models like Random Forest and XGBoost don't need scaling because they make binary threshold splits that are invariant to feature scale."*

#### Q4: How would you encode a categorical feature with 1000 categories?
> *"One-hot encoding would create 1000 columns, which is impractical. I would use target encoding with cross-validation to prevent leakage, frequency encoding if the count is predictive, or binary encoding which reduces 1000 categories to just 10 columns. For tree-based models like CatBoost, I could use its native categorical handling. For deep learning, I would use learned embeddings."*

#### Q5: What is Permutation Importance and why is it better than MDI?
> *"Permutation importance measures a feature's importance by shuffling it randomly and measuring how much model performance drops. Unlike mean decrease in impurity (MDI), which is biased toward high-cardinality features and can make random ID columns look important, permutation importance is model-agnostic and provides an unbiased estimate of true feature importance."*

#### Q6: Explain feature engineering with a house price prediction example.
> *"For house price prediction, I would engineer features like price_per_sqft (price divided by area), age_of_house (current year minus year_built), distance_to_city_center (using coordinates), total_rooms (bedrooms plus bathrooms), and has_renovation (binary flag from renovation_year). I would also add interaction terms like sqft times neighborhood_quality, and extract time features from listing_date like month and day_of_week to capture seasonal patterns."*

---

*← Previous: Module 2 — Mathematics for ML | Next: Module 4 — Linear Models (Regression) →*
