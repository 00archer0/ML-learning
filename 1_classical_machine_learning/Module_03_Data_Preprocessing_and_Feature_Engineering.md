# Module 3: Data Preprocessing & Feature Engineering

---

> 📝 **Why this is the most important module:** Data scientists spend **60-80% of their time** on data preprocessing and feature engineering. A great model on bad data will always lose to an average model on great data. This module teaches you how to transform raw, messy data into clean, informative features that models can learn from effectively.

> 🔑 **The golden rule:** Garbage In = Garbage Out. No algorithm can save you from bad data.

---

## 3.1 Exploratory Data Analysis (EDA)

**EDA is your first date with the data.** Before you clean, transform, or model anything, you need to **understand** what you're working with. EDA is about asking questions, spotting patterns, and identifying problems.

### The EDA Checklist

Every time you get a new dataset, follow this checklist:

```
1. ✅ What is the shape? (rows, columns)
2. ✅ What are the data types? (int, float, string, datetime)
3. ✅ Are there missing values? How many? Where?
4. ✅ What are the summary statistics?
5. ✅ What do the distributions look like?
6. ✅ Are there outliers?
7. ✅ How are features correlated?
8. ✅ Is the target balanced (for classification)?
```

---

### 3.1.1 Summary Statistics

Summary statistics give you a **numerical snapshot** of each feature.

#### Measures of Central Tendency

| Statistic | What it measures | Formula | When to use |
|-----------|-----------------|---------|-------------|
| **Mean** | Average value | $\bar{x} = \frac{1}{n}\sum x_i$ | When data is symmetric, no extreme outliers |
| **Median** | Middle value (50th percentile) | Middle value when sorted | When data is skewed or has outliers (robust!) |
| **Mode** | Most frequent value | Most common value | For categorical data, or identifying peaks |

**When mean ≠ median, the distribution is skewed:**
- Mean > Median → Right-skewed (pulled by large values), e.g., income data
- Mean < Median → Left-skewed (pulled by small values), e.g., age at retirement
- Mean ≈ Median → Approximately symmetric

#### Measures of Spread

| Statistic | What it measures | Notes |
|-----------|-----------------|-------|
| **Variance** | Average squared deviation from mean | $\sigma^2 = \frac{1}{n}\sum(x_i - \bar{x})^2$ |
| **Standard Deviation** | Square root of variance | $\sigma$ — same units as data |
| **Range** | Max - Min | Sensitive to outliers |
| **IQR** | $Q_3 - Q_1$ (75th - 25th percentile) | Robust to outliers |

#### Measures of Shape

**Skewness** — measures asymmetry of the distribution:

$$\text{Skewness} = \frac{1}{n}\sum\left(\frac{x_i - \bar{x}}{\sigma}\right)^3$$

| Value | Meaning | Visual |
|:---:|:---|:---:|
| $= 0$ | Symmetric | ⟨∧⟩ |
| $> 0$ | Right-skewed (long right tail) | ⟨∧—→ |
| $< 0$ | Left-skewed (long left tail) | ←—∧⟩ |

**Kurtosis** — measures the "tailedness" of the distribution:

$$\text{Kurtosis} = \frac{1}{n}\sum\left(\frac{x_i - \bar{x}}{\sigma}\right)^4$$

| Value | Meaning | Implication |
|:---:|:---|:---|
| $= 3$ (or excess = 0) | **Mesokurtic** (Normal) | Normal-like tails |
| $> 3$ (excess > 0) | **Leptokurtic** (heavy tails) | More outliers than Normal |
| $< 3$ (excess < 0) | **Platykurtic** (light tails) | Fewer outliers than Normal |

**Why these matter in ML:**
- Skewed features can hurt models that assume normality (Linear Regression, LDA, Gaussian Naive Bayes)
- High kurtosis means more outliers → may need outlier treatment
- Log transform or Box-Cox transform can fix skewness

---

### 3.1.2 Distribution Analysis

Visualize the distribution of each feature:

**Histograms** — show the frequency distribution of continuous variables
- Look for: Normality, skewness, multimodality (multiple peaks), outliers

**Box Plots** — show median, quartiles, and outliers in one compact visual
```
Outliers     ○     ○
              │
    Max ──────┤
              │
    Q3  ──────┤─────┐
              │     │  IQR
    Median ───┤─────│── (50th percentile)
              │     │
    Q1  ──────┤─────┘
              │
    Min ──────┤
              │
Outliers     ○
```

An outlier in a box plot = any point beyond $Q_1 - 1.5 \times IQR$ or $Q_3 + 1.5 \times IQR$.

**Violin Plots** — combine box plots with density plots (show the shape of distribution). More informative than box plots, especially for comparing multiple groups.

---

### 3.1.3 Correlation Analysis

Correlation tells you how features relate to each other and to the target.

#### Pearson Correlation ($r$)
Measures **linear** relationship between two continuous variables.

$$r = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum(x_i - \bar{x})^2 \sum(y_i - \bar{y})^2}}$$

- Range: $[-1, +1]$
- Assumes: Linear relationship, continuous variables, no extreme outliers
- **Limitation:** Misses non-linear relationships entirely. $Y = X^2$ could have $r \approx 0$!

#### Spearman Rank Correlation ($\rho_s$)
Measures **monotonic** relationship (not necessarily linear). Computed on **ranks** instead of raw values.

- More robust to outliers than Pearson
- Can capture non-linear but monotonic relationships (e.g., exponential growth)
- Use when: Data is ordinal, or the relationship is non-linear but monotonic

#### Kendall's Tau ($\tau$)
Another rank-based correlation. More robust than Spearman for small samples or many tied values.

**When to use which:**

| Scenario | Use |
|----------|-----|
| Both continuous, linear relationship, no outliers | Pearson |
| Continuous but non-linear monotonic, or outliers exist | Spearman |
| Ordinal data or small samples | Kendall |
| Relationship is non-monotonic (e.g., U-shaped) | None of these — use Mutual Information |

---

### 3.1.4 Pair Plots & Heatmaps

**Pair Plots** (Seaborn's `pairplot`): A grid of scatter plots showing every pair of features. Diagonal shows each feature's distribution. Essential for spotting:
- Linear relationships
- Clusters in data
- Outliers
- Non-linear patterns

**Correlation Heatmap** (Seaborn's `heatmap`): A colored matrix showing correlations between all pairs of features. 
- Look for highly correlated features (potential multicollinearity)
- Look for features highly correlated with the target (potentially important)
- Look for features with near-zero correlation with everything (potentially useless)

> 🔑 **Practical tip:** If two features have correlation > 0.9, consider removing one — they carry nearly identical information and can cause multicollinearity problems in linear models.

---

## 3.2 Missing Value Treatment

Missing data is ubiquitous in real-world datasets. Handling it correctly is crucial because:
1. Most ML algorithms can't handle missing values (exceptions: XGBoost, LightGBM, CatBoost)
2. Incorrect handling can introduce **bias** or **information leakage**
3. The right strategy depends on **why** the data is missing

### 3.2.1 Types of Missing Data

Understanding **why** data is missing determines how to handle it:

#### MCAR — Missing Completely At Random

**Definition:** The probability of a value being missing is **completely independent** of any data (observed or unobserved).

**Example:** A lab technician accidentally drops 5 random test tubes. The missingness has nothing to do with the data values.

**Implication:** Safest scenario. Removing missing rows doesn't introduce bias (but wastes data).

**Test:** Compare the distributions of other features between rows with and without missing values. If they're similar → likely MCAR.

#### MAR — Missing At Random

**Definition:** The probability of a value being missing depends on **other observed** variables, but not on the missing value itself.

**Example:** Men are less likely to fill out a depression survey question. The missingness depends on gender (observed), not on the depression score itself.

**Implication:** Can be handled by imputation that conditions on observed variables (e.g., impute separately for each gender group).

#### MNAR — Missing Not At Random

**Definition:** The probability of a value being missing depends on **the missing value itself**.

**Example:** People with very high income are less likely to report their income. The missingness depends on the actual income value (which is missing).

**Implication:** **Most dangerous.** No simple imputation can fully fix this. May require domain expertise, specialized models, or sensitivity analysis.

---

### 3.2.2 Deletion Methods

#### Listwise Deletion (Complete Case Analysis)

**What:** Remove entire rows that have any missing value.

**When OK:** 
- Missing data is MCAR
- Small percentage of rows affected (< 5%)
- You have plenty of data

**Problems:**
- Wastes data (especially if many columns have sparse missingness)
- Can introduce bias if data is MAR or MNAR
- Reduces statistical power

#### Pairwise Deletion

**What:** For each computation (e.g., correlation), use all available data for that specific pair of variables. Different computations use different subsets.

**When OK:** Computing correlations or covariance matrices.

**Problems:** Different statistics are computed on different subsets → inconsistencies possible.

---

### 3.2.3 Imputation Methods

Imputation = **filling in** missing values with reasonable estimates.

#### Simple Imputation

| Method | When to Use | Pros | Cons |
|--------|------------|------|------|
| **Mean** | Continuous, symmetric distribution | Simple, preserves mean | Reduces variance, distorts relationships |
| **Median** | Continuous, skewed distribution | Robust to outliers | Same as mean, but less distortion when skewed |
| **Mode** | Categorical features | Simple | Can introduce bias toward most frequent category |
| **Constant** | When missingness has a meaning | Can encode missingness explicitly | Arbitrary choice |

> ⚠️ **Critical warning:** When computing the mean/median for imputation, use **only the training set statistics**. Never compute on the full dataset (including test data) — this is **data leakage**.

#### KNN Imputation

**How it works:** For each sample with a missing value:
1. Find the $K$ most similar samples (using available features)
2. Fill the missing value with the mean (or mode) of those $K$ neighbors' values

**Pros:** Considers relationships between features. Can handle both numerical and categorical.
**Cons:** Computationally expensive. Sensitive to the choice of $K$ and distance metric. Requires feature scaling.

#### Iterative Imputation (MICE — Multiple Imputation by Chained Equations)

**How it works:**
1. Start with simple imputation (e.g., mean) for all missing values
2. For each feature with missing values:
   - Set its imputed values back to "missing"
   - Build a regression model using all other features to predict this one
   - Replace missing values with predictions
3. Repeat steps 2 for several iterations until values stabilize

**Pros:** Captures complex relationships between features. State-of-the-art for many scenarios.
**Cons:** Computationally expensive. Results can vary between runs. More complex to implement.

#### Regression Imputation

**How it works:** Build a regression model to predict the missing feature from other features.

Similar to MICE but done once per feature instead of iteratively.

### 3.2.4 Missing Indicator Features

**The trick:** Instead of (or in addition to) imputing, create a **binary indicator feature** that flags whether the original value was missing.

```
Original:  [5.2, NaN, 3.1, NaN, 7.8]
Imputed:   [5.2, 5.4, 3.1, 5.4, 7.8]    ← (mean imputed)
Indicator: [  0,   1,   0,   1,   0]     ← NEW feature: was_missing
```

**Why?** Sometimes the **fact** that data is missing contains information. For example, if "income" is missing, it might indicate the person refused to answer, which itself correlates with the target.

> 🔑 **Best practice:** For tree-based models (XGBoost, LightGBM), use the missing indicator approach — trees can learn to route missing values optimally. For linear models, impute + add indicator.

---

## 3.3 Outlier Detection & Treatment

An **outlier** is a data point that is **significantly different** from other observations. Outliers can be:
- **Genuine:** Real extreme values (e.g., a billionaire's income) → keep them, maybe transform
- **Erroneous:** Data entry mistakes (e.g., age = 999) → fix or remove them

### 3.3.1 Statistical Methods for Outlier Detection

#### Z-Score Method

$$z = \frac{x - \mu}{\sigma}$$

A data point is an outlier if $|z| > 3$ (more than 3 standard deviations from the mean).

**Problem:** The mean and standard deviation are themselves affected by outliers (chicken-and-egg problem). A single extreme outlier can inflate $\sigma$, making other outliers appear less extreme.

#### Modified Z-Score (MAD)

Uses the **Median Absolute Deviation** instead of mean and standard deviation:

$$\text{MAD} = \text{median}(|x_i - \text{median}(x)|)$$

$$\text{Modified Z-Score} = \frac{0.6745 (x_i - \text{median}(x))}{\text{MAD}}$$

A data point is an outlier if Modified Z-Score > 3.5.

**Why better:** Median and MAD are **robust** to outliers (unaffected by extreme values).

#### IQR Method

$$\text{IQR} = Q_3 - Q_1$$

Outlier boundaries:
- Lower: $Q_1 - 1.5 \times \text{IQR}$
- Upper: $Q_3 + 1.5 \times \text{IQR}$

Anything outside these boundaries is an outlier. This is what **box plots** use.

**Pros:** Simple, robust, doesn't assume any distribution.
**Cons:** Only detects univariate outliers (extreme in one feature). A point could be an outlier in the **multivariate** sense (unusual combination of normal-looking values) but not flagged by IQR.

---

### 3.3.2 Model-Based Methods

#### Isolation Forest

**Intuition:** Outliers are **easier to isolate** than normal points. If you randomly split the data, outliers end up alone in fewer splits.

**Algorithm:**
1. Randomly select a feature
2. Randomly select a split value between the feature's min and max
3. Repeat recursively (building a random tree)
4. Points that are isolated in fewer splits = anomalies

**Anomaly score** = average path length across many random trees. Shorter path = more likely an outlier.

**Pros:** Works well in high dimensions, efficient, no assumption about data distribution.

#### DBSCAN (Density-Based)

Points in low-density regions are labeled as noise/outliers. (More detail in Module 12 — Clustering.)

#### Local Outlier Factor (LOF)

**Intuition:** Compare the **local density** of a point to its neighbors. If a point's density is much lower than its neighbors' density, it's an outlier.

**LOF score:**
- $\approx 1$: Similar density to neighbors (normal)
- $\gg 1$: Much lower density than neighbors (outlier)

**Advantage:** Detects outliers in datasets with clusters of different densities.

---

### 3.3.3 Outlier Treatment

Once detected, what do you do?

| Treatment | When to Use | How |
|-----------|------------|-----|
| **Remove** | Clearly erroneous data (age = -5, temperature = 9999°C) | Drop the row or set to missing |
| **Winsorization** | Want to keep the data but reduce its influence | Replace outliers with the nearest non-outlier value (e.g., cap at 99th percentile) |
| **Capping** | Similar to winsorization | Set floor/ceiling values |
| **Transformation** | Genuine extreme values (income, population) | Log, square root, or Box-Cox transform to reduce skewness |
| **Keep as is** | Tree-based models (they're robust to outliers) | Don't touch them — trees split, not scale |

> 🔑 **Model-dependent decision:** 
> - **Linear models, KNN, SVM, K-Means**: Sensitive to outliers → treat them
> - **Tree-based models (Random Forest, XGBoost)**: Robust to outliers → usually leave them
> - **Neural networks**: Somewhat sensitive → scaling and normalization help

---

## 3.4 Feature Scaling & Normalization

Different features often have **wildly different scales**. For example:
- Income: $20,000 to $500,000
- Age: 18 to 90
- Number of rooms: 1 to 10

Models that use **distances or gradients** are heavily affected by scale. A feature with larger values will dominate simply because its numbers are bigger, not because it's more important.

### 3.4.1 StandardScaler (Z-Score Normalization)

$$x_{scaled} = \frac{x - \mu}{\sigma}$$

Transforms features to have **mean = 0** and **standard deviation = 1**.

**Interpretation:** "How many standard deviations away from the mean is this value?"

**When to use:** 
- When the model assumes normally distributed features (Linear Regression, LDA, Gaussian Naive Bayes)
- When using regularization (Ridge, Lasso) — regularization penalizes large weights, so features must be on the same scale
- General-purpose default scaling for most algorithms

### 3.4.2 MinMaxScaler

$$x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Rescales features to the range $[0, 1]$ (or any custom range $[a, b]$).

**When to use:**
- When you need values in a bounded range (e.g., image pixel values to [0, 1])
- Neural networks with sigmoid/tanh activations (inputs should be in similar ranges)
- When the distribution is NOT Gaussian

**Problem:** Very sensitive to outliers. A single extreme value will compress all other values into a tiny range.

### 3.4.3 RobustScaler

$$x_{scaled} = \frac{x - Q_2}{Q_3 - Q_1} = \frac{x - \text{median}}{\text{IQR}}$$

Uses **median** and **IQR** instead of mean and standard deviation.

**When to use:** When your data has **outliers** that you don't want to remove. RobustScaler is unaffected by extreme values.

### 3.4.4 MaxAbsScaler

$$x_{scaled} = \frac{x}{|x_{max}|}$$

Scales to the range $[-1, 1]$ without centering (preserves zeros). Useful for **sparse data** (where centering would destroy sparsity).

### 3.4.5 Power Transforms

These transforms make distributions more **Gaussian-like** (reducing skewness):

| Transform | Formula | When to Use |
|-----------|---------|-------------|
| **Log** | $x' = \log(x + 1)$ | Right-skewed data with positive values (income, counts) |
| **Square Root** | $x' = \sqrt{x}$ | Count data, moderately skewed |
| **Box-Cox** | $x' = \frac{x^\lambda - 1}{\lambda}$ | Strictly positive data. Finds optimal $\lambda$ automatically |
| **Yeo-Johnson** | Modified Box-Cox | Works with zero and negative values too |

**Box-Cox special cases:**
- $\lambda = 0$: Log transform
- $\lambda = 0.5$: Square root transform
- $\lambda = 1$: No transform (linear)
- $\lambda = -1$: Reciprocal transform

### 3.4.6 When Each Scaling Method is Required

This is a **critical** interview topic:

| Model Type | Scaling Needed? | Why |
|-----------|:-:|:---|
| **Linear Regression** | ✅ Recommended (with regularization) | Regularization penalizes large weights — features must be comparable |
| **Logistic Regression** | ✅ Yes (with regularization) | Same as above |
| **SVM** | ✅ **Critical!** | Depends on distances. Unscaled features will dominate |
| **KNN** | ✅ **Critical!** | Uses distances directly. Unscaled = broken |
| **K-Means** | ✅ **Critical!** | Distance-based clustering |
| **PCA** | ✅ **Critical!** | Maximizes variance — unscaled features with large values dominate |
| **Neural Networks** | ✅ Yes | Gradient descent converges faster with scaled features |
| **Decision Trees** | ❌ Not needed | Splits on individual features — scale doesn't matter |
| **Random Forest** | ❌ Not needed | Ensemble of trees — same reason |
| **XGBoost / LightGBM** | ❌ Not needed | Tree-based — inherently scale-invariant |
| **Naive Bayes** | ❌ Not needed | Uses probabilities, not distances |

> 🔑 **Rule of thumb:** If the model uses **distances** or **gradients** → scale your features. If the model uses **splits** (trees) → don't bother.

> ⚠️ **Critical:** Always **fit** the scaler on the **training data only**, then **transform** both training and test data using the training statistics. Never fit on the entire dataset — that's data leakage!

```
# CORRECT
scaler.fit(X_train)           # Learn mean/std from training data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)   # Use TRAINING mean/std

# WRONG ❌
scaler.fit(X_all)             # Leaks test info into training!
```

---

## 3.5 Encoding Categorical Variables

Machine learning models work with **numbers**, not text. Categorical variables like "color = red/blue/green" or "city = NYC/LA/Chicago" need to be converted to numerical representations.

### 3.5.1 Label Encoding

**What:** Assign each category a unique integer.

```
Color:  Red → 0, Blue → 1, Green → 2
Size:   Small → 0, Medium → 1, Large → 2
```

**When to use:** **Only for ordinal categories** where there is a meaningful order (Small < Medium < Large).

**Problem for nominal data:** Label encoding implies an order that doesn't exist. If Red=0, Blue=1, Green=2, the model might think Green > Blue > Red, or that Blue is "between" Red and Green. This is meaningless!

> ⚠️ **Exception:** Tree-based models can handle label-encoded nominal features because they make binary splits ($\leq$ threshold), so the artificial ordering doesn't hurt them much. But for linear models, KNN, SVM — **never use label encoding for nominal features**.

### 3.5.2 One-Hot Encoding (OHE)

**What:** Create a **binary column for each category**. Each row has a 1 in the column corresponding to its category, and 0s elsewhere.

```
Color → Color_Red  Color_Blue  Color_Green
Red   →    1           0           0
Blue  →    0           1           0
Green →    0           0           1
Red   →    1           0           0
```

**When to use:** Nominal categories (no inherent order) — the **default safe choice**.

**Pros:** No artificial ordering. Works with all model types.

**Cons:** 
- **Curse of dimensionality:** A feature with 100 categories creates 100 new columns
- **Multicollinearity:** The columns sum to 1, so one is redundant. For linear models, **drop one column** (drop_first=True) to avoid this. Trees don't care.

### 3.5.3 Target / Mean Encoding

**What:** Replace each category with the **mean of the target variable** for that category.

```
City     Target(price)  →  City_encoded
NYC      500,000            450,000  (mean of NYC prices)
NYC      400,000            450,000
LA       300,000            350,000  (mean of LA prices)
LA       400,000            350,000
```

**When to use:** High-cardinality features (many categories, e.g., zip codes, product IDs) where one-hot encoding would create too many columns.

**Pros:** Encodes meaningful information. Keeps dimensionality at 1 column.

**Cons: DATA LEAKAGE RISK!** 
- You're using the target variable to create the feature. This can leak future information.
- **Solution:** Use **cross-validated target encoding** (compute means from other folds, not the same data) or add **regularization** (shrink toward global mean for categories with few samples).

### 3.5.4 Frequency / Count Encoding

**What:** Replace each category with its **frequency** (count or proportion) in the dataset.

```
City     Count  →  City_encoded
NYC      5000       5000  (or 0.50 if using proportion)
LA       3000       3000  (or 0.30)
Chicago  2000       2000  (or 0.20)
```

**When to use:** When the frequency of a category itself is predictive.

**Cons:** Different categories with the same count get the same encoding (collision).

### 3.5.5 Binary Encoding

**What:** First label encode, then convert the integer to binary, then create one column per bit.

```
Category  Label  Binary  Col_1  Col_2  Col_3
A         0      000      0      0      0
B         1      001      0      0      1
C         2      010      0      1      0
D         3      011      0      1      1
E         4      100      1      0      0
```

**When to use:** Medium-cardinality features. Creates $\lceil\log_2(k)\rceil$ columns instead of $k$ (for $k$ categories). E.g., 100 categories → 7 columns instead of 100.

### 3.5.6 Handling High-Cardinality Features

When a categorical feature has **hundreds or thousands** of categories (e.g., zip codes, user IDs, product names):

| Strategy | Description |
|----------|-------------|
| **Target encoding** | Replace with target mean (with regularization!) |
| **Frequency encoding** | Replace with count/proportion |
| **Grouping** | Combine rare categories into an "Other" bin |
| **Binary encoding** | Log₂ columns instead of k columns |
| **Hash encoding** | Map categories to a fixed number of columns using a hash function |
| **Embeddings** | Learn dense representations (more common in deep learning) |
| **Use CatBoost** | Handles categorical features natively with ordered target statistics |

---

## 3.6 Feature Engineering (The Art)

Feature engineering is **creating new features** from existing ones to better represent the underlying patterns. This is often the **highest-impact** activity in an ML project.

> 🔑 **"Coming up with features is difficult, time-consuming, requires expert knowledge. Applied machine learning is basically feature engineering."** — Andrew Ng

### 3.6.1 Domain-Based Feature Creation

Use **domain knowledge** to create features that capture meaningful relationships:

**Examples:**
- **Real estate:** `price_per_sqft = price / area` (more informative than price alone)
- **E-commerce:** `days_since_last_purchase` (recency), `total_purchases_last_30_days` (frequency), `avg_order_value` (monetary) → these are the famous **RFM features**
- **Finance:** `debt_to_income_ratio = total_debt / income`
- **Healthcare:** `BMI = weight / height²`
- **Web analytics:** `bounce_rate = single_page_visits / total_visits`

### 3.6.2 Polynomial Features & Interaction Terms

**Polynomial features:** Create higher-degree versions of existing features.

For feature $x$: add $x^2$, $x^3$, etc.

This allows linear models to capture **non-linear** relationships:

$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3$$

This is still a **linear model** (linear in the parameters $\beta$), but it can model **curves**.

**Interaction terms:** Capture how features **interact** with each other.

For features $x_1$ and $x_2$: add $x_1 \times x_2$.

$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 (x_1 \times x_2)$$

**Example:** In predicting house price, the effect of having a swimming pool might depend on the climate (location). The interaction `has_pool × avg_temperature` captures this.

> ⚠️ **Warning:** With $d$ features, degree-2 polynomials create $O(d^2)$ features. This can explode quickly. Use with regularization or feature selection.

### 3.6.3 Binning / Discretization

**What:** Convert a continuous feature into categorical bins.

| Method | How it works | Example |
|--------|-------------|---------|
| **Equal-width** | Each bin has the same range | Age: [0-20], [20-40], [40-60], [60-80] |
| **Equal-frequency** | Each bin has the same number of samples | Each bin gets 25% of the data |
| **Custom** | Based on domain knowledge | Income: Low (<30K), Medium (30-80K), High (>80K) |

**When useful:**
- When the relationship between feature and target is **non-monotonic** (changes direction)
- When exact values matter less than ranges
- When you want to capture threshold effects

**When to avoid:** When you have enough data for the model to learn the pattern itself. Binning **loses information** (you can't distinguish values within the same bin).

### 3.6.4 Date/Time Feature Extraction

Date/time columns are rich sources of features:

```
From a timestamp "2024-03-15 14:30:00", extract:

- year:           2024
- month:          3 (March)
- day:            15
- day_of_week:    4 (Friday)
- hour:           14
- minute:         30
- is_weekend:     False
- is_holiday:     True/False (requires holiday calendar)
- quarter:        1
- week_of_year:   11
- days_since_X:   Days since some reference date
- time_of_day:    Afternoon (binned)
- season:         Spring
```

**Cyclical encoding** for periodic features (month, day of week, hour):

Plain encoding (January=1, December=12) implies January is "far" from December. But they're actually adjacent!

**Solution:** Encode with sine and cosine:
$$x_{sin} = \sin\left(\frac{2\pi \cdot x}{period}\right), \quad x_{cos} = \cos\left(\frac{2\pi \cdot x}{period}\right)$$

For month: period = 12. Now January and December are close in the sin/cos space.

### 3.6.5 Text Feature Extraction (Brief)

For text features (product descriptions, reviews, emails):

**Count Vectorizer (Bag of Words):**
- Count the frequency of each word in each document
- Result: a sparse matrix where each column is a word, each row is a document

**TF-IDF (Term Frequency - Inverse Document Frequency):**
- Like count vectorizer, but down-weights common words (like "the", "is")
- $\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\frac{N}{\text{DF}(t)}$
- Where TF = term frequency in document, DF = document frequency, N = total documents
- More informative than raw counts

> 📝 **Note:** Deep learning approaches (word embeddings like Word2Vec, BERT) are more powerful but outside the scope of classical ML.

### 3.6.6 Aggregation Features (Group-by Statistics)

When your data has a natural grouping (e.g., customer ID, store ID), compute aggregate statistics per group:

```python
# For a transactions dataset grouped by customer_id:
- total_transactions = count
- avg_transaction_amount = mean
- max_transaction_amount = max
- std_transaction_amount = std
- total_spent = sum
- days_between_transactions = diff().mean()
```

**These are extremely powerful** for tabular data competitions and real-world problems.

---

## 3.7 Feature Selection

Not all features are useful. Irrelevant or redundant features can:
- Increase overfitting
- Slow down training
- Reduce model performance
- Make the model harder to interpret

Feature selection identifies the **most informative subset** of features.

### 3.7.1 Filter Methods

**Idea:** Evaluate each feature **independently** of the model. Score features based on statistical properties, then select the top ones.

**Fast** but may miss feature interactions.

#### Variance Threshold

Remove features with **very low variance** — they're almost constant and carry no information.

```python
from sklearn.feature_selection import VarianceThreshold
selector = VarianceThreshold(threshold=0.01)  # Remove near-constant features
```

#### Correlation with Target

Select features with **high correlation** (Pearson, Spearman) with the target variable.

Also remove features **highly correlated with each other** (keep one from each correlated pair).

#### Chi-Square Test ($\chi^2$)

Tests the **independence** between each feature and the target. Higher $\chi^2$ → stronger relationship.

**For:** Categorical/count features + categorical target (classification).

$$\chi^2 = \sum \frac{(O - E)^2}{E}$$

Where $O$ = observed frequency, $E$ = expected frequency under independence.

#### Mutual Information

Measures how much knowing a feature **reduces uncertainty** about the target. (Recall from Module 2.)

**Advantage over correlation:** Captures **non-linear** relationships.

```python
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
```

#### ANOVA F-test

Tests if the means of a continuous feature are **significantly different** across target classes.

**For:** Continuous features + categorical target (classification).

High F-statistic → feature differs significantly across classes → likely informative.

---

### 3.7.2 Wrapper Methods

**Idea:** Use the **model itself** to evaluate feature subsets. Try different combinations and see which gives the best performance.

**More accurate** than filters but **much slower** (need to train the model many times).

#### Forward Selection

1. Start with **no features**
2. Add the feature that improves the model the most
3. Repeat until adding more features doesn't help (or desired number reached)

#### Backward Elimination

1. Start with **all features**
2. Remove the feature whose removal hurts the model the least
3. Repeat until removing features starts to hurt performance

#### Recursive Feature Elimination (RFE)

1. Train the model with all features
2. Rank features by importance (e.g., coefficient magnitude for linear models)
3. Remove the **least important** feature
4. Repeat until desired number of features remains

```python
from sklearn.feature_selection import RFE
rfe = RFE(estimator=model, n_features_to_select=10)
rfe.fit(X_train, y_train)
selected_features = X_train.columns[rfe.support_]
```

**Improvement: RFECV** — combines RFE with cross-validation to automatically find the optimal number of features.

---

### 3.7.3 Embedded Methods

**Idea:** Feature selection is **built into** the model's training process.

**Best of both worlds:** More accurate than filters, faster than wrappers.

#### Lasso ($L_1$ Regularization)

Lasso's $L_1$ penalty drives some coefficients to **exactly zero**, effectively removing those features.

```python
from sklearn.linear_model import Lasso
lasso = Lasso(alpha=0.01)
lasso.fit(X_train, y_train)
selected = X_train.columns[lasso.coef_ != 0]  # Non-zero coefficients = selected features
```

#### Tree-Based Feature Importance

Tree-based models (Random Forest, XGBoost, LightGBM) compute feature importance automatically:

- **Mean Decrease in Impurity (MDI):** How much each feature reduces impurity (Gini/entropy) across all splits in all trees. Default in sklearn's `feature_importances_`.

  > ⚠️ **Bias warning:** MDI is **biased toward high-cardinality features** (features with many unique values). A random ID column could appear "important" by MDI.

- **Permutation Importance:** Shuffle one feature at random and measure how much the model's performance drops. If performance drops a lot → the feature is important.

  **More reliable than MDI** but slower (requires re-evaluation for each feature).

#### Elastic Net

Combines $L_1$ and $L_2$ — provides both feature selection (from $L_1$) and coefficient stabilization (from $L_2$).

---

### 3.7.4 Feature Selection vs. Feature Extraction

| | **Feature Selection** | **Feature Extraction** |
|---|---|---|
| **What** | Choose a subset of original features | Create new features as combinations of originals |
| **Examples** | Lasso, RFE, Mutual Information | PCA, LDA, Autoencoders |
| **Interpretability** | ✅ High — selected features are original | ❌ Low — new features are abstract combinations |
| **Information** | May lose information from dropped features | Compresses information from all features |
| **When to use** | Need interpretability, relatively few features | Need dimensionality reduction, many features |

---

## 3.8 Summary & Key Takeaways

| Topic | Key Point |
|-------|-----------|
| EDA | Always explore your data first. Check shapes, types, distributions, correlations, missing values. |
| Missing Values | Understand WHY data is missing (MCAR/MAR/MNAR). Choose imputation accordingly. |
| Outliers | Detect with Z-score, IQR, or Isolation Forest. Treatment depends on model type. |
| Feature Scaling | Critical for distance/gradient-based models. Not needed for trees. Fit on train only! |
| Encoding | OHE for nominal, Label for ordinal. Target encoding for high-cardinality (with regularization). |
| Feature Engineering | Domain knowledge + creativity. Often the highest-impact step. |
| Feature Selection | Filter (fast, independent), Wrapper (slow, model-based), Embedded (built into training). |

---

## 3.9 Interview Questions

1. **What are MCAR, MAR, and MNAR?** Give an example of each.
2. **How would you handle missing values?** Compare mean imputation, KNN imputation, and MICE.
3. **Why is it important to fit the scaler on training data only?**
4. **When is StandardScaler preferred over MinMaxScaler?**
5. **Compare one-hot encoding and target encoding.** What is the leakage risk with target encoding?
6. **Which models require feature scaling and which don't?** Why?
7. **How does Lasso perform feature selection?** (Hint: $L_1$ sparsity)
8. **What is the difference between Permutation Importance and Mean Decrease in Impurity?**
9. **How would you encode a categorical feature with 1000 categories?**
10. **Explain what feature engineering is.** Give examples of features you would create for predicting house prices.

---

*← Previous: Module 2 — Mathematics for ML | Next: Module 4 — Linear Models (Regression) →*
