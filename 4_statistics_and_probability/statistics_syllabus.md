# Complete Syllabus: Statistics & Probability (Interview-Ready Edition)

> **🎯 Design Philosophy**: Every module in this section follows the **"Analogy → Visual → Math"** pattern. You'll understand the concept intuitively BEFORE seeing a single equation. Math is a tool, not a barrier.

> **🧠 Retention Strategy**: Each module includes Memory Anchors (mnemonics), Visual Summaries, Spaced Repetition Flashcards, and "Explain Like I'm 5" (ELI5) sections to ensure long-term retention.

---

## Module 1: Descriptive Statistics & Data Summarization
*"Before you predict anything, you need to DESCRIBE what you have."*

### Measures of Central Tendency
- Mean: The "balance point" of data
- Median: The "middle person in a line"
- Mode: The "most popular kid"
- When to use each (Mean vs. Median on skewed data — salary example)
- Trimmed Mean & Weighted Mean

### Measures of Spread (How "scattered" is the data?)
- Range: Simplest but most fragile
- Variance ($\sigma^2$): Average squared distance from mean
- Standard Deviation ($\sigma$): Variance in original units
- Interquartile Range (IQR): The "middle 50%" — robust to outliers
- Mean Absolute Deviation (MAD)
- Coefficient of Variation (CV): Comparing apples to oranges

### Measures of Shape
- Skewness: Is the tail on the left or right? (Income distribution example)
  - Pearson's Skewness, Fisher's Skewness
- Kurtosis: How "peaked" or "flat-tailed" is it? (Stock returns example)
  - Mesokurtic, Leptokurtic, Platykurtic
  - Excess Kurtosis

### Quantiles & Position
- Percentiles, Quartiles, Deciles
- Five-Number Summary: Min, Q1, Median, Q3, Max
- Box Plots — visual five-number summary

### Data Visualization for EDA
- Histograms vs. KDE (Kernel Density Estimation)
- Box Plots & Violin Plots
- Stem-and-Leaf Displays
- Empirical CDF (ECDF)

### Tricky Concepts
- Simpson's Paradox: When aggregated data LIES to you
- Ecological Fallacy: Group trends ≠ individual trends

---

## Module 2: Probability Foundations
*"Probability is the language of uncertainty — and ALL of ML is about managing uncertainty."*

### Core Concepts
- Experiment, Sample Space ($\Omega$), Events
- Axioms of Probability (Kolmogorov's 3 rules)
- Frequentist vs. Subjective Probability

### Fundamental Rules
- Addition Rule: $P(A \cup B) = P(A) + P(B) - P(A \cap B)$
- Complement Rule: $P(A^c) = 1 - P(A)$
- Multiplication Rule: $P(A \cap B) = P(A) \cdot P(B|A)$

### Conditional Probability
- $P(A|B) = \frac{P(A \cap B)}{P(B)}$ — "Given that B happened, what's the chance of A?"
- Independence: $P(A|B) = P(A)$ — knowing B tells you NOTHING about A
- Conditional Independence (critical for Naive Bayes!)

### The Big Theorems
- **Law of Total Probability**: Breaking a hard problem into easy pieces
- **Bayes' Theorem**: $P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$ — "Updating beliefs with evidence"
  - Medical test example (sensitivity, specificity, false positive paradox)
  - Spam filter example

### Counting & Combinatorics
- Permutations: Order matters ($n!$, $\frac{n!}{(n-r)!}$)
- Combinations: Order doesn't matter ($\binom{n}{r}$)
- Multinomial Coefficients
- Stars and Bars (distributing items into bins)

### Classic Probability Puzzles (Interview Favorites)
- Birthday Problem: Why 23 people → 50% chance of shared birthday
- Monty Hall Problem: Why switching wins 2/3 of the time
- Gambler's Fallacy: Why past coin flips don't predict the future

---

## Module 3: Probability Distributions (Discrete)
*"A distribution is just a recipe that tells you how likely each outcome is."*

### Foundations
- Random Variables: Mapping outcomes to numbers
- Probability Mass Function (PMF): $P(X = x)$
- Cumulative Distribution Function (CDF): $P(X \leq x)$
- Expectation: $E[X] = \sum x \cdot P(X=x)$ — the "long-run average"
- Variance: $\text{Var}(X) = E[(X - \mu)^2]$ — the "spread"

### Key Distributions
- **Bernoulli**: Single coin flip — $P(X=1) = p$
- **Binomial**: $n$ coin flips — $P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}$
  - "How many customers churn out of 100?"
- **Poisson**: Counting rare events — $P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}$
  - "How many server crashes per day?"
  - Poisson as approximation to Binomial (large $n$, small $p$)
- **Geometric**: Waiting for first success — "How many calls until a sale?"
- **Negative Binomial**: Waiting for $r$-th success
- **Hypergeometric**: Sampling without replacement — "Drawing cards from a deck"
- **Multinomial**: Multi-category generalization of Binomial

### Connecting the Dots
- Visual: How distributions relate to each other (family tree diagram)
- Moment Generating Functions (MGFs) — the "fingerprint" of a distribution
- When to use which distribution (decision flowchart)

---

## Module 4: Probability Distributions (Continuous)
*"When outcomes can be ANY number (not just integers), we enter the continuous world."*

### Foundations
- PDF vs. PMF: Why $P(X = \text{exact value}) = 0$ for continuous RVs
- CDF: $F(x) = P(X \leq x) = \int_{-\infty}^{x} f(t) \, dt$
- Expectation: $E[X] = \int x \cdot f(x) \, dx$

### Key Distributions
- **Uniform**: Equal chance everywhere — $f(x) = \frac{1}{b-a}$
- **Normal/Gaussian** (THE most important distribution):
  - $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$
  - The 68-95-99.7 rule (Empirical Rule)
  - Standard Normal ($Z$) and Z-scores: $Z = \frac{X - \mu}{\sigma}$
  - Why it's everywhere: Central Limit Theorem connection
- **Exponential**: Time between events — $f(x) = \lambda e^{-\lambda x}$
  - Memoryless property (interview favorite!)
  - Connection to Poisson
- **Gamma**: Generalization — waiting for $k$-th event
- **Beta**: The "probability of probabilities" — conjugate prior for Binomial
  - Used in Bayesian A/B testing
- **Log-Normal**: When $\log(X)$ is normal — incomes, stock prices
- **Chi-Squared** ($\chi^2_k$): Sum of squared standard normals
  - Used in hypothesis testing (goodness of fit, independence)
- **Student's t-Distribution**: Like Normal but with heavier tails
  - Small samples, unknown $\sigma$
  - Degrees of freedom and convergence to Normal
- **F-Distribution**: Ratio of Chi-squared — ANOVA, regression significance

### Practical Skills
- QQ-Plots: Visual normality check
- Kernel Density Estimation (KDE): Non-parametric density estimation
- Distribution Fitting: How to find the best-fit distribution for your data
- Transformations: Log, Box-Cox, Yeo-Johnson to achieve normality

---

## Module 5: Sampling Theory & Central Limit Theorem
*"You can't measure everyone — so how do you learn about millions from a sample of hundreds?"*

### Population vs. Sample
- Parameters ($\mu$, $\sigma^2$, $p$) vs. Statistics ($\bar{x}$, $s^2$, $\hat{p}$)
- Greek letters = population, Latin letters = sample (memory anchor!)

### Sampling Methods
- Simple Random Sampling (SRS)
- Stratified Sampling: Divide then sample — ensures representation
- Cluster Sampling: Sample groups, measure everyone in chosen groups
- Systematic Sampling: Every $k$-th item
- Convenience Sampling & its dangers (selection bias!)

### The Sampling Distribution
- What IS a sampling distribution? (Thought experiment: repeat the study 1000 times)
- Sampling Distribution of the Mean: $\bar{X} \sim N(\mu, \frac{\sigma^2}{n})$
- Standard Error: $SE = \frac{\sigma}{\sqrt{n}}$ — precision of your estimate

### Central Limit Theorem (CLT) — "The Most Important Theorem in Statistics"
- Statement: Sample means → Normal, regardless of parent distribution
- Visual proof: Rolling dice, exponential data, bimodal data → all become Normal
- When it works: $n \geq 30$ rule of thumb
- When it FAILS: Infinite variance (Cauchy), very heavy tails, tiny $n$
- Why it matters for ML: Justifies normality assumptions throughout statistics

### Advanced Sampling
- Law of Large Numbers: $\bar{X} \xrightarrow{P} \mu$ as $n \to \infty$
  - Weak vs. Strong LLN (concept only)
- **Bootstrap** (The Data Scientist's Swiss Army Knife):
  - Non-parametric bootstrap: "Resample your data WITH replacement"
  - Bootstrap confidence intervals (percentile, BCa)
  - When bootstrap fails (rare events, heavy tails)
- Monte Carlo Simulation: Approximate answers through random sampling
  - Estimating $\pi$ with random points
  - Simulating complex probabilities

---

## Module 6: Estimation Theory (Point & Interval)
*"Given data, how do you ESTIMATE the unknown truth — and how confident are you?"*

### Point Estimation — "Your Best Single Guess"
- Method of Moments (MoM): Match sample moments to distribution moments
- **Maximum Likelihood Estimation (MLE)**:
  - Intuition: "Find the parameter that makes your observed data MOST likely"
  - $\hat{\theta}_{MLE} = \arg\max_\theta \mathcal{L}(\theta|x) = \arg\max_\theta \prod_{i=1}^n f(x_i|\theta)$
  - Log-Likelihood trick: Products → Sums (much easier!)
  - Step-by-step MLE for: Normal, Bernoulli, Poisson, Exponential
  - Properties: Consistency, Asymptotic Normality, Efficiency
  - Fisher Information & Cramér-Rao Lower Bound
- **Maximum A Posteriori (MAP)**:
  - MLE + Prior knowledge = MAP
  - $\hat{\theta}_{MAP} = \arg\max_\theta P(\theta|X) = \arg\max_\theta P(X|\theta) P(\theta)$
  - 🔗 **ML Cross-Reference**: MAP with Gaussian prior = Ridge Regression, MAP with Laplace prior = Lasso

### Estimator Quality — "Is Your Guess Any Good?"
- Bias: $\text{Bias}(\hat{\theta}) = E[\hat{\theta}] - \theta$ — does it systematically miss?
- Variance: How much does it jump around?
- MSE = Bias² + Variance (the bias-variance tradeoff, again!)
- Consistency: Converges to truth as $n \to \infty$
- Efficiency: Smallest variance among unbiased estimators
- Sufficiency: Captures ALL information in data about $\theta$
- **Bessel's Correction**: Why $s^2 = \frac{1}{n-1}\sum(x_i - \bar{x})^2$ uses $n-1$, not $n$

### Interval Estimation — "Your Guess ± Uncertainty"
- **Confidence Intervals (CIs)**:
  - Correct interpretation: "If we repeat this 100 times, 95 of the intervals contain $\mu$"
  - WRONG interpretation: "There's a 95% chance $\mu$ is in this interval"
  - CI for mean: Known $\sigma$ → Z-interval; Unknown $\sigma$ → t-interval
  - CI for proportions: Wald interval, Wilson interval (better for small $n$)
  - CI for variance: Chi-squared interval
- Margin of Error = $z_{\alpha/2} \cdot SE$
- Width vs. Confidence Level vs. Sample Size (the tradeoff triangle)
- Sample Size Determination: "How many samples do I NEED?"

---

## Module 7: Hypothesis Testing
*"Statistics is the courtroom of data: innocent until proven guilty."*

### The Framework (Think of it as a TRIAL)
- $H_0$ (Null Hypothesis) = "The defendant is innocent" (status quo)
- $H_1$ (Alternative Hypothesis) = "The defendant is guilty" (your claim)
- Evidence = Data/Test Statistic
- Verdict = Reject $H_0$ or Fail to Reject $H_0$ (never "accept $H_0$"!)

### Key Concepts
- Test Statistic: A number computed from data that measures evidence
- **p-value**: "If $H_0$ were true, how surprising is our data?"
  - Small p-value → data is surprising under $H_0$ → reject $H_0$
  - p < $\alpha$ → reject; p ≥ $\alpha$ → fail to reject
- Significance Level ($\alpha$): Usually 0.05 — the "threshold for surprise"
- One-tailed vs. Two-tailed tests

### The Error Framework (CRITICAL for interviews)
- **Type I Error** ($\alpha$): Convicting an innocent person (False Positive)
- **Type II Error** ($\beta$): Letting a guilty person go free (False Negative)
- **Power** = $1 - \beta$: Ability to detect a TRUE effect
- Power Analysis: Determine sample size BEFORE running an experiment
- **Effect Size**: Cohen's $d$, Odds Ratio, Relative Risk — "How BIG is the difference?"

### Parametric Tests (Assume normality)
- **One-Sample Z-test**: Known $\sigma$, test if $\mu = \mu_0$
- **One-Sample t-test**: Unknown $\sigma$, test if $\mu = \mu_0$
- **Two-Sample Independent t-test**: Are two groups different?
- **Paired t-test**: Before/after measurements on SAME subjects
- **Welch's t-test**: Two groups with UNEQUAL variances (safer default)

### ANOVA (Comparing 3+ groups)
- One-Way ANOVA: $F = \frac{MS_{between}}{MS_{within}}$
  - "Does at least ONE group differ?"
- Two-Way ANOVA: Two factors + interaction effects
- Post-Hoc Tests: Tukey's HSD, Bonferroni (WHICH groups differ?)

### Chi-Squared Tests (Categorical data)
- Goodness of Fit: "Does my data match a theoretical distribution?"
- Test of Independence: "Are two categorical variables related?"
- Test of Homogeneity: "Do two populations have the same distribution?"

### Non-Parametric Tests (When normality fails)
- Mann-Whitney U: Replaces independent t-test
- Wilcoxon Signed-Rank: Replaces paired t-test
- Kruskal-Wallis: Replaces one-way ANOVA
- Friedman Test: Replaces repeated-measures ANOVA
- Kolmogorov-Smirnov (KS) Test: Compare distributions
- Permutation Tests: The modern, assumption-free approach

### Multiple Testing Problem
- Why testing 20 things at $\alpha = 0.05$ guarantees false positives
- Bonferroni Correction: Divide $\alpha$ by number of tests (conservative)
- Holm-Bonferroni: Step-down procedure (less conservative)
- Benjamini-Hochberg: Controls False Discovery Rate (FDR) — industry standard

### Interview Pitfalls
- "p < 0.05" does NOT mean "95% probability hypothesis is true"
- Statistical significance ≠ Practical significance
- Absence of evidence ≠ Evidence of absence

---

## Module 8: Correlation & Regression Analysis
*"Correlation tells you IF two things are related. Regression tells you HOW."*

### Covariance & Correlation
- Covariance: $\text{Cov}(X,Y) = E[(X-\mu_X)(Y-\mu_Y)]$ — direction of relationship
- **Pearson's $r$**: Linear correlation, scaled to $[-1, 1]$
  - Assumptions: linearity, normality, no outliers
  - Hypothesis test: "Is $r$ significantly different from 0?"
- **Spearman's $\rho$**: Rank correlation — captures monotonic (not just linear) relationships
- **Kendall's $\tau$**: Concordance-based — more robust for small samples and ties
- Point-Biserial: Correlation between continuous and binary variable

### The Golden Rule
- **Correlation ≠ Causation** — why, with examples:
  - Confounding variables (ice cream sales vs. drowning)
  - Reverse causation
  - Simpson's Paradox (revisited with data)
  - Spurious correlations (Nicolas Cage movies vs. pool drownings)

### Simple Linear Regression (Statistical Perspective)
- Model: $y = \beta_0 + \beta_1 x + \epsilon$, where $\epsilon \sim N(0, \sigma^2)$
- OLS Derivation: Minimize $\sum (y_i - \hat{y}_i)^2$
- **Assumptions (LINE)**:
  - **L**inearity, **I**ndependence, **N**ormality of residuals, **E**qual variance (homoscedasticity)
- $R^2$: Proportion of variance explained
  - Adjusted $R^2$: Penalizes adding useless predictors
- Residual Analysis: Residuals vs. Fitted, QQ-Plot, Scale-Location
- Confidence Intervals vs. Prediction Intervals for $\hat{y}$
- Hypothesis tests on coefficients ($t$-test: is $\beta_1 \neq 0$?)

### Multiple Regression
- $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + ... + \beta_p x_p + \epsilon$
- Partial regression coefficients: "Effect of $x_j$ holding others constant"
- Multicollinearity: VIF, Condition Number — detection and treatment
- F-test: "Is the OVERALL model significant?"
- Stepwise Regression: Forward, Backward, Bidirectional selection
- 🔗 **ML Cross-Reference**: Deep connection to Module 4 (Linear Regression) in the ML section

### Logistic Regression (Statistical Perspective)
- Odds and Log-Odds (Logit): $\log\frac{p}{1-p} = \beta^T x$
- Odds Ratio interpretation: "A 1-unit increase in $x$ multiplies odds by $e^{\beta}$"
- Deviance and Likelihood Ratio Test
- Hosmer-Lemeshow Goodness-of-Fit
- 🔗 **ML Cross-Reference**: Module 5 (Logistic Regression) in the ML section

---

## Module 9: Bayesian Statistics
*"Frequentists ask: 'How likely is the data given a fixed truth?' Bayesians ask: 'How likely is the truth given my data?'"*

### Philosophy: Frequentist vs. Bayesian
- Frequentist: Probability = long-run frequency. Parameters are FIXED.
- Bayesian: Probability = degree of belief. Parameters have DISTRIBUTIONS.
- When each is appropriate (interview discussion point)

### Bayes' Theorem (The Engine)
- $P(\theta|D) = \frac{P(D|\theta) \cdot P(\theta)}{P(D)}$
  - Prior: $P(\theta)$ — what you believe BEFORE seeing data
  - Likelihood: $P(D|\theta)$ — how likely is the data given a parameter value
  - Posterior: $P(\theta|D)$ — updated belief AFTER seeing data
  - Evidence: $P(D)$ — normalizing constant (often ignored)

### Prior Distributions
- Non-informative / Diffuse: Uniform, Jeffreys' prior — "I know nothing"
- Informative: Encode domain knowledge (e.g., "click-through rates are usually 1-5%")
- **Conjugate Priors** (mathematical convenience):
  - Beta-Binomial (proportions)
  - Normal-Normal (means)
  - Gamma-Poisson (rates)
- Prior sensitivity analysis: How much does the prior matter?

### Posterior Inference
- Posterior Mean (point estimate)
- MAP estimate (mode of posterior)
- **Credible Intervals** vs. **Confidence Intervals**:
  - Credible: "95% probability the parameter is in this interval" (what people THINK CIs mean)
  - Confidence: "95% of such intervals contain the parameter" (what CIs ACTUALLY mean)

### Bayesian Updating — Sequential Learning
- Start with prior → see data → update to posterior → posterior becomes new prior → repeat
- Interactive example: Coin flipping with unknown bias

### Computational Methods (Concept + Practical)
- Why exact solutions are often impossible
- **MCMC** (Markov Chain Monte Carlo):
  - Metropolis-Hastings (intuition: "random walk that prefers high-probability regions")
  - Gibbs Sampling (intuition: "update one parameter at a time")
- Practical Bayesian modeling with PyMC (hands-on)

### Applications for Data Scientists
- **Bayesian A/B Testing**: Why it's preferred over frequentist
  - No p-hacking, intuitive results, valid early stopping
- Bayesian Linear Regression (concept)
- Thompson Sampling for Multi-Armed Bandits

---

## Module 10: Statistics for ML & Interview Mastery
*"The grand finale — connecting ALL statistics to real ML and acing your interview."*

### Statistical Learning Theory
- Bias-Variance Decomposition (statistical derivation)
- VC Dimension: "How complex can this model get?"
- PAC Learning (brief): "Probably Approximately Correct"
- 🔗 **ML Cross-Reference**: Module 6 (Bias-Variance Tradeoff)

### Information Theory for ML
- Entropy: $H(X) = -\sum p(x) \log p(x)$ — "How surprised are you on average?"
- Cross-Entropy: Measures how well a predicted distribution matches reality
  - Connection to log loss in classification
- KL Divergence: "Distance" between two distributions (not symmetric!)
- Mutual Information: How much does knowing $X$ tell you about $Y$?
  - Used in feature selection
- 🔗 **ML Cross-Reference**: Module 2 (Math Essentials, Information Theory section)

### Statistical Tests in ML Pipelines
- Normality Tests: Shapiro-Wilk, Anderson-Darling, D'Agostino-Pearson
- Stationarity Tests (🔗 Time Series Cross-Reference): ADF, KPSS
- **Data Drift Detection**: KS test, Population Stability Index (PSI), Chi-squared test
- **Model Comparison**: McNemar's test, Paired t-test on CV scores, Wilcoxon for non-normal
- Feature Selection via statistical tests: ANOVA F-test, Chi-squared, Mutual Information

### Experiment Design for Data Science
- **A/B Testing**:
  - Proper design: Hypothesis, metric, sample size, duration
  - Common mistakes: Peeking, multiple comparisons, novelty effect
  - Bayesian vs. Frequentist A/B testing (comparison)
- **Multi-Armed Bandit**:
  - Epsilon-greedy, UCB, Thompson Sampling
  - When to use MAB vs. A/B test
- **Causal Inference** (Basics):
  - Randomized Controlled Trials (RCTs)
  - Observational Studies and Confounders
  - Propensity Score Matching (concept)
  - Difference-in-Differences (concept)

### Grand Cheat Sheet
- All key formulas on one page
- Distribution selection flowchart
- Hypothesis test selection flowchart
- "Which correlation metric?" decision tree
- Common interview traps and correct responses

### 50 Rapid-Fire Interview Questions
- Covering all 9 previous modules
- Categorized by difficulty: Warm-Up / Core / Staff-Level
- Each with a concise, high-impact answer
