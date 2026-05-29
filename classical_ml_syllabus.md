# Complete Syllabus: Classical Machine Learning (Interview-Ready Edition)

## Module 1: Foundations of Machine Learning
- What is Machine Learning? (Definition, Types, Goal)
- Types of Learning:
  - Supervised Learning (Regression & Classification)
  - Unsupervised Learning (Clustering, Dimensionality Reduction, Association)
  - Semi-Supervised Learning
  - Reinforcement Learning (Brief Overview)
- The ML Pipeline (End-to-End Workflow):
  - Problem Definition → Data Collection → EDA → Preprocessing → Feature Engineering → Model Selection → Training → Evaluation → Deployment → Monitoring
- Key Terminology:
  - Features ($X$), Labels ($y$), Instances/Samples, Hypothesis Space
  - Training Set, Validation Set, Test Set
  - Parameters vs. Hyperparameters
  - Inductive Bias
- No Free Lunch Theorem (Why no single model is universally best)

---

## Module 2: Mathematics for Machine Learning (The Essentials)

### Linear Algebra
- Vectors, Matrices, Tensors
- Matrix Multiplication, Transpose, Inverse
- Eigenvalues & Eigenvectors (Critical for PCA, SVD)
- Singular Value Decomposition (SVD)
- Norms ($L_1$, $L_2$, Frobenius)

### Calculus & Optimization
- Derivatives, Partial Derivatives, Chain Rule
- Gradient, Jacobian, Hessian
- Gradient Descent (Batch, Stochastic, Mini-Batch)
  - Learning Rate & Convergence
  - Momentum, RMSProp, Adam Optimizer
- Convex vs. Non-Convex Optimization
- Lagrange Multipliers (For SVM derivation)

### Probability & Statistics
- Probability Distributions:
  - Discrete: Bernoulli, Binomial, Poisson, Multinomial
  - Continuous: Gaussian/Normal, Uniform, Exponential, Beta
- Bayes' Theorem & Conditional Probability
- Expectation, Variance, Covariance, Correlation
- Maximum Likelihood Estimation (MLE)
- Maximum A Posteriori (MAP) Estimation
- Central Limit Theorem
- Hypothesis Testing (p-values, Type I/II Errors, Power)
- Confidence Intervals

### Information Theory
- Entropy ($H(X) = -\sum p(x) \log p(x)$)
- Cross-Entropy & KL Divergence
- Information Gain (Used in Decision Trees)
- Mutual Information

---

## Module 3: Data Preprocessing & Feature Engineering

### Exploratory Data Analysis (EDA)
- Summary Statistics (Mean, Median, Mode, Skewness, Kurtosis)
- Distribution Analysis (Histograms, Box Plots, Violin Plots)
- Correlation Analysis (Pearson, Spearman, Kendall)
- Pair Plots & Heatmaps

### Missing Value Treatment
- Types: MCAR, MAR, MNAR
- Deletion: Listwise, Pairwise
- Imputation: Mean/Median/Mode, KNN Imputation, Iterative (MICE), Regression Imputation
- Missing Indicator Features

### Outlier Detection & Treatment
- Statistical Methods: Z-Score, Modified Z-Score (MAD), IQR
- Model-Based: Isolation Forest, DBSCAN, Local Outlier Factor (LOF)
- Treatment: Winsorization, Capping, Transformation, Removal

### Feature Scaling & Normalization
- StandardScaler (Z-score normalization: $\frac{x - \mu}{\sigma}$)
- MinMaxScaler (Rescale to $[0, 1]$)
- RobustScaler (Uses median/IQR — robust to outliers)
- MaxAbsScaler
- Log, Square Root, Box-Cox, Yeo-Johnson Power Transforms
- When Each is Required (Trees vs. Distance-Based vs. Gradient-Based)

### Encoding Categorical Variables
- Label Encoding (Ordinal categories)
- One-Hot Encoding (Nominal categories)
- Target/Mean Encoding (With regularization to prevent leakage)
- Frequency/Count Encoding
- Binary Encoding, Helmert Encoding
- Leave-One-Out Encoding
- Handling High-Cardinality Features

### Feature Engineering (The Art)
- Domain-Based Feature Creation
- Polynomial Features & Interaction Terms
- Binning / Discretization (Equal-width, Equal-frequency, Custom)
- Date/Time Feature Extraction
- Text Feature Extraction (TF-IDF, Count Vectorizer — brief)
- Aggregation Features (Group-by statistics)

### Feature Selection
- Filter Methods: Variance Threshold, Correlation, Chi-Square, Mutual Information, ANOVA F-test
- Wrapper Methods: Forward Selection, Backward Elimination, Recursive Feature Elimination (RFE)
- Embedded Methods: Lasso ($L_1$), Tree-Based Feature Importance, Elastic Net
- Dimensionality Reduction (PCA, LDA — covered in depth later)

---

## Module 4: Linear Models (Regression)

### Simple Linear Regression
- Mathematical Formulation: $y = \beta_0 + \beta_1 x + \epsilon$
- Ordinary Least Squares (OLS) Derivation (Normal Equation)
- Assumptions of Linear Regression (LINE: Linearity, Independence, Normality, Equal Variance)
- Coefficient Interpretation (Slope, Intercept)
- Coefficient of Determination ($R^2$ and Adjusted $R^2$)

### Multiple Linear Regression
- Matrix Formulation: $\hat{\beta} = (X^T X)^{-1} X^T y$
- Multicollinearity:
  - Detection: VIF (Variance Inflation Factor), Correlation Matrix, Condition Number
  - Treatment: Remove correlated features, PCA, Ridge Regression
- F-test for Overall Model Significance
- t-test for Individual Coefficient Significance

### Polynomial Regression
- Fitting Non-Linear Relationships with Linear Models
- Degree Selection and Overfitting Risk

### Regularized Regression (Critical Topic!)
- **Ridge Regression** ($L_2$ Penalty):
  - $\min_\beta \|y - X\beta\|^2 + \lambda \|\beta\|_2^2$
  - Shrinks coefficients toward zero (never exactly zero)
  - Handles multicollinearity
- **Lasso Regression** ($L_1$ Penalty):
  - $\min_\beta \|y - X\beta\|^2 + \lambda \|\beta\|_1$
  - Produces **sparse solutions** (automatic feature selection)
  - Geometric interpretation: diamond vs. circle constraint
- **Elastic Net** (Combined $L_1 + L_2$):
  - Best of both worlds
  - Two hyperparameters: $\alpha$ (mixing ratio) and $\lambda$ (strength)
- Regularization Path & Lambda Selection (Cross-Validation)
- Bayesian Interpretation of Ridge & Lasso (Prior distributions)

### Regression Diagnostics
- Residual Analysis: Residuals vs. Fitted, QQ-Plot, Scale-Location
- Influential Points: Cook's Distance, Leverage, DFBETAS
- Heteroskedasticity Tests: Breusch-Pagan, White's Test
- Autocorrelation: Durbin-Watson (if sequential data)

---

## Module 5: Linear Models (Classification)

### Logistic Regression
- From Linear Regression to Classification:
  - Sigmoid/Logistic Function: $\sigma(z) = \frac{1}{1 + e^{-z}}$
  - Log-Odds / Logit: $\log\frac{p}{1-p} = \beta^T x$
- Maximum Likelihood Estimation for Logistic Regression
- Binary Cross-Entropy Loss: $L = -[y\log(\hat{y}) + (1-y)\log(1-\hat{y})]$
- Decision Boundary (Linear in feature space)
- Coefficient Interpretation (Odds Ratios)
- Regularized Logistic Regression ($L_1$, $L_2$, Elastic Net)
- Multiclass Extensions:
  - One-vs-Rest (OvR)
  - One-vs-One (OvO)
  - Softmax / Multinomial Logistic Regression

### Linear Discriminant Analysis (LDA)
- Generative vs. Discriminative Models
- Assumptions: Gaussian class-conditional distributions with equal covariance
- Fisher's Criterion: Maximize between-class / within-class variance ratio
- LDA as Dimensionality Reduction + Classifier
- Quadratic Discriminant Analysis (QDA) — when covariance differs per class

### Perceptron & Linear Classifiers
- Perceptron Learning Rule
- Convergence Guarantee (Linearly Separable Data Only)
- Connection to Neural Networks

---

## Module 6: Bias-Variance Tradeoff & Model Selection

### The Bias-Variance Decomposition
- $\text{Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise}$
- Underfitting (High Bias, Low Variance)
- Overfitting (Low Bias, High Variance)
- The "Sweet Spot" — Optimal Model Complexity
- Visual: Training Error vs. Validation Error Curves

### Cross-Validation Strategies
- Hold-Out Validation (Simple Train/Test Split)
- K-Fold Cross-Validation (Standard: $k=5$ or $k=10$)
- Stratified K-Fold (For imbalanced datasets)
- Leave-One-Out Cross-Validation (LOOCV)
- Repeated K-Fold
- Nested Cross-Validation (For simultaneous hyperparameter tuning + model evaluation)
- Time Series Cross-Validation (Walk-Forward — reference to time series module)
- Group K-Fold (When samples are grouped — e.g., same customer in train and test)

### Hyperparameter Tuning
- Grid Search
- Random Search (Why it often outperforms grid search)
- Bayesian Optimization (Gaussian Process-based: Optuna, Hyperopt)
- Halving Grid/Random Search (Successive Halving)
- Early Stopping as Regularization

### Model Selection Criteria
- AIC, BIC (For statistical models)
- Cross-Validation Score
- Learning Curves (Diagnosis: More Data vs. More Complexity)
- Validation Curves (Hyperparameter vs. Score)

---

## Module 7: Classification Metrics & Evaluation

### Confusion Matrix (The Foundation)
- True Positive (TP), True Negative (TN), False Positive (FP), False Negative (FN)
- Type I Error (False Positive) vs. Type II Error (False Negative)

### Core Metrics
- **Accuracy**: $\frac{TP + TN}{TP + TN + FP + FN}$ — When it's misleading (imbalanced data!)
- **Precision**: $\frac{TP}{TP + FP}$ — "Of all predicted positives, how many are correct?"
- **Recall (Sensitivity/TPR)**: $\frac{TP}{TP + FN}$ — "Of all actual positives, how many did we find?"
- **Specificity (TNR)**: $\frac{TN}{TN + FP}$
- **F1 Score**: $2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ — Harmonic mean
- **F-beta Score**: Weighted F1 ($\beta > 1$ favors recall, $\beta < 1$ favors precision)

### Probabilistic Metrics
- **ROC Curve** (TPR vs. FPR at all thresholds)
- **AUC-ROC** (Area Under ROC — threshold-independent ranking quality)
- **Precision-Recall Curve** (Better for imbalanced datasets)
- **Average Precision (AP)**
- **Log Loss / Cross-Entropy** (Penalizes confident wrong predictions)
- **Brier Score** (Calibration quality)

### Calibration
- Calibration Curves (Reliability Diagrams)
- Platt Scaling (Sigmoid recalibration)
- Isotonic Regression Calibration

### Multi-Class Metrics
- Macro vs. Micro vs. Weighted Averaging
- Cohen's Kappa (Agreement beyond chance)

### Regression Metrics (Recap)
- MAE, MSE, RMSE, MAPE, $R^2$, Adjusted $R^2$

### Handling Class Imbalance
- The Problem: 99% accuracy on 99/1 split is useless
- Data-Level: Oversampling (SMOTE, ADASYN), Undersampling (Random, Tomek Links, NearMiss)
- Algorithm-Level: Class Weights (`class_weight='balanced'`), Cost-Sensitive Learning
- Ensemble-Level: BalancedBagging, EasyEnsemble
- Threshold Tuning (Optimize threshold for business cost)
- Evaluation: Always use Precision-Recall AUC, not ROC AUC, for imbalanced data

---

## Module 8: Tree-Based Models

### Decision Trees (CART)
- Splitting Criteria:
  - Classification: Gini Impurity, Entropy (Information Gain), Misclassification Rate
  - Regression: MSE (Variance Reduction), MAE
- Recursive Binary Splitting Algorithm
- Pruning: Pre-Pruning (max_depth, min_samples_split, min_samples_leaf) vs. Post-Pruning (Cost-Complexity/Minimal Cost-Complexity)
- Advantages: Interpretable, handles non-linear, no scaling needed, handles mixed types
- Disadvantages: High variance (unstable), axis-aligned splits, overfitting

### Ensemble Methods: Bagging
- Bootstrap Aggregating (Bagging) — Reduce variance
- **Random Forest**:
  - Feature Subsampling ($m \approx \sqrt{p}$ for classification, $m \approx p/3$ for regression)
  - Out-of-Bag (OOB) Error (Free validation!)
  - Feature Importance: Mean Decrease in Impurity (MDI), Permutation Importance
  - Hyperparameters: n_estimators, max_depth, max_features, min_samples_split
  - Strengths & Weaknesses

### Ensemble Methods: Boosting
- Boosting = Sequentially fix mistakes of previous models (Reduce bias)
- **AdaBoost** (Adaptive Boosting):
  - Sample re-weighting mechanism
  - Weighted majority vote
- **Gradient Boosting Machines (GBM)**:
  - Gradient Descent in Function Space
  - Learning Rate (Shrinkage) & Number of Trees tradeoff
  - Subsampling (Stochastic Gradient Boosting)
- **XGBoost** (Extreme Gradient Boosting):
  - Regularized Objective Function ($L_1$ + $L_2$ on leaf weights)
  - Weighted Quantile Sketch for approximate split finding
  - Sparsity-Aware Split Finding (handles missing values natively)
  - Cache-Aware Access & Out-of-Core Computing
  - Key Hyperparameters: learning_rate, max_depth, n_estimators, reg_alpha, reg_lambda, subsample, colsample_bytree, min_child_weight, gamma
- **LightGBM** (Light Gradient Boosting Machine):
  - Leaf-Wise Growth (vs. Level-Wise in XGBoost)
  - Gradient-Based One-Side Sampling (GOSS)
  - Exclusive Feature Bundling (EFB)
  - Faster training on large datasets
  - Categorical feature handling (optimal split)
- **CatBoost** (Categorical Boosting):
  - Ordered Target Statistics for categorical encoding
  - Ordered Boosting (reduces prediction shift / target leakage)
  - Symmetric Trees

### Ensemble Methods: Stacking
- Level-0 (Base Learners) + Level-1 (Meta-Learner)
- Cross-Validated Stacking (Prevent data leakage)
- Blending (Simplified stacking with holdout set)

### Ensemble Methods: Voting
- Hard Voting (Majority vote)
- Soft Voting (Average predicted probabilities)

---

## Module 9: Support Vector Machines (SVM)

### Hard-Margin SVM (Linearly Separable)
- Maximum Margin Classifier
- Support Vectors (The only points that define the boundary)
- Mathematical Formulation: $\min \frac{1}{2}\|w\|^2$ subject to $y_i(w \cdot x_i + b) \geq 1$
- Lagrangian Dual & KKT Conditions

### Soft-Margin SVM (Non-Separable)
- Slack Variables ($\xi_i$) for misclassifications
- Regularization parameter $C$:
  - Large $C$ → narrow margin, fewer violations (overfit risk)
  - Small $C$ → wide margin, more violations (underfit risk)
- Hinge Loss: $\max(0, 1 - y_i \cdot f(x_i))$

### The Kernel Trick (Non-Linear SVM)
- Why: Map data to higher dimensions where it becomes linearly separable
- Kernel Function: $K(x_i, x_j) = \phi(x_i) \cdot \phi(x_j)$ — compute dot product without explicit mapping
- Common Kernels:
  - Linear: $K(x_i, x_j) = x_i \cdot x_j$
  - Polynomial: $K(x_i, x_j) = (\gamma x_i \cdot x_j + r)^d$
  - RBF (Gaussian): $K(x_i, x_j) = \exp(-\gamma\|x_i - x_j\|^2)$
  - Sigmoid: $K(x_i, x_j) = \tanh(\gamma x_i \cdot x_j + r)$
- Hyperparameters: $C$ (regularization), $\gamma$ (kernel width for RBF)
- Mercer's Condition (Valid kernel requirements)

### SVM for Regression (SVR)
- Epsilon-Insensitive Loss ($\epsilon$-tube)

### Practical Considerations
- Scaling is CRITICAL for SVM
- Computational cost: $O(n^2)$ to $O(n^3)$ — not suitable for very large datasets
- When to Use SVM vs. Tree Models

---

## Module 10: K-Nearest Neighbors (KNN)

- Instance-Based (Lazy) Learning: No training phase, all computation at prediction
- Distance Metrics:
  - Euclidean ($L_2$): $\sqrt{\sum(x_i - y_i)^2}$
  - Manhattan ($L_1$): $\sum|x_i - y_i|$
  - Minkowski (Generalized): $(\sum|x_i - y_i|^p)^{1/p}$
  - Cosine Similarity: $\frac{x \cdot y}{\|x\| \|y\|}$
  - Hamming Distance (For categorical features)
- Choosing $K$:
  - Small $K$ → complex boundary (overfitting)
  - Large $K$ → smooth boundary (underfitting)
  - Use cross-validation to select optimal $K$
  - Rule of thumb: $K = \sqrt{n}$
- Weighted KNN (Distance-weighted voting)
- Curse of Dimensionality (Why KNN fails in high dimensions)
- KD-Trees and Ball Trees for Efficient Neighbor Search
- KNN for Classification vs. Regression
- Feature Scaling is MANDATORY

---

## Module 11: Naive Bayes

- Bayes' Theorem: $P(y|X) = \frac{P(X|y) P(y)}{P(X)}$
- "Naive" Conditional Independence Assumption: $P(X|y) = \prod P(x_i|y)$
- Variants:
  - **Gaussian Naive Bayes**: Assumes features are normally distributed (continuous data)
  - **Multinomial Naive Bayes**: For count/frequency features (text classification, NLP)
  - **Bernoulli Naive Bayes**: For binary features (presence/absence of words)
  - **Complement Naive Bayes**: Corrects for imbalanced classes
- Laplace Smoothing (Avoid zero-probability problem)
- Why Naive Bayes Works Despite Violated Assumptions
- When Naive Bayes Outperforms Complex Models
- Practical Use Cases: Spam Detection, Sentiment Analysis, Real-Time Classification

---

## Module 12: Unsupervised Learning — Clustering

### K-Means Clustering
- Algorithm: Initialize centroids → Assign → Update → Repeat
- Objective: Minimize Within-Cluster Sum of Squares (WCSS / Inertia)
- Initialization:
  - Random (Unstable)
  - K-Means++ (Smart initialization — default in sklearn)
  - Multiple Restarts
- Choosing $K$:
  - Elbow Method (WCSS vs. $K$)
  - Silhouette Score (Cohesion vs. Separation)
  - Gap Statistic
  - Domain Knowledge
- Limitations: Assumes spherical clusters, equal-size, sensitive to outliers, finds only convex shapes
- K-Medoids (PAM) — Uses medoids (actual data points) instead of means, robust to outliers

### Hierarchical Clustering
- Agglomerative (Bottom-Up): Merge closest clusters
- Divisive (Top-Down): Split clusters
- Linkage Criteria: Single, Complete, Average, Ward's
- Dendrogram (Visual representation & cutting)
- Advantages: No need to pre-specify $K$, produces hierarchy

### DBSCAN (Density-Based Spatial Clustering)
- Core Points, Border Points, Noise Points
- Parameters: $\epsilon$ (neighborhood radius), minPts (minimum neighbors)
- Advantages: Finds arbitrary-shaped clusters, detects outliers, no need for $K$
- Limitations: Sensitive to $\epsilon$/minPts, struggles with varying densities

### Gaussian Mixture Models (GMM)
- Soft Clustering (Probabilistic assignment)
- Expectation-Maximization (EM) Algorithm
- BIC/AIC for selecting number of components
- Connection to K-Means (K-Means = GMM with equal, spherical covariances)

### Cluster Evaluation Metrics
- Internal: Silhouette Score, Calinski-Harabasz Index, Davies-Bouldin Index
- External (When ground truth exists): Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), Fowlkes-Mallows Index

---

## Module 13: Dimensionality Reduction

### Principal Component Analysis (PCA)
- Motivation: Curse of Dimensionality, Noise Reduction, Visualization
- Mathematical Foundation: Eigendecomposition of Covariance Matrix
- Steps: Standardize → Covariance Matrix → Eigenvalues/Eigenvectors → Select Top-$k$ → Transform
- Explained Variance Ratio & Scree Plot (Elbow for choosing $k$)
- PCA Assumptions: Linear relationships, Features centered
- Limitations: Only captures linear relationships, components are hard to interpret
- Kernel PCA (For non-linear dimensionality reduction)
- Incremental PCA (For large datasets that don't fit in memory)

### t-SNE (t-Distributed Stochastic Neighbor Embedding)
- Non-Linear Dimensionality Reduction for Visualization
- Perplexity Parameter (Controls local vs. global structure)
- Limitations: Non-deterministic, doesn't preserve global distances, can't be applied to new data, slow for large datasets

### UMAP (Uniform Manifold Approximation and Projection)
- Faster than t-SNE, preserves more global structure
- Can be used for both visualization AND as a preprocessing step for ML

### Linear Discriminant Analysis (LDA) — As Dimensionality Reduction
- Supervised reduction: Maximizes class separability
- Projects to at most $C-1$ dimensions (where $C$ = number of classes)

### Feature Selection vs. Feature Extraction
- Selection: Choose a subset of original features (interpretable)
- Extraction: Create new features as combinations (PCA, LDA — loses interpretability)

---

## Module 14: Anomaly Detection

- Point Anomalies, Contextual Anomalies, Collective Anomalies
- Statistical Methods:
  - Z-Score / Modified Z-Score (MAD)
  - Grubbs' Test
  - IQR Method
- Proximity-Based:
  - KNN-Based (Distance to $k$-th neighbor)
  - Local Outlier Factor (LOF) — density-based
- Model-Based:
  - Isolation Forest (Random splits isolate anomalies faster)
  - One-Class SVM (Learn boundary of normal data)
  - Autoencoders (Reconstruction error as anomaly score)
  - Gaussian Mixture Models (Low-probability regions)
- Evaluation: Precision@k, Recall@k, ROC AUC (if labels exist)

---

## Module 15: Recommendation Systems (Brief Overview)

- Content-Based Filtering (Feature similarity)
- Collaborative Filtering:
  - User-Based: Similar users like similar items
  - Item-Based: Items liked by same users are similar
  - Matrix Factorization (SVD, ALS)
- Hybrid Methods
- Implicit vs. Explicit Feedback
- Cold Start Problem
- Evaluation: RMSE, MAP@K, NDCG@K

---

## Module 16: Model Interpretability & Explainability (Critical for Interviews!)

### Global Interpretability
- Feature Importance:
  - Permutation Importance (Model-Agnostic)
  - Tree-Based MDI (Mean Decrease in Impurity) — biased toward high-cardinality
  - Drop-Column Importance (Gold standard but expensive)
- Partial Dependence Plots (PDP) — Effect of a feature on prediction
- Accumulated Local Effects (ALE) — Corrects PDP for correlated features

### Local Interpretability
- LIME (Local Interpretable Model-Agnostic Explanations)
  - Perturb input → Fit local linear model → Interpret coefficients
- SHAP (SHapley Additive exPlanations)
  - Based on game theory (Shapley values)
  - Properties: Local accuracy, Missingness, Consistency
  - TreeSHAP (Fast for tree models), KernelSHAP (Model-agnostic)
  - SHAP Waterfall, Summary, and Dependence Plots

### Fairness & Bias in ML
- Demographic Parity, Equalized Odds, Equal Opportunity
- Detecting Bias in Training Data
- Mitigating Bias: Preprocessing, In-Processing, Post-Processing

---

## Module 17: ML System Design & Production (Interview Scenarios)

### End-to-End ML Pipeline Design
- Data Ingestion → Validation → Transformation → Training → Evaluation → Serving
- Feature Store Design
- Online vs. Offline Feature Computation
- A/B Testing ML Models

### Common Interview System Design Questions
- Design a fraud detection system
- Design a recommendation engine
- Design a churn prediction pipeline
- Design a search ranking system
- Design a real-time spam classifier

### MLOps Concepts
- Model Versioning & Experiment Tracking (MLflow, Weights & Biases)
- CI/CD for ML Pipelines
- Model Monitoring: Data Drift, Concept Drift, Performance Degradation
- Feature Drift Detection
- Shadow Deployment, Canary Release, Blue-Green Deployment
- Model Retraining Strategies (Scheduled, Triggered, Online Learning)

---

## Module 18: Practical Coding Patterns & Interview Tips

### Sklearn Pipeline Best Practices
- `Pipeline` and `ColumnTransformer` for reproducible preprocessing
- Custom Transformers
- Avoiding Data Leakage in Pipelines (Fit on train only!)

### Common Interview Coding Challenges
- Implement Linear Regression from scratch (gradient descent)
- Implement Logistic Regression from scratch
- Implement K-Means from scratch
- Implement Decision Tree (ID3/CART) from scratch
- Implement KNN from scratch
- Implement PCA from scratch
- Implement Gradient Boosting from scratch (simplified)

### Quick Reference: When to Use What

| Scenario | Best Model | Why |
|---|---|---|
| Small data, interpretable | Logistic Regression / Decision Tree | Simple, explainable |
| Tabular data, many features | XGBoost / LightGBM | Handles non-linearity, missing values |
| Very high-dimensional, sparse | Naive Bayes / Linear SVM | Fast, handles high $p$ |
| Need probability calibration | Logistic Regression | Well-calibrated by design |
| Anomaly detection | Isolation Forest / One-Class SVM | No need for labeled anomalies |
| Clustering unknown groups | K-Means / DBSCAN | Depends on cluster shapes |
| Need feature selection | Lasso / Elastic Net | Built-in sparsity |
| Image/Text/Sequence | Deep Learning | Feature learning |
