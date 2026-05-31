# Module 16: Model Interpretability & Explainability

---

> 📝 **Why interpretability is critical:** A model that predicts a loan should be denied is useless if you can't explain **why**. Regulators, stakeholders, and users demand explanations. In interviews, showing you understand SHAP and LIME signals real-world ML maturity.

---

## 16.1 Why Interpretability Matters

### 16.1.1 The Interpretability-Accuracy Tradeoff

```
Interpretability
     ▲
     │ Linear Regression
     │   Logistic Regression
     │     Decision Trees
     │       Rule-Based Systems
     │
     │         Random Forest
     │           Gradient Boosting
     │
     │             Neural Networks
     │               Deep Learning
     │                 Ensemble Stacks
     └──────────────────────────────────► Accuracy/Complexity
     
     More complex models are often more accurate,
     but harder to explain.
```

### 16.1.2 When Interpretability Is Required

| Scenario | Why |
|----------|-----|
| **Regulated industries** (banking, healthcare, insurance) | Legal requirement (GDPR "right to explanation", ECOA, FCRA) |
| **High-stakes decisions** (medical diagnosis, criminal justice) | Lives depend on it — need to catch model errors |
| **Debugging & Trust** | If a model makes a wrong prediction, you need to know why |
| **Feature engineering** | Understanding what drives predictions helps create better features |
| **Stakeholder buy-in** | Business leaders won't deploy a "black box" they don't understand |

### 16.1.3 Interpretability vs. Explainability

| Term | Meaning |
|------|---------|
| **Interpretable model** | The model is **inherently** understandable (e.g., linear regression: "salary increases by $5K per year of experience") |
| **Explainable model** | The model is a black box, but we use **external tools** (SHAP, LIME) to explain its predictions |

> 🔑 **Interpretable = transparent by design.** Explainable = opaque model + post-hoc explanation tool.

---

## 16.2 Global Interpretability

Global methods explain the model's **overall behavior** — what features matter most across the entire dataset.

### 16.2.1 Feature Importance

#### Tree-Based Feature Importance (Mean Decrease in Impurity — MDI)

**How it works:** For each feature, sum the total reduction in impurity (Gini or entropy) across all splits using that feature, across all trees.

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100).fit(X_train, y_train)
importances = rf.feature_importances_  # MDI importance
```

**Visual:**
```
Feature Importance (MDI)
  Income       ████████████████████  0.35
  Credit Score ██████████████        0.25
  Age          ███████████           0.18
  Loan Amount  ████████              0.12
  Employment   ████                  0.06
  Zip Code     ██                    0.04
```

> ⚠️ **MDI is biased toward high-cardinality features.** A feature with many unique values (like a random ID) gets more chances to split and appears artificially important. This is a known flaw.

#### Permutation Importance (Model-Agnostic)

**The idea:** If a feature is important, **shuffling its values** should hurt the model's performance significantly. If it's not important, shuffling makes no difference.

**Algorithm:**
```
1. Train the model and compute baseline score on validation set
2. For each feature f:
   a. Randomly shuffle the values of feature f in the validation set
   b. Recompute the model's score
   c. Importance(f) = baseline_score - shuffled_score
3. Repeat multiple times for stability
```

**Step-by-step example:**

```
Original validation accuracy: 0.92

Shuffle "Income":
  New accuracy: 0.78
  Importance = 0.92 - 0.78 = 0.14 ← Very important!

Shuffle "Zip Code":
  New accuracy: 0.91
  Importance = 0.92 - 0.91 = 0.01 ← Not important

Shuffle "Age":
  New accuracy: 0.85
  Importance = 0.92 - 0.85 = 0.07 ← Moderately important
```

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42)
print(result.importances_mean)  # Mean importance across repeats
```

**Advantages over MDI:**

| | MDI | Permutation |
|---|---|---|
| **Bias** | Biased toward high-cardinality features | ❌ Unbiased |
| **Correlation handling** | Doesn't account for correlated features | Distributes importance among correlated features |
| **Model-agnostic** | ❌ Tree-based only | ✅ Works with any model |
| **Computed on** | Training data | Validation data (avoids overfitting bias) |

> ⚠️ **Permutation importance with correlated features:** If features A and B are highly correlated, shuffling A doesn't hurt much (the model still has B). Both features appear unimportant, even though the pair is crucial. Solution: use **grouped permutation** or SHAP.

#### Drop-Column Importance (Gold Standard)

**The most reliable method**, but the most expensive:

```
1. Train model with ALL features → baseline_score
2. For each feature f:
   a. Train a NEW model WITHOUT feature f
   b. Compute score
   c. Importance(f) = baseline_score - new_score
```

**Why it's expensive:** You must retrain the model $p$ times (once per feature). For large datasets and complex models, this is prohibitive.

**Why it's the gold standard:** It directly measures the information lost when a feature is removed.

### 16.2.2 Partial Dependence Plots (PDP)

**Question:** How does a single feature affect the prediction, on average?

**How PDP works:**

1. Choose a feature $x_s$ you want to analyze
2. Create a grid of values for $x_s$
3. For each grid value:
   a. Set **all** samples to have that value for $x_s$
   b. Predict using the model
   c. Average the predictions
4. Plot: grid values (x-axis) vs. average prediction (y-axis)

**Mathematically:**

$$\hat{f}_s(x_s) = \frac{1}{n}\sum_{i=1}^{n} \hat{f}(x_s, \mathbf{x}_C^{(i)})$$

Where $\mathbf{x}_C^{(i)}$ are the values of all other features for sample $i$.

**Example PDP:**

```
Predicted Price
  $500K │                     ·····
        │                ·····
  $400K │           ·····
        │       ····
  $300K │   ····
        │ ··
  $200K │·
        └────────────────────────── Square Footage
         500  1000  1500  2000  2500
         
  Interpretation: House price increases with square footage,
  with diminishing returns above ~2000 sqft.
```

```python
from sklearn.inspection import PartialDependenceDisplay

PartialDependenceDisplay.from_estimator(model, X_train, features=[0, 1, (0, 1)])
# features=[0, 1] → individual PDPs
# features=[(0,1)] → 2D interaction PDP
```

> ⚠️ **PDP assumes features are independent.** If features are correlated (e.g., square footage and number of rooms), PDP creates **unrealistic combinations** (e.g., 3000 sqft with 1 room) that inflate/deflate the partial dependence.

### 16.2.3 Accumulated Local Effects (ALE)

**ALE solves PDP's correlation problem.**

**Key difference:** Instead of marginalizing over all other features (PDP), ALE computes effects **locally** using small perturbations of actual data.

**How ALE works:**
1. Divide the feature range into small intervals (bins)
2. For each interval, compute the **difference** in predictions when moving from the lower to upper edge of the interval
3. Accumulate these differences from left to right

**Result:** Shows the effect of a feature **conditional on its actual neighborhood**, not averaged over unrealistic combinations.

| | **PDP** | **ALE** |
|---|---|---|
| **Correlated features** | ❌ Creates unrealistic combinations | ✅ Handles correctly |
| **Interpretation** | Average prediction at value $x$ | **Change** in prediction relative to average |
| **Speed** | Can be slow (predicts on all samples × grid) | Faster (only predicts on actual data) |
| **When to use** | Features are uncorrelated | Features may be correlated (general use) |

> 🔑 **Default recommendation:** Use **ALE** unless features are known to be uncorrelated.

---

## 16.3 Local Interpretability

Local methods explain **individual predictions** — "Why did the model predict $X$ for this specific sample?"

### 16.3.1 LIME (Local Interpretable Model-Agnostic Explanations)

**Core idea:** Approximate the complex model's behavior **around a specific prediction** with a simple, interpretable model (like linear regression).

**The intuition:**

```
A complex model might have a very non-linear decision boundary globally,
but LOCALLY (around one specific point), the boundary is approximately linear.

Global model:               Local approximation:
  ·  ·  ·                     ·  ·  ·
 ·   ·  ·  · ·              ·   ·  ·  · ·
  ~~~~~·~~  ·                  ────·──  ·      ← Simple linear model
 ·  ★ ·  ·  ·                ·  ★ ·  ·  ·        fits well locally!
  · · · · ·  ·                · · · · ·  ·
 · ·  · ·                    · ·  · ·
```

**Algorithm step by step:**

**Step 1: Generate Perturbations**

Create many perturbed samples around the point of interest by randomly modifying feature values:

```
Original sample:  [Income=80K, Age=35, Credit=720, Debt=5K]

Perturbed samples:
  [Income=65K, Age=35, Credit=720, Debt=5K]  ← changed income
  [Income=80K, Age=42, Credit=680, Debt=5K]  ← changed age, credit
  [Income=90K, Age=35, Credit=720, Debt=8K]  ← changed income, debt
  ... (hundreds of perturbations)
```

**Step 2: Get Predictions from the Black Box**

Feed all perturbed samples through the original model to get predictions.

**Step 3: Weight by Proximity**

Perturbations closer to the original point get higher weights (using an exponential kernel):

$$w_i = \exp\left(-\frac{d(x, x_i)^2}{\sigma^2}\right)$$

**Step 4: Fit a Simple Model**

Fit a weighted linear regression on the perturbed samples:

$$\text{explanation}(x) = \arg\min_g \sum_i w_i \cdot (f(x_i) - g(x_i))^2 + \Omega(g)$$

Where $g$ is a simple model (linear) and $\Omega(g)$ is a complexity penalty.

**Step 5: Interpret the Coefficients**

The coefficients of the local linear model are the **feature contributions**:

```
LIME Explanation for Loan Denial:
  Income = 80K        →  -0.15  (pushes toward denial)
  Credit Score = 720  →  +0.25  (pushes toward approval)
  Debt = 50K          →  -0.40  (STRONGEST factor for denial)
  Employment = 2 yrs  →  -0.10  (slightly pushes toward denial)
  
  Model prediction: DENY (probability: 0.72)
  Explanation: High debt is the primary reason for denial.
```

```python
import lime
from lime.lime_tabular import LimeTabularExplainer

explainer = LimeTabularExplainer(
    X_train, 
    feature_names=feature_names,
    class_names=['Approved', 'Denied'],
    mode='classification'
)

explanation = explainer.explain_instance(
    X_test[0],           # The instance to explain
    model.predict_proba,  # The black-box model's predict function
    num_features=5        # Top 5 contributing features
)
explanation.show_in_notebook()
```

**Limitations of LIME:**

| Limitation | Explanation |
|-----------|-------------|
| **Instability** | Different runs can give different explanations (random perturbations) |
| **Kernel width sensitivity** | The choice of $\sigma$ (locality) significantly affects results |
| **Linear assumption** | Assumes the local region is approximately linear — may not be true |
| **Perturbation quality** | Random perturbations may create unrealistic samples |

### 16.3.2 SHAP (SHapley Additive exPlanations)

**SHAP is arguably the most important explainability method today.** It provides a unified framework based on **Shapley values** from game theory.

#### The Game Theory Foundation

**Analogy:** Imagine a team of players (features) working together to win a game (make a prediction). How much did each player (feature) contribute to the team's performance?

**Shapley values** answer this fairly by considering **all possible coalitions** of features:

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} \left[f(S \cup \{j\}) - f(S)\right]$$

Where:
- $\phi_j$ = Shapley value (contribution) of feature $j$
- $F$ = set of all features
- $S$ = a subset of features (coalition) that doesn't include $j$
- $f(S)$ = model prediction using only features in $S$
- The formula averages the marginal contribution of feature $j$ over **all possible orderings** of features

**Intuition with a simple example:**

```
Predicting house price with 3 features: Size, Location, Age

Question: What is Size's contribution?

Consider ALL possible orderings:
  Order 1: Size → Location → Age
    Size's contribution = f(Size) - f(∅)
    
  Order 2: Location → Size → Age
    Size's contribution = f(Location, Size) - f(Location)
    
  Order 3: Location → Age → Size
    Size's contribution = f(Location, Age, Size) - f(Location, Age)
    
  Order 4: Age → Size → Location
    Size's contribution = f(Age, Size) - f(Age)
    
  Order 5: Age → Location → Size
    Size's contribution = f(Age, Location, Size) - f(Age, Location)
    
  Order 6: Size → Age → Location
    Size's contribution = f(Size) - f(∅)

SHAP(Size) = average of all these marginal contributions
```

#### SHAP Properties (Why It's Special)

| Property | Meaning | Why It Matters |
|----------|---------|---------------|
| **Local Accuracy** | $f(x) = \phi_0 + \sum_j \phi_j$ | Feature contributions sum to the prediction |
| **Missingness** | If feature $j$ is missing, $\phi_j = 0$ | Missing features have zero contribution |
| **Consistency** | If a feature's contribution increases, its SHAP value doesn't decrease | Monotonic — no paradoxical results |

> 🔑 **SHAP is the ONLY method that satisfies all three properties.** This is what makes it theoretically superior to LIME and other methods.

#### SHAP Variants

| Variant | Speed | Model Type | How It Works |
|---------|:---:|---|---|
| **KernelSHAP** | Slow | Any model (model-agnostic) | Uses weighted sampling to approximate Shapley values |
| **TreeSHAP** | ⚡ Fast | Tree-based (XGBoost, RF, LightGBM) | Exact computation using tree structure ($O(TLD^2)$) |
| **LinearSHAP** | ⚡ Fast | Linear models | Analytical solution |
| **DeepSHAP** | Moderate | Neural networks | Combines DeepLIFT with Shapley values |

> 🔑 **Use TreeSHAP for tree models (XGBoost, LightGBM, Random Forest).** Use KernelSHAP for everything else.

#### SHAP Plots

**1. Waterfall Plot** — Explain a single prediction:

```
Base value (average prediction): 0.45

                   ────────►
  Income=80K       ─0.12    │ ← pushes toward denial
  Debt=50K         ─0.25    │ ← biggest factor!
                            │
  Credit=720       +0.15    │ ← pushes toward approval
  Employment=5yr   +0.08    │ ← pushes toward approval
                            │
  Final prediction: 0.31    ← denial (threshold 0.5)
```

**2. Summary Plot (Beeswarm)** — Global feature importance + direction:

```
Feature         SHAP value distribution
                Low ←──── 0 ────→ High
                
Income          ··●●●●●●●●●○○○○○○○··      Blue=low value, Red=high value
                   ↑ Low income pushes      ↑ High income pushes
                   toward denial              toward approval
                   
Credit Score    ··●●●●●●○○○○○○··
Debt            ···○○○○○○●●●●●●●···         ← High debt pushes toward denial
Age             ··●●●○○○●●··
Employment      ··●●○○●●··
```

**3. Dependence Plot** — Feature effect + interaction:

```
SHAP value
for Income    │                    ○ ○
              │               ○ ○ ○
         0.2  │          ○ ○ ○
              │      ○ ○
         0.0  │──○─○────────────────
              │○ ○
        -0.2  │○
              └──────────────────────── Income
               30K  50K  70K  90K  110K

  Color: Credit Score (interaction)
  ○ = High credit, ● = Low credit
```

```python
import shap

# For tree-based models (fast!)
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# For any model (slower)
explainer = shap.KernelExplainer(model.predict, X_train[:100])
shap_values = explainer.shap_values(X_test)

# Plots
shap.summary_plot(shap_values, X_test)           # Beeswarm
shap.waterfall_plot(shap_values[0])               # Single prediction
shap.dependence_plot("Income", shap_values, X_test) # Dependence
```

### 16.3.3 LIME vs. SHAP Comparison

| | **LIME** | **SHAP** |
|---|---|---|
| **Theory** | Ad-hoc local approximation | Game theory (Shapley values) |
| **Consistency** | ❌ Can be inconsistent | ✅ Guaranteed properties |
| **Stability** | ❌ Different runs → different results | ✅ Deterministic (TreeSHAP) |
| **Global view** | Only local explanations | Both local AND global |
| **Speed** | Fast for single explanations | TreeSHAP: fast; KernelSHAP: slow |
| **Adoption** | Still used in some contexts | **Industry standard** |

> 🔑 **Prefer SHAP over LIME** in most situations. SHAP has stronger theoretical guarantees and provides both local and global explanations.

---

## 16.4 Fairness & Bias in ML

### 16.4.1 What Is Fairness?

A model is **unfair** if it systematically disadvantages certain groups (based on race, gender, age, etc.).

**Types of bias in ML:**

| Source | Example |
|--------|---------|
| **Historical bias** | Training data reflects past discrimination (e.g., fewer women in tech) |
| **Representation bias** | Training data doesn't represent all groups equally |
| **Measurement bias** | Features are measured differently across groups |
| **Aggregation bias** | A single model doesn't work equally well for all subgroups |
| **Evaluation bias** | Benchmarks don't represent all groups |

### 16.4.2 Fairness Metrics

#### Demographic Parity (Statistical Parity)

$$P(\hat{Y} = 1 | A = 0) = P(\hat{Y} = 1 | A = 1)$$

"The probability of a positive prediction should be **equal across groups**."

**Example:** Approval rate should be the same for men and women.

**Problem:** Ignores base rates. If Group A has genuinely higher qualification rates, demographic parity forces the model to approve unqualified candidates from Group B or reject qualified ones from Group A.

#### Equalized Odds

$$P(\hat{Y} = 1 | Y = y, A = 0) = P(\hat{Y} = 1 | Y = y, A = 1) \quad \text{for } y \in \{0, 1\}$$

"Both **True Positive Rate** and **False Positive Rate** should be equal across groups."

**Meaning:** The model should be equally accurate for all groups — same chance of correctly approving qualified applicants AND same chance of incorrectly approving unqualified ones.

#### Equal Opportunity

A relaxed version of equalized odds — only requires equal **True Positive Rates**:

$$P(\hat{Y} = 1 | Y = 1, A = 0) = P(\hat{Y} = 1 | Y = 1, A = 1)$$

"Among truly qualified applicants, the approval rate should be equal across groups."

> ⚠️ **It's mathematically impossible to satisfy all fairness criteria simultaneously** (except in trivial cases). You must choose which metric best fits your context.

### 16.4.3 Detecting Bias

**Step 1:** Check prediction rates across groups:
```python
# Check approval rates by gender
for group in ['male', 'female']:
    mask = X_test['gender'] == group
    rate = model.predict(X_test[mask]).mean()
    print(f"{group}: {rate:.2%} approval rate")
```

**Step 2:** Check error rates across groups:
```python
# Check FPR and TPR by group
from sklearn.metrics import confusion_matrix

for group in ['male', 'female']:
    mask = X_test['gender'] == group
    cm = confusion_matrix(y_test[mask], y_pred[mask])
    tpr = cm[1,1] / (cm[1,0] + cm[1,1])  # Recall
    fpr = cm[0,1] / (cm[0,0] + cm[0,1])
    print(f"{group}: TPR={tpr:.2f}, FPR={fpr:.2f}")
```

**Step 3:** Use SHAP to check if protected attributes have high importance.

### 16.4.4 Mitigating Bias

| Stage | Method | How It Works |
|-------|--------|-------------|
| **Pre-processing** | Re-sampling, Re-weighting | Balance the training data across groups |
| **Pre-processing** | Feature removal | Remove protected attributes (but beware of proxies!) |
| **Pre-processing** | Disparate Impact Remover | Transform features to reduce correlation with protected attribute |
| **In-processing** | Adversarial Debiasing | Add a fairness penalty to the loss function |
| **In-processing** | Constraint-based | Optimize accuracy subject to fairness constraints |
| **Post-processing** | Threshold adjustment | Use different decision thresholds per group to equalize rates |
| **Post-processing** | Reject Option Classification | Give uncertain predictions to a human reviewer |

> ⚠️ **Simply removing the protected attribute is NOT enough.** Other features (zip code, name) can be **proxies** for protected attributes. The model can still discriminate using these proxies.

---

## 16.5 Practical Workflow for Explainability

```
1. DURING MODEL DEVELOPMENT
   └─ Use feature importance (permutation) to validate features make sense
   └─ Use PDP/ALE to understand feature effects
   └─ Check for unexpected patterns

2. FOR INDIVIDUAL PREDICTIONS
   └─ Use SHAP waterfall plots
   └─ Identify top contributing features
   └─ Provide human-readable explanations

3. FOR MODEL AUDIT & COMPLIANCE
   └─ Check fairness metrics across protected groups
   └─ Use SHAP to verify protected attributes aren't dominant
   └─ Document explanations for regulatory review

4. FOR STAKEHOLDER COMMUNICATION
   └─ Use SHAP summary plots for feature overview
   └─ Use PDP for "what-if" scenarios
   └─ Translate SHAP values into business language
```

---

## 16.6 Interview Questions

1. **Why is model interpretability important?** Give real-world examples.
2. **What is the difference between interpretable and explainable models?**
3. **Explain permutation importance.** How does it differ from tree-based feature importance?
4. **What is a Partial Dependence Plot?** What is its main limitation?
5. **How does LIME work?** Walk through the algorithm step by step.
6. **What are SHAP values?** Explain the game theory intuition.
7. **Why is SHAP preferred over LIME?** What properties does SHAP satisfy?
8. **What is TreeSHAP?** Why is it faster than KernelSHAP?
9. **What is demographic parity vs. equalized odds?** When would you use each?
10. **How would you detect and mitigate bias** in a lending model?

---

*← Previous: Module 15 — Recommendation Systems | Next: Module 17 — ML System Design & Production →*
