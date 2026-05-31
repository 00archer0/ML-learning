# Module 15: Recommendation Systems

---

> 📝 **Why recommendation systems matter:** Netflix estimates that its recommendation engine saves it **$1 billion per year** by reducing churn. Amazon attributes **35% of its revenue** to recommendations. Understanding how they work is essential for ML interviews.

---

## 15.1 The Recommendation Problem

**Goal:** Predict how much a user will **like** an item they haven't seen yet, and recommend the most likely-to-be-liked items.

**Formally:** Given a user-item interaction matrix $R$ (mostly empty), predict the missing entries:

```
             Items
           i1  i2  i3  i4  i5  i6
User u1  [ 5   3   -   -   4   - ]
User u2  [ -   -   4   3   -   5 ]      - = unknown rating
User u3  [ 3   -   -   5   -   - ]      Goal: Fill in the blanks!
User u4  [ -   4   -   -   -   3 ]
User u5  [ -   -   5   -   -   4 ]
```

---

## 15.2 Types of Recommendation Systems

### 15.2.1 Overview

```
Recommendation Systems
├── Content-Based Filtering
│   └── "Recommend items similar to what you liked"
├── Collaborative Filtering
│   ├── User-Based CF
│   │   └── "People similar to you liked this"
│   ├── Item-Based CF
│   │   └── "Items similar to ones you liked"
│   └── Matrix Factorization
│       └── "Learn latent factors for users & items"
├── Hybrid Methods
│   └── Combine content + collaborative
└── Knowledge-Based
    └── "Based on explicit user requirements"
```

---

## 15.3 Content-Based Filtering

### 15.3.1 Core Idea

Recommend items **similar to items the user has liked before**, based on item **features**.

**Example:**
- You liked the movie "Inception" → Features: Sci-Fi, Thriller, Christopher Nolan, Leonardo DiCaprio
- Recommend: "Interstellar" → Features: Sci-Fi, Christopher Nolan → **High similarity!**

### 15.3.2 How It Works

**Step 1: Build Item Profiles**

Create a feature vector for each item:

```
Movie         | Sci-Fi | Action | Romance | Nolan | DiCaprio
──────────────|--------|--------|---------|-------|─────────
Inception     |   1    |   1    |    0    |   1   |    1
Interstellar  |   1    |   0    |    0    |   1   |    0
Titanic       |   0    |   0    |    1    |   0   |    1
The Dark Knight|  0    |   1    |    0    |   1   |    0
```

For text items (articles, books), use **TF-IDF** vectors from the text content.

**Step 2: Build User Profiles**

The user profile is an **aggregate of the item profiles** the user has liked:

$$\text{user\_profile}(u) = \frac{1}{|I_u|}\sum_{i \in I_u} r_{ui} \cdot \text{item\_profile}(i)$$

> 🗣️ **In plain English:** Take every item the user rated, multiply each item's feature vector by the rating the user gave it, add them all up, then divide by the number of items. It's just a **weighted average** of the item features, where higher-rated items count more.
>
> *Example:* If you gave Inception a 5 and Titanic a 2, Inception's features (Sci-Fi, Nolan) get 5× weight, while Titanic's features (Romance, DiCaprio) only get 2×. Your profile ends up looking much more "Sci-Fi/Nolan" than "Romance."

Where $I_u$ is the set of items user $u$ has rated, and $r_{ui}$ is the rating.

**Step 3: Compute Similarity**

For a new item $j$, compute similarity to the user profile using **cosine similarity**:

$$\text{sim}(\text{user}, \text{item}_j) = \frac{\text{user\_profile} \cdot \text{item\_profile}_j}{\|\text{user\_profile}\| \cdot \|\text{item\_profile}_j\|}$$

> 🗣️ **In plain English:** Measure the **angle** between the user's taste vector and the item's feature vector.
> - **Numerator (top):** Dot product = multiply matching features together and add up → tells you how much they overlap.
> - **Denominator (bottom):** Divide by both vector lengths so the result is always between -1 and 1, regardless of scale.
> - **Result close to 1** → user profile and item point in the same direction → **good match!**
> - **Result close to 0** → no relationship.

Recommend items with the highest similarity scores.

### 15.3.3 Advantages & Limitations

| ✅ Advantages | ❌ Limitations |
|---|---|
| **No cold start for items** — can recommend new items with known features | **Limited discovery** — only recommends similar items (filter bubble) |
| **Transparent** — can explain why (shared features) | **Overspecialization** — never surprises the user |
| **No need for other users' data** | **Feature engineering required** — need good item features |
| **Works with single user** | **Can't capture complex user preferences** |

---

## 15.4 Collaborative Filtering

### 15.4.1 Core Idea

Use the **wisdom of the crowd** — recommend items based on what **similar users** liked, or based on **similar items** that the user liked.

No item features needed! Only the user-item interaction matrix.

### 15.4.2 User-Based Collaborative Filtering

**Intuition:** "People who are similar to you liked this item."

**Step-by-step algorithm:**

**Step 1: Compute User Similarity**

For users $u$ and $v$, compute similarity using their shared ratings:

**Pearson Correlation:**
$$\text{sim}(u, v) = \frac{\sum_{i \in I_{uv}}(r_{ui} - \bar{r}_u)(r_{vi} - \bar{r}_v)}{\sqrt{\sum_{i \in I_{uv}}(r_{ui} - \bar{r}_u)^2}\sqrt{\sum_{i \in I_{uv}}(r_{vi} - \bar{r}_v)^2}}$$

> 🗣️ **In plain English:** For every movie **both** users have rated:
> 1. For each user, ask: "Did you rate this **above or below** your personal average?" (that's the `rating - mean` part)
> 2. Multiply those two differences together for each movie.
>    - Both above average → **positive** (you agree it's good)
>    - Both below average → **positive** (you agree it's bad)
>    - One above, one below → **negative** (you disagree)
> 3. Add up all those products (numerator).
> 4. Divide by the lengths (denominator) to normalize to a -1 to +1 scale.
>
> **Result:** +1 = perfectly agree, 0 = no pattern, -1 = perfectly opposite tastes.

Where $I_{uv}$ is the set of items both users have rated, and $\bar{r}_u$ is user $u$'s mean rating.

**Why Pearson over Cosine?** Pearson accounts for different rating scales — user $u$ might rate everything high (4-5), while user $v$ rates low (1-3), but they agree on which items are better.

**Step 2: Find Top-$k$ Similar Users (Neighbors)**

For the target user $u$, find the $k$ users with the highest similarity.

**Step 3: Predict Rating**

Predict user $u$'s rating for item $i$ as a **weighted average** of similar users' ratings:

$$\hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in N(u)} \text{sim}(u,v) \cdot (r_{vi} - \bar{r}_v)}{\sum_{v \in N(u)} |\text{sim}(u,v)|}$$

> 🗣️ **In plain English:**
> 1. Start with **your** average rating (your baseline).
> 2. Look at each similar neighbor: did they rate this item **above or below their own average**? (that's `r_vi - mean_v`)
> 3. Weight each neighbor's opinion by **how similar** they are to you. (More similar neighbors get more say.)
> 4. Add that weighted adjustment to your baseline.
>
> *Think of it as:* "I usually rate things 3.5. My similar friends rated this movie above their averages, so I'd probably rate it above mine too."

**Worked example:**

```
User similarity to Alice:
  Bob:   sim = 0.8    rated Movie X: 5
  Carol: sim = 0.6    rated Movie X: 4
  Dave:  sim = 0.3    rated Movie X: 2

Alice's mean rating: 3.5
Bob's mean rating: 3.0, Carol's: 3.5, Dave's: 4.0

Predict Alice's rating for Movie X:
  = 3.5 + [0.8×(5-3.0) + 0.6×(4-3.5) + 0.3×(2-4.0)] / (0.8 + 0.6 + 0.3)
  = 3.5 + [0.8×2 + 0.6×0.5 + 0.3×(-2)] / 1.7
  = 3.5 + [1.6 + 0.3 - 0.6] / 1.7
  = 3.5 + 1.3/1.7
  = 3.5 + 0.76 = 4.26

Prediction: Alice would rate Movie X ≈ 4.3 → Recommend!
```

### 15.4.3 Item-Based Collaborative Filtering

**Intuition:** "Items that are similar to items you liked."

**Key difference from User-Based:** Instead of finding similar users, find similar **items**.

**Step-by-step:**

**Step 1: Compute Item Similarity**

Compare items by the ratings they received from the same users:

$$\text{sim}(i, j) = \frac{\sum_{u \in U_{ij}}(r_{ui} - \bar{r}_i)(r_{uj} - \bar{r}_j)}{\sqrt{\sum(r_{ui} - \bar{r}_i)^2}\sqrt{\sum(r_{uj} - \bar{r}_j)^2}}$$

> 🗣️ **In plain English:** Same idea as user similarity, but **flipped**. For every user who rated **both** items, check: when people rate item $i$ above average, do they also rate item $j$ above average? If yes → the items are similar.
>
> *Example:* If most people who loved "The Dark Knight" also loved "Inception," these two movies get a high similarity score.

**Step 2: Predict Rating**

$$\hat{r}_{ui} = \frac{\sum_{j \in N(i)} \text{sim}(i, j) \cdot r_{uj}}{\sum_{j \in N(i)} |\text{sim}(i, j)|}$$

> 🗣️ **In plain English:** To predict your rating for a movie, look at **similar movies you already rated**. Take a weighted average of your ratings on those similar movies — movies that are *more* similar to the target get more weight.
>
> *Example:* Predicting your rating for Inception → you rated The Dark Knight (similar, sim=0.9) a 5, and Titanic (less similar, sim=0.2) a 3. The prediction leans heavily toward 5.

Where $N(i)$ = set of items similar to $i$ that user $u$ has rated.

### 15.4.4 User-Based vs. Item-Based

| | **User-Based** | **Item-Based** |
|---|---|---|
| **Finds** | Similar users | Similar items |
| **Stability** | Users' tastes change → unstable | Item similarities are stable |
| **Scalability** | Slow if many users | **Preferred in practice** (precompute item similarities) |
| **Sparsity** | Needs many shared ratings | Handles sparsity better |
| **Used by** | Research | **Amazon, Netflix (early)** |

> 🔑 **Item-Based CF is preferred in practice** because item similarities are more stable and can be precomputed.

### 15.4.5 Matrix Factorization

**The big idea:** Decompose the sparse user-item matrix into two low-rank matrices that capture **latent factors**.

$$R \approx U \times V^T$$

> 🗣️ **In plain English:** Instead of storing a giant table of (users × items) with mostly empty cells, describe each user and each item with a **short list of numbers** (a vector of $k$ values). To predict a rating, just **dot-product** the user's vector with the item's vector.
>
> *Analogy:* Think of it like dating profiles. Each user has a "taste profile" (likes action: 0.9, likes romance: 0.1, ...) and each movie has a "content profile" (is action: 0.8, is romance: 0.3, ...). Multiply matching traits and add up → that's the predicted rating.

Where:
- $R$ is the $m \times n$ rating matrix (users × items)
- $U$ is $m \times k$ (user latent factors) — each user becomes a short vector of $k$ numbers
- $V$ is $n \times k$ (item latent factors) — each item becomes a short vector of $k$ numbers
- $k$ is the number of latent factors (typically 20-200)

```
Rating Matrix R          ≈        U            ×         V^T
(users × items)             (users × k)           (k × items)

[ 5  3  -  -  4  - ]    [ u₁₁ u₁₂ u₁₃ ]    [ v₁₁ v₂₁ v₃₁ v₄₁ v₅₁ v₆₁ ]
[ -  -  4  3  -  5 ]  ≈ [ u₂₁ u₂₂ u₂₃ ]  × [ v₁₂ v₂₂ v₃₂ v₄₂ v₅₂ v₆₂ ]
[ 3  -  -  5  -  - ]    [ u₃₁ u₃₂ u₃₃ ]    [ v₁₃ v₂₃ v₃₃ v₄₃ v₅₃ v₆₃ ]
[ -  4  -  -  -  3 ]    [ u₄₁ u₄₂ u₄₃ ]
[ -  -  5  -  -  4 ]    [ u₅₁ u₅₂ u₅₃ ]

Predicted rating: r̂ᵤᵢ = uᵤ · vᵢ (dot product of user and item vectors)
```

> 🗣️ **Reading the diagram:** Each user row in $U$ is that user's "taste DNA" (3 numbers here). Each item column in $V^T$ is that item's "personality DNA." Multiply them together (dot product) → predicted rating. All the `-` blanks get filled in!

**What are "latent factors"?**

These are hidden dimensions that the model **discovers automatically**. For movies, they might correspond to:
- Factor 1: How much of a "drama" vs "comedy" it is
- Factor 2: How "mainstream" vs "indie"
- Factor 3: How "dark/serious" vs "lighthearted"

The model doesn't know these labels — it discovers the structure from data.

---

### 💡 The Big Picture: How Matrix Factorization, SVD, and ALS Connect

If you are confused about how these three terms fit together, think of them as different parts of building a house:

```
┌────────────────────────────────────────────────────────────────────────┐
│ 1. THE GOAL (Concept): Matrix Factorization                            │
│    "We want to represent Users and Items as small, dense vectors."     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ 2. THE FORMULATION (Model / Objective): SVD / Funk SVD                 │
│    "This is the specific math formula and loss function we want to      │
│     minimize (using ratings, user biases, item biases, and L2 reg)."   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                         ┌──────────┴──────────┐
                         ▼                     ▼
┌───────────────────────────────────┐ ┌───────────────────────────────────┐
│ 3a. SOLVER A: SGD                 │ │ 3b. SOLVER B: ALS                 │
│     (Stochastic Gradient Descent) │ │     (Alternating Least Squares)   │
│     Update both User & Item       │ │     Fix Users, solve for Items.   │
│     vectors slightly with each    │ │     Then fix Items, solve for     │
│     rating, step-by-step.         │ │     Users. Repeat. (Parallelizable)│
└───────────────────────────────────┘ └───────────────────────────────────┘
```

#### 1. Matrix Factorization is the **Concept / Goal**
It is the generic name for any method that takes a giant user-item matrix $R$ and splits it into $U \times V^T$. It is the *philosophy* of using latent factors.

#### 2. SVD (Singular Value Decomposition) is the **Mathematical Inspiration & Model**
*   **Pure SVD:** A classical math theorem that does this split perfectly—but *only* if the matrix has no missing values. Since 99% of a rating matrix is missing, pure SVD doesn't work.
*   **Funk SVD (Regularized SVD):** The machine learning adaptation. It says: *"Let's write a formula that simulates SVD but only measures the error on the ratings we actually know, while using regularization to prevent overfitting."* When people say "SVD" in recommendation systems, they almost always mean **Funk SVD**.

#### 3. ALS (Alternating Least Squares) is the **Optimization Algorithm (Solver)**
Once you have the Funk SVD math formula (the objective function), how do you actually find the optimal numbers to put in $U$ and $V$? You need an optimization solver:
*   **SGD (Stochastic Gradient Descent):** You look at a rating, calculate the prediction error, and tweak the user and item vectors slightly in the direction that reduces error. Do this millions of times.
*   **ALS (Alternating Least Squares):** Since multiplying $U$ and $V$ makes the math non-linear and hard to solve all at once, ALS simplifies it:
    1. Act like the user vectors ($U$) are permanent. Now the math is simple linear regression! Solve for the perfect item vectors ($V$) in one step.
    2. Act like the item vectors ($V$) are permanent. Solve for the perfect user vectors ($U$) in one step.
    3. Alternate back and forth until the numbers stop changing.

---

#### SVD (Singular Value Decomposition)

The mathematical foundation. Decompose $R$ into:

$$R = U \Sigma V^T$$

> 🗣️ **In plain English:** SVD is a standard math technique that splits any matrix into three pieces: user directions ($U$), importance weights ($\Sigma$), and item directions ($V^T$). The $\Sigma$ values tell you which latent factors matter most — you can throw away the small ones and keep only the top $k$ to get a compact approximation.

Where:
- $U$ = left singular vectors (user factors)
- $\Sigma$ = diagonal matrix of singular values (importance of each factor)
- $V^T$ = right singular vectors (item factors)

**Problem:** Standard SVD can't handle **missing values** (most of the matrix is unknown!).

**Solution: Regularized SVD (a.k.a. Funk SVD)**

Minimize the prediction error only on **known** ratings:

$$\min_{U, V} \sum_{(u,i) \in \text{known}} (r_{ui} - \mathbf{u}_u \cdot \mathbf{v}_i)^2 + \lambda(\|\mathbf{u}_u\|^2 + \|\mathbf{v}_i\|^2)$$

> 🗣️ **In plain English:** Find user vectors and item vectors that, when dot-producted together, give predictions **as close as possible** to the actual ratings we know. The first part `(actual - predicted)²` is the **error** we want to minimize. The second part `λ(...)` is **regularization** — it penalizes huge vector values to prevent overfitting (same idea as in linear regression).
>
> **Key insight:** We only look at cells where we **have** ratings — we ignore the blanks during training, but the learned vectors let us predict them.

**With biases** (critical for practical performance):

$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{u}_u \cdot \mathbf{v}_i$$

> 🗣️ **In plain English — four pieces added together:**
>
> | Piece | What it captures | Example |
> |-------|------------------|---------|
> | $\mu$ (global average) | The overall average rating on the platform | "Most ratings are around 3.5" |
> | $b_u$ (user bias) | Some users are generous, others are harsh | "Alice rates everything +0.5 above average" |
> | $b_i$ (item bias) | Some movies are just popular, others aren't | "The Godfather is +1.2 above average" |
> | $\mathbf{u}_u \cdot \mathbf{v}_i$ (interaction) | The unique match between **this** user and **this** item | "Alice specifically loves crime dramas" |
>
> **Prediction = baseline + personal match**

Where:
- $\mu$ = global average rating
- $b_u$ = user bias (e.g., "this user rates everything high")
- $b_i$ = item bias (e.g., "this movie is generally popular")
- $\mathbf{u}_u \cdot \mathbf{v}_i$ = user-item interaction

#### ALS (Alternating Least Squares)

An optimization technique for matrix factorization:

1. Fix $V$, optimize $U$ (closed-form least squares solution)
2. Fix $U$, optimize $V$ (closed-form least squares solution)
3. Repeat until convergence

**Advantage:** Each step has a **closed-form solution** → faster convergence. Also easily parallelizable (used in Spark MLlib).

### 15.4.6 Advantages & Limitations of Collaborative Filtering

| ✅ Advantages | ❌ Limitations |
|---|---|
| **No feature engineering needed** | **Cold start problem** |
| **Can discover unexpected recommendations** | **Sparsity** — most users rate few items |
| **Works across domains** | **Popularity bias** — tends to recommend popular items |
| **Improves as more data arrives** | **Scalability** — similarity computation is expensive |

---

## 15.5 Hybrid Methods

Combine content-based and collaborative filtering to get the best of both worlds.

### 15.5.1 Approaches

| Strategy | How It Works | Example |
|----------|-------------|---------|
| **Weighted** | Combine scores from both methods | $\text{score} = \alpha \cdot \text{CF\_score} + (1-\alpha) \cdot \text{CB\_score}$ |
| **Switching** | Use one method or the other depending on the situation | Use content-based for new items (cold start), CF otherwise |
| **Feature Augmentation** | Use output of one as input to the other | Use CF to generate features, then feed to content-based model |
| **Meta-Level** | One model produces a representation used by the other | Content-based creates user profiles, CF uses them |
| **Cascade** | One method refines the results of the other | CF generates candidates, content-based re-ranks |

> 🔑 **Netflix and most modern systems use hybrid approaches.** Pure content-based or pure CF is rarely used in production.

---

## 15.6 Implicit vs. Explicit Feedback

### 15.6.1 Types of Feedback

| Type | Definition | Examples | Pros | Cons |
|------|-----------|----------|------|------|
| **Explicit** | User actively provides a rating | Star ratings, thumbs up/down, reviews | Clear signal of preference | Rare — most users don't rate |
| **Implicit** | Inferred from user behavior | Clicks, purchase history, watch time, page views, search queries | Abundant — every interaction counts | Ambiguous — clicking ≠ liking |

### 15.6.2 Handling Implicit Feedback

**Key challenge:** With explicit feedback, a rating of 1 means "disliked." With implicit feedback, the **absence** of an interaction is ambiguous — did the user dislike it, or just not see it?

**Solution: Weighted Matrix Factorization (Hu et al., 2008)**

Define:
- $p_{ui}$: **preference** — binary (1 if user interacted with item, 0 otherwise)
- $c_{ui}$: **confidence** — how confident we are in this preference (based on frequency of interaction)

$$c_{ui} = 1 + \alpha \cdot r_{ui}$$

> 🗣️ **In plain English:** Confidence starts at 1 (minimum). Every additional interaction (click, play, purchase) increases our confidence. If you watched a show 20 times, we're **very confident** you like it. If you clicked once, we're only slightly confident.

Where $r_{ui}$ = number of interactions (clicks, plays, etc.), and $\alpha$ controls the confidence scaling.

Minimize:
$$\min_{U,V} \sum_{u,i} c_{ui}(p_{ui} - \mathbf{u}_u \cdot \mathbf{v}_i)^2 + \lambda(\|\mathbf{U}\|^2 + \|\mathbf{V}\|^2)$$

> 🗣️ **In plain English:** Same matrix factorization idea as before, but now:
> - Instead of predicting a 1-5 rating, we predict **yes/no** (did they interact?)
> - Each prediction error is **weighted by confidence** — getting a high-confidence example wrong is penalized much more than getting a low-confidence one wrong.
> - We loop over **ALL** user-item pairs (not just known ones), because "no interaction" is also a (low-confidence) signal.
>
> *Think of it as:* "I'm pretty sure you like songs you played 50 times. I'm less sure about songs you never played — maybe you just haven't discovered them yet."

---

## 15.7 The Cold Start Problem

One of the biggest challenges in recommendation systems.

| Type | Problem | Solutions |
|------|---------|----------|
| **New User** | No interaction history → can't find similar users or build a profile | Ask for initial preferences (onboarding), use demographics, recommend popular items |
| **New Item** | No user interactions → can't compute item similarity | Use content features, promote to a subset of users to collect data |
| **New System** | No data at all | Start with content-based or popularity-based, collect data, gradually add CF |

**Practical strategies:**

```
New User Cold Start:
  1. Show popular items first
  2. Ask "What genres do you like?" (onboarding)
  3. Use demographic-based recommendations initially
  4. Switch to CF after 10-20 interactions

New Item Cold Start:
  1. Use content features (genre, description, etc.)
  2. "Exploration" strategy: show to random users, collect feedback
  3. Leverage metadata similarity to existing items
```

---

## 15.8 Evaluation of Recommendation Systems

### 15.8.1 Offline Metrics

#### Rating Prediction Accuracy

| Metric | Formula | What it Measures |
|--------|---------|-----------------|
| **RMSE** | $\sqrt{\frac{1}{n}\sum(r_{ui} - \hat{r}_{ui})^2}$ | How accurate are the predicted ratings |
| **MAE** | $\frac{1}{n}\sum|r_{ui} - \hat{r}_{ui}|$ | Same, but less sensitive to large errors |

> 🗣️ **In plain English:**
> - **RMSE:** For each prediction, compute (actual - predicted), square it, average all of them, then take the square root. **Punishes big misses hard** (squaring makes a 3-point error 9× worse than a 1-point error).
> - **MAE:** For each prediction, compute |actual - predicted| (ignore sign), then average. **Treats all errors equally** — a 3-point miss is just 3× worse than a 1-point miss.
>
> *Lower is better for both.*

#### Ranking Quality (More Important!)

In practice, we care about **which items appear at the top** of the recommendation list:

| Metric | What it Measures |
|--------|-----------------|
| **Precision@$K$** | Of the top $K$ recommended items, how many did the user actually like? |
| **Recall@$K$** | Of all items the user liked, how many are in the top $K$? |
| **MAP@$K$** (Mean Average Precision) | Average of Precision@$k$ for $k = 1, 2, ..., K$. Rewards putting relevant items **earlier** in the list. |
| **NDCG@$K$** (Normalized Discounted Cumulative Gain) | Measures ranking quality with **graded relevance** (a 5-star item is more important than a 3-star item). Uses log-discount for position. |

> 🗣️ **In plain English (these four):**
> - **Precision@K:** You recommend 10 movies. The user actually liked 7 of them. Precision@10 = 7/10 = 70%. *"How many of my recommendations were hits?"*
> - **Recall@K:** The user liked 20 movies total. Your top 10 list contains 7 of them. Recall@10 = 7/20 = 35%. *"What fraction of the good stuff did I surface?"*
> - **MAP@K:** Precision@K but computed at every position (1, 2, ..., K) and averaged. This **rewards putting good items at the top**. Getting a hit at position 1 matters more than a hit at position 10.
> - **NDCG@K:** Like MAP but for **graded relevance** — a 5-star hit at position 1 is worth much more than a 3-star hit at position 5.

**NDCG@$K$ explained:**

$$\text{DCG@}K = \sum_{k=1}^{K} \frac{2^{r_k} - 1}{\log_2(k + 1)}$$

$$\text{NDCG@}K = \frac{\text{DCG@}K}{\text{Ideal DCG@}K}$$

Where $r_k$ is the relevance score of the item at position $k$.

> 🗣️ **In plain English:**
> - **DCG:** For each position in your list, take the item's relevance ($2^{relevance} - 1$, so a 5-star item counts way more than a 3-star one), then **divide by log of the position** (items lower in the list get discounted — position 1 gets full credit, position 10 gets ~30% credit).
> - **NDCG:** Divide the DCG you got by the **best possible DCG** (the "perfect" ranking). Result is between 0 and 1. **1.0 = perfect ranking order.**
>
> *Think of it like:* "Did you put the best stuff at the very top, or did the user have to scroll?"

### 15.8.2 Online Metrics (A/B Testing)

Offline metrics don't always correlate with real-world performance. The gold standard is **A/B testing**:

| Metric | What to Measure |
|--------|----------------|
| **Click-Through Rate (CTR)** | Do users click on recommendations? |
| **Conversion Rate** | Do recommendations lead to purchases/engagement? |
| **Time on Platform** | Does the user stay longer? |
| **User Retention** | Do users come back? |
| **Revenue per User** | Bottom-line business impact |

---

## 15.9 Practical System Design

A production recommendation system is much more than an algorithm:

```
┌─────────────────────────────────────────────────────────────┐
│                 Recommendation Pipeline                      │
│                                                              │
│  Data Collection  →  Feature    →  Candidate  →  Ranking  → │ Recommendations
│  (interactions,      Engineering   Generation    (Rerank     │ (Top-K items)
│   user profiles,     (user/item    (recall       candidates  │
│   item metadata)     features)     1000→100)    with model)  │
│                                                              │
│                     └──── Offline (batch) ─────┘             │
│                                └──── Online (real-time) ─────┘│
└─────────────────────────────────────────────────────────────┘
```

**Two-stage architecture:**
1. **Candidate Generation (Recall):** Quickly narrow millions of items to ~100-1000 candidates using simple models (e.g., ANN similarity search, popularity)
2. **Ranking:** Use a sophisticated model to rank the candidates and select the top $K$

---

## 15.10 Interview Questions

1. **Compare content-based and collaborative filtering.** What are the pros and cons of each?
2. **Explain User-Based vs. Item-Based CF.** Why is Item-Based preferred in practice?
3. **What is matrix factorization?** Walk through how it works for recommendation.
4. **What are latent factors?** How do they capture user preferences?
5. **What is the cold start problem?** How would you handle a new user?
6. **Explain implicit vs explicit feedback.** How does the modeling differ?
7. **What is NDCG?** Why is it preferred over simple accuracy for recommendations?
8. **Design a movie recommendation system** for a streaming platform. Walk through the end-to-end pipeline.
9. **How would you evaluate a recommendation system** in production?
10. **What are hybrid recommendation methods?** Why are they preferred?

---

*← Previous: Module 14 — Anomaly Detection | Next: Module 16 — Model Interpretability & Explainability →*
