# Time Series: Scratch → Production — Side-by-Side Problem Comparison

> **How to read this guide**: Each section is one step in the pipeline. The **"Fundamentals"** block tells you *what exists* at that step — the mandatory concepts you must know. Then the table shows *how each problem uses those fundamentals differently*, and *why*.

We compare **5 diverse problems** throughout:

| Abbrev | Problem | Domain | Why It's Interesting |
|--------|---------|--------|----------------------|
| **DF** | Retail Demand Forecasting | E-commerce / Retail | Strong seasonality, promotions, multi-product |
| **SP** | Stock Price Prediction | Finance | Noisy, non-stationary, efficient market hypothesis |
| **AD** | Server Anomaly Detection | DevOps / IT Infra | Unsupervised-ish, real-time, rare events |
| **EF** | Energy Load Forecasting | Utilities / Smart Grid | Multiple seasonalities, weather-dependent, exogenous variables |
| **ET** | Student Engagement & Performance Forecasting | EdTech / Online Learning | Academic-calendar seasonality, content-driven spikes, cold-start for new courses, churn prediction |

---

## Step 1 — Problem Definition & Framing

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Forecasting vs Classification vs Anomaly Detection** | Is output a future value, a category, or a flag? | Determines entire pipeline shape |
| **Univariate vs Multivariate** | One signal or many? | Affects feature engineering & model choice |
| **Forecast Horizon** | How far ahead? (1-step vs multi-step) | Short horizon → simpler models; long → more uncertainty |
| **Granularity / Frequency** | Minute? Hourly? Daily? Monthly? | Drives data volume, seasonality patterns, and compute |
| **Point Forecast vs Probabilistic** | Single number vs distribution/intervals? | Business decisions need uncertainty bounds |
| **Online vs Batch** | Real-time streaming or periodic batch? | Determines architecture (streaming pipeline vs cron job) |

### Problem Comparison

| Aspect | 🛒 Demand Forecasting (DF) | 📈 Stock Prediction (SP) | 🖥️ Anomaly Detection (AD) | ⚡ Energy Forecasting (EF) | 🎓 EdTech Engagement (ET) |
|--------|---------------------------|--------------------------|---------------------------|---------------------------|---------------------------|
| **Task type** | Regression (forecast future sales) | Regression (forecast price/returns) | Anomaly flagging (binary/score) | Regression (forecast load in MW) | **Mixed**: Regression (forecast DAU, course completions) + Classification (will student churn in next 7 days?) |
| **Why this framing?** | Business needs to plan inventory ahead of time | Trader needs predicted direction/magnitude | Ops team needs alerts when something is *wrong* | Grid operator must balance supply = demand | Platform needs to forecast engagement for server capacity, identify at-risk students for intervention, and predict content demand for recommendation |
| **Univariate or Multi?** | **Multivariate** — sales + promotions + holidays + price | **Multivariate** — price + volume + sentiment + macro indicators | **Multivariate** — CPU + memory + disk + network (but each monitored independently too) | **Multivariate** — load + temperature + humidity + calendar | **Multivariate** — DAU + session duration + quiz scores + video completion rate + forum posts + content releases + exam calendar |
| **Horizon** | 7–90 days (inventory lead time) | 1 day to minutes (trading frequency) | **No horizon** — detect anomalies in real-time or near-real-time | 1–48 hours (day-ahead market) | 7–30 days (plan marketing campaigns, server capacity, content pipeline) |
| **Granularity** | Daily or weekly | Minute / hourly / daily | Seconds to minutes | Hourly or 15-min | **Daily** (DAU/engagement metrics) or **per-session** (student-level churn) |
| **Point vs Probabilistic?** | **Probabilistic preferred** — need safety stock levels (P50, P90, P99) | Point forecast often, but volatility models (GARCH) give intervals | **Score-based** — anomaly score, thresholded | **Probabilistic** — need prediction intervals for reserve planning | **Both**: Point forecast for DAU (capacity planning). Probabilistic churn score per student (0–1 probability for intervention priority) |
| **Online vs Batch?** | Batch (re-forecast nightly/weekly) | Both (batch for swing trading, online for HFT) | **Online** — must detect in real-time | Batch (day-ahead) + online (intra-day adjustments) | **Batch** — nightly: forecast next 7 days DAU, compute daily churn scores per student. Triggered: re-score when student completes/misses a milestone |
| **Why NOT the other framing?** | Not classification — "will we sell?" is too lossy; need *how much* | Not anomaly detection — every price movement is "normal" in markets | Not forecasting — we don't care *what* the future value is, only if current value is *abnormal* | Not classification — need exact MW number for grid balancing | Not pure anomaly detection — dropping engagement isn't "anomalous," it's gradual and needs proactive intervention. Not pure regression for churn — need a probability to prioritize who to nudge |

> [!IMPORTANT]
> **Takeaway**: The *same* time series data can be framed differently. Server CPU can be forecasted (capacity planning) or anomaly-detected (alerting). Stock price can be forecasted (regression) or direction-predicted (classification). **The business question decides the framing.**

---

## Step 2 — Data Collection & Understanding

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Temporal ordering** | Data MUST be sorted by time; random shuffling destroys information | Violating this invalidates everything downstream |
| **Frequency / regularity** | Is data evenly spaced (hourly readings) or irregular (event logs)? | Irregular → need resampling or specialized models |
| **Missing data patterns** | Are gaps random or systematic (e.g., weekends, outages)? | Impacts imputation strategy |
| **Data volume** | How many time steps? How many series? | Deep learning needs thousands of steps; ARIMA works with hundreds |
| **Exogenous variables** | External factors that influence the target but aren't predicted | Must decide: are they *known in future* (holidays) or *unknown* (competitor price)? |
| **Target leakage** | Using information from the future that wouldn't be available at prediction time | Most dangerous bug in time series — silent and devastating |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Typical data sources** | POS systems, ERP, Google Trends, holiday calendars, promotion schedules | Exchange APIs (Yahoo Finance, Bloomberg), news feeds, SEC filings | Prometheus/Grafana metrics, application logs, Kubernetes metrics | SCADA systems, weather APIs (NOAA), calendar data | LMS event logs (Segment/Mixpanel), quiz results DB, video watch events, forum/comment activity, content catalog, academic calendar, push notification logs |
| **Volume** | 2–5 years daily per SKU; thousands of SKUs | Decades of daily; years of minute-level | Weeks to months of second/minute data; thousands of servers | Years of hourly data per region | 1–3 years daily per course; millions of student-level event rows. Aggregated DAU: 1–3 years daily |
| **Key exogenous vars** | Promotions (known future ✓), holidays (known ✓), price changes, competitor actions (unknown ✗) | Interest rates, earnings dates, sector indices, sentiment scores — mostly *unknown* in future ✗ | **None typically** — anomaly detection usually on the signal itself | Temperature forecast (known ✓ from weather models), holidays (known ✓), day type | Exam dates (known ✓), new course launches (known ✓), marketing campaigns (known ✓), school holidays (known ✓), competitor free trials (unknown ✗) |
| **Missing data pattern** | Weekends (some stores closed), new product launches (no history) | Market holidays (systematic), halted trading | Missing = potential outage itself! Missing data IS a signal | Very rare gaps (utility-grade sensors), but DST transitions cause issues | **Missing = the signal itself!** Student who stops logging in has no events — this absence IS the churn indicator. Also: summer breaks = systematic zero activity (not churn) |
| **Common data issues** | Returns distort sales; promotions cause spikes that look like anomalies | Survivorship bias (only see stocks that survived); stock splits distort price | Alert fatigue if threshold too sensitive; class imbalance (99.9% normal) | Meter errors; DST transitions; regulatory changes shift baseline | **Survivorship bias**: only analyzing students who stayed (ignoring dropouts). Bot/fake accounts inflating DAU. Free trial users behaving differently from paid subscribers. Multi-device tracking creating duplicate sessions |
| **Leakage risks** | Using actual promotion results (uplift) as a feature — won't be known at forecast time | Using same-day closing price to predict same-day direction | Labeling anomalies with hindsight knowledge that wouldn't be available live | Using actual temperature instead of forecasted temperature | Using "student completed course" as feature to predict churn (if they completed, they didn't churn — circular!). Using future quiz scores to predict current engagement |
| **Why this data & not more?** | More granular (hourly) data adds noise for demand; daily is the action frequency | Minute data needed for HFT but daily sufficient for swing trading — matches decision frequency | Need high frequency (seconds) because anomalies can be brief | Hourly matches grid dispatch scheduling | Daily is the natural engagement cycle (students study daily). Hourly is too granular (study time varies). Weekly is too coarse (miss early churn signals) |

> [!WARNING]
> **Leakage is the #1 silent killer in time series ML.** Always ask: "Would I *actually* have this feature value at prediction time in production?" If no → drop it or use a lagged/forecasted version.

---

## Step 3 — Exploratory Data Analysis (EDA)

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Time plot** | Plot raw series vs time — always the first thing | Reveals trends, seasonality, outliers, regime changes at a glance |
| **Seasonality analysis** | Repeating patterns at fixed intervals (daily, weekly, yearly) | Determines if seasonal decomposition or seasonal models are needed |
| **Trend analysis** | Long-term upward/downward/flat movement | Affects stationarity and model choice |
| **Autocorrelation (ACF)** | Correlation of series with its own lagged values | Tells you how much past values predict future; guides ARIMA order |
| **Partial Autocorrelation (PACF)** | Direct correlation with lag k, removing intermediate lag effects | Specifically helps determine AR order in ARIMA |
| **Seasonal decomposition** | Decompose into Trend + Seasonal + Residual (additive or multiplicative) | Reveals whether pattern is additive (constant amplitude) or multiplicative (growing amplitude) |
| **Distribution of values** | Histogram, skewness, kurtosis | Skewed data → may need log transform; fat tails → robust methods |
| **Stationarity visual check** | Does mean/variance change over time? | Non-stationary data → most classical models fail |
| **Cross-correlation** | Correlation between target and exogenous variables at various lags | Identifies which external factors matter and at what lead/lag |

### Problem Comparison

| What You're Looking For | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|-------------------------|------|------|------|------|------|
| **Time plot reveals** | Weekly cycle (weekday vs weekend), yearly seasonality (Christmas, back-to-school), promotional spikes | Trend periods (bull/bear markets), volatility clustering, no obvious seasonality | Baseline "normal" behavior, sudden spikes/drops = candidate anomalies | Strong daily pattern (peak at noon/evening), weekly (weekday vs weekend), yearly (summer AC / winter heating) | **Academic calendar dominates**: DAU spikes before exams, drops during holidays. New course launch = step-function increase. Weekend dips (but less than retail — students study on weekends too). Summer = cliff drop |
| **Seasonality** | **Weekly + Yearly** (most retail). Some products also monthly (paycheck effect) | **Weak/none** — if strong seasonality existed, market would arbitrage it away ("January effect" debated) | **Daily** (business hours vs night), **weekly** (weekday vs weekend traffic) | **Daily + Weekly + Yearly** — triple seasonality. This is what makes energy forecasting hard and interesting | **Weekly** (Mon–Fri higher than weekends) + **Semester/Term** (mid-term and final exam spikes) + **Yearly** (Jan "new year resolution" surge, summer drop). Unique: **exam-driven spikes** are predictable but irregular |
| **Trend** | Usually upward (business growth) or flat | Random walk — trend is an illusion (today's price = yesterday's + noise) | Should be stationary if infrastructure is stable; drift = capacity growth | Slow upward trend (urbanization, electrification) | Upward trend (platform growth) with step changes at major marketing pushes. But *per-cohort* trend is *downward* (natural engagement decay after enrollment) |
| **ACF/PACF** | Strong spikes at lag 7 (weekly) and lag 365 (yearly). Slow decay = trend | ACF drops to ≈0 after lag 1 for returns. Raw prices show unit root (ACF dies slowly) | ACF shows short-term correlation (a busy minute is followed by another). Anomalies break this | ACF shows peaks at lag 24 (daily), 168 (weekly). Very informative for model order selection | ACF spikes at lag 7 (weekly). Slow decay (trend). For student-level: ACF at lag 1 is very strong ("studied yesterday → likely studies today"). Captures engagement momentum |
| **Decomposition type** | **Multiplicative** usually — Christmas spike is bigger when baseline sales are higher | Not very useful — signal is dominated by noise | **Additive** usually — anomalies are deviations from a stable baseline | **Additive or Multiplicative** — depends on whether peak amplitude grows with base load | **Additive** for DAU (exam spike adds a fixed number of users regardless of base). **Multiplicative** for engagement rate (exam effect amplifies engagement proportionally) |
| **Distribution** | Right-skewed (many low-sales days, few high-sales days). Intermittent demand → zero-inflated | Returns ≈ normal but with fat tails (leptokurtic). Raw prices are non-stationary | Normal-ish in steady state; heavy tails due to anomalies (which is exactly what you want to detect) | Roughly normal per hour-of-day; but bimodal (summer peak vs winter peak) | DAU: roughly normal. Student session duration: **heavily right-skewed** (many short sessions, few long study marathons). Quiz scores: bimodal (students who studied vs didn't) |
| **Key EDA insight** | "Sales spike 3× during promotions — need a promotion flag feature" | "Returns are nearly white noise — hard to beat a random walk" | "99.5% of data is normal — need methods that handle extreme class imbalance" | "Temperature explains 60% of load variance — weather forecast is the most important feature" | "DAU doubles in the 2 weeks before major exams — `days_until_exam` is the most important feature. Students who don't log in for 5+ consecutive days have 80% churn rate" |
| **Why NOT skip EDA?** | Without it, you'd miss that promotions cause spikes and build a model that treats them as outliers | Without it, you'd think prices have a trend and build a model on a spurious pattern | Without it, you'd set thresholds wrong — either too many false alarms or missed anomalies | Without it, you'd miss the triple seasonality and wonder why your model has periodic errors | Without it, you'd treat exam spikes as outliers and summer drops as anomalies. You'd also miss the critical "5-day inactivity → churn" threshold that drives intervention timing |

> [!TIP]
> **ACF/PACF cheat sheet**: (1) ACF cuts off after lag q, PACF tails off → MA(q). (2) PACF cuts off after lag p, ACF tails off → AR(p). (3) Both tail off → ARMA(p,q). This guides your initial ARIMA order.

---

## Step 4 — Stationarity Testing & Transformation

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Stationarity** | Statistical properties (mean, variance) don't change over time | Most classical models (ARIMA, VAR) assume stationarity |
| **ADF Test (Augmented Dickey-Fuller)** | Hypothesis test: H₀ = series has a unit root (non-stationary). p < 0.05 → stationary | Standard statistical test for stationarity |
| **KPSS Test** | Opposite null: H₀ = series is stationary. Use alongside ADF for confirmation | ADF and KPSS together resolve ambiguous cases |
| **Differencing** | Subtract previous value: `y'(t) = y(t) - y(t-1)` | Removes trend; makes series stationary. d=1 in ARIMA(p,d,q) |
| **Seasonal differencing** | `y'(t) = y(t) - y(t-m)` where m = seasonal period | Removes seasonal pattern |
| **Log transform** | `y' = log(y)` | Stabilizes variance when amplitude grows with level (multiplicative patterns) |
| **Box-Cox transform** | Generalization of log: finds optimal λ | More flexible than log; data-driven variance stabilization |
| **Detrending** | Remove trend via regression or decomposition | Alternative to differencing; preserves more interpretability |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Is raw data stationary?** | **No** — has trend (growth) + seasonality | **No** — raw prices are a random walk (unit root). Returns ≈ stationary | **Usually yes** — if infrastructure is stable, metrics hover around a mean | **No** — trend + multiple seasonalities | **No** — platform growth trend + academic seasonality. Per-student engagement is also non-stationary (decays over time after enrollment) |
| **ADF test result** | p >> 0.05 (non-stationary) on raw; p < 0.05 after differencing | Raw price: p >> 0.05. Returns: p < 0.01 ✓ | p < 0.05 typically (stationary) | p >> 0.05 on raw; p < 0.05 after differencing | p >> 0.05 on raw DAU (trend). p < 0.05 after 1st differencing. Per-student session count may be stationary within a term |
| **What transformation?** | Log transform (stabilize variance) + 1st difference + seasonal difference (lag 7 or 365) | **Use returns** `r(t) = (P(t) - P(t-1)) / P(t-1)` — this IS the differencing, and it's also what you actually want to predict | **Usually none** — work on raw data. Maybe z-score normalization per metric | Log transform + 1st difference. Or: let the model handle it (Prophet/LSTM work on raw) | **Log transform** (variance grows with DAU level) + 1st difference. For churn: no transform needed — working with binary outcome or per-student features directly |
| **Why this transform?** | Log: Christmas spike is proportional to baseline. Differencing: remove trend. Seasonal diff: remove weekly/yearly cycle | Returns are the economically meaningful quantity (% change, not absolute price). Also makes data stationary | Stationarity isn't needed for anomaly detection — you're comparing current vs expected, not fitting ARIMA | Same rationale as DF. But modern models (Prophet) handle non-stationarity internally | Log: exam spikes are proportional to user base (100K platform has bigger absolute spike than 10K platform). Differencing removes growth trend |
| **Why NOT another transform?** | Don't use returns — demand isn't a price; absolute units matter for inventory | Don't just difference without dividing — a $1 move on a $10 stock ≠ $1 on a $1000 stock | Don't difference — you'd lose the concept of "normal level" which defines anomalies | Box-Cox is overkill if log works. Also, tree-based models (LightGBM) don't need stationarity at all | Don't use seasonal differencing with academic calendar — semester length varies (unlike fixed 7-day weeks). Better to encode exam dates as features. Tree models (LightGBM) handle non-stationarity natively |
| **When stationarity doesn't matter** | If using Prophet, LightGBM, or LSTM — they handle non-stationary data natively | Even for ML models, returns are preferred over raw prices (better statistical properties) | Almost always — anomaly detection methods work on raw or z-scored data | If using deep learning or tree models; but understanding stationarity still helps feature engineering | If using Prophet (handles trend + holidays natively) or LightGBM (most common for churn). Student-level models rarely need stationarity — working with cross-sectional features |
| **Number of differences needed** | d=1, D=1 (one regular + one seasonal) typically | d=1 (returns = first difference of log prices) | d=0 | d=1, D=1 usually | d=1 for DAU (remove trend). D=0 — academic "seasonality" isn't fixed-period, so seasonal differencing doesn't apply cleanly |

> [!NOTE]
> **Modern ML models (XGBoost, LSTM, Prophet) don't require stationarity.** But understanding stationarity helps you: (1) know if classical models are applicable, (2) engineer better features (e.g., using returns instead of prices), (3) diagnose model failures.

---

## Step 5 — Feature Engineering

### 🔑 Fundamentals at This Step

| Feature Category | Examples | Why They Work |
|-----------------|----------|---------------|
| **Lag features** | `y(t-1), y(t-7), y(t-365)` | Autoregressive structure — past predicts future |
| **Rolling statistics** | Rolling mean, std, min, max over windows (7d, 30d) | Capture local trend and volatility |
| **Expanding statistics** | Cumulative mean, sum since start | Capture global context / long-term trend |
| **Calendar features** | Day of week, month, quarter, is_holiday, is_weekend | Encode known seasonal patterns explicitly |
| **Fourier features** | `sin(2πkt/m), cos(2πkt/m)` for various k | Smooth representation of seasonality; used by Prophet |
| **Exogenous features** | Temperature, promotions, events | External drivers of the target variable |
| **Target encoding** | Encode categorical vars with mean target value | Useful for hierarchical data (store/product combos) |
| **Interaction features** | `temperature × is_weekend` | Capture conditional effects |
| **Difference features** | `y(t) - y(t-1)`, `y(t) - y(t-7)` | Rate of change, momentum |
| **Exponential weighted features** | EWM mean with various spans | Recent data weighted more; adaptive smoothing |

### Problem Comparison

| Feature Type | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|-------------|------|------|------|------|------|
| **Lag features** | `sales(t-1), sales(t-7), sales(t-14), sales(t-364)` — weekly and yearly lags | `return(t-1)..return(t-5)` — short lags only (autocorrelation dies fast) | `cpu(t-1)..cpu(t-10)` — recent history defines "normal" | `load(t-1), load(t-24), load(t-168)` — hour-ago, day-ago, week-ago | `dau(t-1), dau(t-7), dau(t-14)` for platform. Per-student: `sessions_last_3d, sessions_last_7d, quizzes_last_7d, days_since_last_login` |
| **Why these lags?** | Matches seasonality periods; lag-7 captures weekly pattern | Markets are nearly efficient; only very recent lags might have predictive power | Anomalies are detected by comparing current to recent past | Matches the daily (24h) and weekly (168h) cycles | Weekly pattern for DAU. For churn: `days_since_last_login` is the single most predictive feature — captures engagement momentum (or lack thereof) |
| **Rolling stats** | 7-day and 30-day rolling mean/std of sales | 5/10/20/50-day moving averages (classic technical indicators), rolling volatility | 5-min and 1-hour rolling mean/std — the "expected" behavior | 24h and 168h rolling mean/std — recent load patterns | 7-day and 14-day rolling mean of DAU. Per-student: rolling avg session duration (7d), rolling quiz score trend (improving vs declining), engagement velocity (Δ sessions/week) |
| **Calendar features** | `day_of_week, month, is_holiday, is_promotion_day, days_until_christmas` | `day_of_week, month, is_earnings_week, is_opex_day` (options expiration) | `hour_of_day, day_of_week, is_business_hours` | `hour_of_day, day_of_week, month, is_holiday, is_dst_transition` | `day_of_week, month, is_school_holiday, is_exam_week, days_until_next_exam, days_since_enrollment, week_of_semester, is_course_launch_week` |
| **Exogenous features** | Price, promotion_type, competitor_price (if available), Google Trends for product | Sector index return, VIX (volatility index), interest rate change, sentiment score | **Usually none** — or: deployment events, config changes as binary flags | Temperature forecast, humidity, wind speed, cloud cover, solar irradiance | New content releases (known ✓), marketing email/push sent (known ✓), pricing changes (known ✓), competitor free trial events (partially known), app store featured status |
| **Most important feature** | `is_promotion` (can cause 2–10× spike) | `rolling_volatility_20d` (predicts future volatility better than returns) | `z_score = (current - rolling_mean) / rolling_std` — this IS the anomaly signal | `temperature` (explains ~60% variance; AC/heating are the biggest load drivers) | For DAU: `is_exam_week` (can cause 2× spike). For churn: `days_since_last_login` (exponential churn risk after 5 days). Also: `quiz_score_trend` (declining scores → frustration → churn) |
| **Feature NOT to use (and why)** | `actual_future_promotion_result` → leakage! Use `is_promotion_planned` instead | `next_day_earnings` → leakage. Also: most fundamental features don't help at daily frequency (already priced in) | `is_anomaly_label` from future → leakage. Also: don't use too-long rolling window (dilutes anomaly signal) | `actual_temperature` at forecast time → leakage! Use **weather forecast** temperature | `course_completion_flag` → leakage for churn (completed = didn't churn). `future_quiz_score` → leakage. Also don't use `total_courses_ever_completed` without time-windowing — it changes over time |
| **Special techniques** | **Hierarchical features**: store-level, category-level, national-level aggregates as features | **Technical indicators**: RSI, MACD, Bollinger Bands (domain-specific rolling features) | **Fourier residuals**: Decompose signal, work on residual — anomalies are clearer in residual | **Fourier features**: `sin/cos` with periods 24, 168, 8766 to capture triple seasonality smoothly | **Engagement funnel features**: video_watch_pct → quiz_attempt_pct → quiz_pass_pct (conversion through learning funnel). **Cohort features**: avg engagement of student's enrollment cohort (social effect). **Content difficulty**: avg quiz fail rate of current module (struggling = churn risk) |
| **How many features?** | 30–100 per SKU (lags × rolling × calendar × exogenous) | 20–50 (technical indicators + macro variables) | 5–15 per metric (keep it lean for real-time speed) | 20–40 (calendar + weather + lags + rolling) | 20–50 for DAU (calendar + content + lags). 30–80 per student for churn (behavioral features + content features + cohort features) |

> [!TIP]
> **The golden rule of time series features**: Every feature value at time `t` must be computable using ONLY data from time ≤ `t`. This means: lags (past values), rolling stats (past window), and *known* future events (holidays). Never use future actuals.

---

## Step 6 — Train-Test Split

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Temporal split (NOT random)** | Train on past, test on future. Never shuffle. | Random split causes leakage — future data leaks into training |
| **Walk-forward validation** | Slide training window forward, predict next window, repeat | Most realistic evaluation — mimics production behavior |
| **Expanding window** | Training set grows over time (start → split point moves right) | Uses all available history; better for small datasets |
| **Sliding window** | Fixed-size training window moves forward | Better when older data is less relevant (regime changes) |
| **Gap between train and test** | Leave a gap equal to forecast horizon | Prevents label leakage from overlapping windows |
| **Multiple test folds** | Evaluate on several time periods, not just the last chunk | One period might be anomalous; multiple folds give robust estimate |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Split strategy** | Train: all data until 3 months ago. Validation: next 2 months. Test: last 1 month. **Expanding window** for walk-forward CV | Train: first 80% of time. Test: last 20%. **Sliding window** (regime changes make old data harmful) | Train: first 70% (mostly normal). Test: last 30% (must contain known anomalies for evaluation) | Train: last 2 years. Validation: next 3 months. Test: last 3 months. **Expanding window** | DAU: Train on last 2 semesters, validate on next semester, test on latest semester. Churn: **expanding window**, train on all data up to 30 days ago, test on last 30 days. Walk-forward by semester for DAU, monthly for churn |
| **Why this split?** | Expanding: more data helps; retail patterns are relatively stable. 3-month gap ensures we evaluate over all seasons represented | Sliding: market regime from 2010 may not represent 2024 behavior. Recent data is more relevant | Need anomalies in test set to evaluate detection. If test has no anomalies, you can't measure recall | Need full seasonal cycle in train. Expanding because energy patterns are stable year-to-year | Semester-aligned because academic patterns are the dominant signal. Training must include both exam periods and breaks. Churn model needs recent behavioral data — student behavior evolves as platform adds features |
| **Why NOT random split?** | If you randomly put Dec 25 data in train and Dec 24 in test, model "knows" Christmas spike → artificially high accuracy | If you put Monday's data in train and Sunday's in test, model has seen next-day info → catastrophic leakage | If anomalies are randomly distributed between train/test, some anomaly patterns leak | If summer data is in train and you test on summer too, you're not testing generalization | If you randomly split students, a student's Tuesday and Thursday data might be in train while Wednesday is in test → model learns that specific student's pattern → inflated accuracy. Also: putting exam-week data randomly in train leaks seasonal knowledge |
| **Walk-forward folds** | 6–12 folds (monthly increments over the last year) | 10–20 folds (monthly increments). Some use **purged cross-validation** with embargo periods | Less applicable — anomaly detection evaluation is different (precision/recall at various thresholds) | 12 folds (monthly) to cover all seasons | 4–6 folds (semester or bi-monthly). Must include at least one exam period and one break period per fold to get representative evaluation |
| **Validation set purpose** | Hyperparameter tuning (ARIMA order, LightGBM tree depth) | Hyperparameter tuning + strategy backtesting | Threshold selection (at what anomaly score do we fire alerts?) | Hyperparameter tuning + ensemble weight selection | Hyperparameter tuning + churn threshold selection (at what probability do we send an intervention nudge?) |
| **Special considerations** | **New products**: no history → cold-start problem. Use category-level model or transfer learning | **Purged CV**: remove data close to test boundaries to prevent look-ahead bias. **Embargo period** = gap after train | **Contamination**: if training data has unlabeled anomalies, model learns them as "normal" → misses similar future anomalies. Need clean training data | **Year-over-year**: always ensure train contains at least one full year to capture yearly seasonality | **Cold-start**: new courses and new students have no history. Use category-level ("math courses") or cohort-level features. **Seasonal stationarity**: don't test on summer if you only trained on regular semesters — summer behavior is fundamentally different |

> [!CAUTION]
> **Never use `sklearn.model_selection.train_test_split()` for time series!** It shuffles data randomly. Use `TimeSeriesSplit` from sklearn, or implement your own temporal split. This is the most common beginner mistake.

---

## Step 7 — Baseline Model

### 🔑 Fundamentals at This Step

| Baseline | Formula | When It's Surprisingly Good |
|----------|---------|---------------------------|
| **Naïve** | ŷ(t) = y(t-1) | Random walk data (stock prices!) |
| **Seasonal naïve** | ŷ(t) = y(t-m) where m = seasonal period | Strong, stable seasonality |
| **Moving average** | ŷ(t) = mean(y(t-k)..y(t-1)) | Smooth series without strong seasonality |
| **Exponential smoothing** | Weighted average, recent values weighted more | Adaptive; handles trend + seasonality (Holt-Winters) |
| **Historical average** | ŷ(t) = mean of all same-period historical values | Very stable seasonal patterns |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Best baseline** | **Seasonal naïve**: "sales next Monday = sales last Monday" | **Naïve (random walk)**: "tomorrow's price = today's price" | **Z-score threshold**: "flag if value > 3 standard deviations from rolling mean" | **Seasonal naïve**: "load at 2pm tomorrow = load at 2pm today" | DAU: **Seasonal naïve** ("DAU next Monday = DAU last Monday"). Churn: **Rule-based** ("if no login in 7 days → churned") |
| **Baseline performance** | MAPE ≈ 25–40% (decent but improvable) | MAPE meaningless for returns; directional accuracy ≈ 50% (coin flip!) | Precision ≈ 30%, Recall ≈ 60% with fixed threshold | MAPE ≈ 8–15% (already quite good!) | DAU MAPE ≈ 15–25%. Churn rule: Precision ≈ 50%, Recall ≈ 70% (many false alarms — some students just take breaks) |
| **Why this baseline?** | Demand has strong weekly seasonality; last week is a reasonable proxy | **Impossibly hard to beat!** If your model can't beat "price = yesterday's price," it's worthless. This is your sanity check | Simple statistical rule; any ML approach must prove it catches more anomalies with fewer false alarms | Energy load is highly seasonal; yesterday's same-hour load is a strong predictor | Weekly pattern is strong in EdTech. Rule-based churn is what most platforms start with and is easy to explain to product managers |
| **What beating the baseline means** | If your model gets MAPE < 20%, you're adding real value over simple rules | If your model gets directional accuracy > 52% consistently, that's potentially profitable (after transaction costs) | If your model gets higher recall at same precision (or same recall with higher precision) | If your model gets MAPE < 5%, you're state-of-the-art territory | DAU: MAPE < 10% (captures exam spikes). Churn: Precision > 70% at Recall > 80% (fewer wasted nudges, catch more at-risk students). If your ML model saves even 5% more students, the LTV impact is massive |
| **Why start with baseline?** | Sets the floor; many real products shipped with just seasonal naïve + manual adjustments for years | Prevents overconfidence; most "alpha" in research papers disappears after transaction costs | Simple thresholds are interpretable and trusted by ops teams; ML must earn its complexity | Regulators and operators trust simple models; ML must demonstrably improve | Product teams trust simple rules. "Student inactive for 7 days" is intuitive. ML model must prove it catches at-risk students *earlier* (at 3 days instead of 7) to justify complexity |
| **If baseline is hard to beat?** | Check if data quality is poor, or if demand is genuinely unpredictable (fashion, new products) | **Expected!** Market efficiency means returns are nearly unpredictable. Focus on volatility prediction instead | Maybe your anomaly labels are noisy, or anomalies are genuinely ambiguous | Usually beatable with temperature features — if not, check for data quality issues | Check if churn definition is correct (is a 7-day break during holidays really churn?). Check if your features capture the learning journey — raw login counts miss quiz performance, content difficulty, and frustration signals |

> [!IMPORTANT]
> **The baseline is not just a "step to skip."** In finance, the naïve baseline (random walk) is so strong that most ML models fail to beat it. In energy, seasonal naïve is already within ~10% error. Your model's value = improvement over baseline. **Always report baseline alongside your model's metrics.**

---

## Step 8 — Model Selection & Training

### 🔑 Fundamentals at This Step

| Model Family | Models | Strengths | Weaknesses | Best For |
|-------------|--------|-----------|------------|----------|
| **Classical Statistical** | ARIMA, SARIMA, ETS, Theta | Interpretable, proven theory, uncertainty intervals, no feature engineering needed | Univariate only, linear, can't use exogenous well | Small data, single series, strong statistical properties |
| **Regression on Features** | Linear Regression, Ridge, Lasso | Simple, fast, interpretable feature importance | Assumes linearity; needs careful feature engineering | Understanding which features matter; quick iteration |
| **Tree-Based ML** | XGBoost, LightGBM, CatBoost | Handle non-linearity, missing values, feature interactions automatically | No native temporal awareness; need lag features; can't extrapolate | Large datasets, many exogenous variables, multiple series |
| **Deep Learning** | LSTM, GRU, Transformer, N-BEATS, TFT | Learn temporal patterns automatically, handle complex non-linear relationships | Need lots of data, expensive to train, harder to interpret | Large-scale multi-series, complex non-linear patterns |
| **Hybrid / Specialized** | Prophet, NeuralProphet, DeepAR | Combine statistical + ML; built-in seasonality/holiday handling | Less flexible; may not fit all domains | Rapid prototyping, business-facing forecasts with interpretable components |
| **Anomaly-Specific** | Isolation Forest, Autoencoders, DBSCAN, One-Class SVM | Designed for anomaly detection; handle unlabeled data | Not designed for forecasting | Anomaly detection specifically |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Primary model choice** | **LightGBM** (many SKUs × rich features) or **Prophet** (quick, interpretable) | **LSTM / Transformer** for returns prediction; **GARCH** for volatility | **Isolation Forest** (unsupervised) or **LSTM Autoencoder** (reconstruction error = anomaly score) | **LightGBM** (strong features from weather) or **TFT (Temporal Fusion Transformer)** | DAU: **Prophet** (interpretable decomposition for product managers) or **LightGBM** (with exam/calendar features). Churn: **LightGBM / XGBoost** (tabular features, proven for churn). Advanced: **Survival models** (Cox PH, DeepSurv) for time-to-churn |
| **Why this model?** | LightGBM: handles promotions, holidays, interactions natively. Prophet: decomposes trend + seasonality for stakeholder understanding | LSTM: can capture non-linear temporal dependencies that ARIMA can't. GARCH: specifically models time-varying volatility | Isolation Forest: no labels needed (anomalies are rare, unlabeled). Autoencoder: learns "normal" reconstruction; anomalies = high reconstruction error | LightGBM: temperature interaction with calendar features is key; trees handle this well. TFT: attention mechanism identifies which past time steps matter | Prophet: product managers understand "trend + exam seasonality + holiday effect" decomposition. LightGBM for churn: handles mixed feature types (behavioral + content + demographic) natively. Survival models: answer "WHEN will the student churn?" not just "will they?" |
| **Why NOT ARIMA?** | Can't handle exogenous features well (ARIMAX is limited); one model per SKU is expensive with 10K+ SKUs | ARIMA assumes linear structure; returns are non-linear. Also, GARCH is specifically designed for financial volatility | Not designed for anomaly detection at all | Can work (SARIMAX), but can't capture the non-linear temperature-load relationship well | ARIMA can't capture irregular academic seasonality (exam dates vary). Also can't incorporate content-level features. Semester patterns aren't fixed-period — SARIMA's seasonal component is too rigid |
| **Why NOT deep learning (for those not using it)?** | For DF: deep learning works but needs many series to generalize. LightGBM is faster to train, easier to debug, and often competitive. Use deep learning (N-BEATS, DeepAR) for 10K+ SKU cross-learning | — | LSTM Autoencoder IS deep learning. But simpler models (Isolation Forest) often match performance with less engineering | TFT IS deep learning. But LightGBM is simpler, faster, and competitive on structured data | Deep learning (LSTM for churn) works with enough data but LightGBM matches or beats it for tabular churn features. Interpretability matters — product teams need to know *why* a student is at risk to design the right intervention (email vs in-app nudge vs discount) |
| **Why NOT tree models (for those not using them)?** | — | Trees can't extrapolate — if market enters unprecedented regime, trees predict values within training range only. Fatal for returns prediction | Trees need labeled data (supervised); anomaly labels are rarely available | — | Trees ARE the top choice for churn. For DAU forecasting, trees work well but Prophet's decomposition is more useful for stakeholder communication ("exam effect = +5000 DAU") |
| **Model training details** | Train one global model on all SKUs (cross-learning) with SKU ID as categorical feature. Or: one model per SKU family | Train on 3–5 year rolling window. Retrain monthly. Use dropout for regularization | Train on "normal" data only. Validate threshold on held-out data with known anomalies | Train on 2 years of data. Feature importance: temperature > hour_of_day > day_of_week | DAU: Prophet with custom "exam_season" regressor + holiday list of school breaks. Churn: LightGBM trained on all students with features computed at a 7-day prediction window. Feature importance: days_since_last_login > quiz_score_trend > session_duration_trend > days_until_exam |
| **Ensemble?** | Yes! LightGBM + Prophet ensemble often wins. LightGBM captures interactions; Prophet captures seasonality | Yes, but carefully. Averaging predictions can dilute alpha. Better to ensemble for volatility prediction | Yes — combine Isolation Forest + Autoencoder + Statistical (z-score). Alert when ≥2 agree | Yes — LightGBM + TFT ensemble, weighted by validation performance per hour-of-day | DAU: Prophet + LightGBM ensemble (Prophet captures seasonality, LightGBM captures content launch effects). Churn: LightGBM + Logistic Regression ensemble — LR provides calibrated probabilities, LightGBM provides non-linear interactions |
| **Training time** | Minutes (LightGBM) to hours (deep learning, global model on all SKUs) | Hours (LSTM on minute-level data) | Minutes (Isolation Forest) to hours (Autoencoder training) | Minutes (LightGBM) to hours (TFT) | Minutes (Prophet on aggregated DAU). Churn LightGBM: minutes on millions of student-snapshots. Survival model: 10–30 min |

> [!NOTE]
> **There's no universally "best" model.** LightGBM wins Kaggle competitions but can't extrapolate. LSTM captures complex patterns but overfits on small data. Prophet is great for prototyping but limited for complex interactions. **The best model depends on your data volume, feature richness, and problem constraints.**

---

## Step 9 — Hyperparameter Tuning

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Grid search** | Try all combinations of predefined values | Exhaustive but expensive; good for small parameter spaces |
| **Random search** | Sample random combinations | Often finds good results faster than grid search |
| **Bayesian optimization** | Model the objective function, intelligently pick next point (Optuna, Hyperopt) | Most sample-efficient; best for expensive-to-train models |
| **Time series cross-validation** | Use walk-forward or expanding window CV — NEVER random CV | Prevents temporal leakage in hyperparameter selection |
| **Early stopping** | Stop training when validation metric stops improving | Prevents overfitting, especially for deep learning and boosting |
| **Regularization** | L1, L2, dropout, max depth limits | Controls model complexity to prevent overfitting |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Key hyperparameters** | LightGBM: `num_leaves` (31–255), `learning_rate` (0.01–0.1), `n_estimators` (500–5000), `min_child_samples`, `feature_fraction` | LSTM: `hidden_size` (64–256), `num_layers` (1–3), `dropout` (0.1–0.5), `learning_rate`, `sequence_length` (20–120). GARCH: `p, q` (1–3) | Isolation Forest: `n_estimators` (100–500), `contamination` (0.001–0.05). Autoencoder: `latent_dim`, `learning_rate`, `threshold_percentile` | LightGBM: same as DF. TFT: `hidden_size`, `attention_heads`, `dropout`, `learning_rate` | Prophet: `changepoint_prior_scale` (0.01–0.5), `seasonality_prior_scale` (0.1–10). LightGBM for churn: `num_leaves` (15–127), `min_child_samples` (20–100), `scale_pos_weight` (for class imbalance), `learning_rate` |
| **Tuning method** | **Optuna** (Bayesian) with time series CV (6 folds, expanding window). Objective: minimize MAPE on validation | **Optuna** with walk-forward CV. Objective: minimize MSE on returns (or maximize Sharpe ratio for trading) | **Grid search** (few params for Isolation Forest). For Autoencoder: Optuna on reconstruction error threshold | **Optuna** with 12-fold monthly walk-forward CV. Objective: minimize MAPE | DAU: **Optuna** with semester-aligned CV. Objective: MAPE. Churn: **Optuna** with expanding temporal CV. Objective: maximize AUC-PR (precision-recall, not ROC — class imbalance!) |
| **Why this method?** | Bayesian because LightGBM has ~10 interacting hyperparameters; random search would need 1000+ trials | Bayesian because LSTM is expensive to train; can't afford many trials. Walk-forward CV matches trading reality | Grid search because Isolation Forest has only 2–3 key params. For Autoencoder: Bayesian because more params to tune | Same as DF — Bayesian is most efficient. 12 monthly folds ensure we tune for all seasons | Bayesian is efficient for both Prophet and LightGBM. AUC-PR for churn because classes are imbalanced (10–20% churn rate); AUC-ROC is misleadingly optimistic with imbalanced data |
| **Overfitting risk** | Moderate — with many lag features, LightGBM can memorize. Use `feature_fraction=0.8`, `min_child_samples=50` | **Very high** — returns have low signal-to-noise ratio. Very easy to overfit to noise. Heavy regularization needed. Dropout=0.3+, weight decay | Low for Isolation Forest (robust). High for Autoencoder (can memorize normal patterns too tightly → flags everything as anomaly) | Moderate — similar to DF. Temperature features are so strong that overfitting is less of an issue | Moderate for DAU (few features, strong seasonality). **High for churn** — many behavioral features can overfit to specific student patterns. Use `min_child_samples=50+` to prevent trees from memorizing individual students |
| **Number of tuning trials** | 100–200 Optuna trials (each trial = 6-fold CV, ~seconds per fold) | 30–50 trials (each trial = walk-forward CV with LSTM training, ~minutes per fold) | 20–50 grid points for IF; 50–100 Optuna trials for Autoencoder | 100–200 Optuna trials | 50–100 Optuna trials. Prophet tuning is fast; LightGBM churn with millions of students needs sampled validation |
| **Common pitfalls** | Tuning on overall MAPE but deploying for specific SKUs — per-SKU performance can vary wildly | Overfitting to a specific market regime (e.g., bull market). Model looks great in backtest, fails in live trading | Setting `contamination` too high → model treats normal variance as anomalies → alert fatigue | Tuning on MAPE hides poor performance at peak hours (when accuracy matters most). Consider weighted MAPE | Tuning on AUC but deploying with a fixed threshold — choose threshold based on cost of intervention vs cost of losing a student. Also: tuning on all students equally but high-LTV students matter more → use sample weights |

---

## Step 10 — Model Evaluation

### 🔑 Fundamentals at This Step

| Metric | Formula / Description | Best For | Pitfall |
|--------|-----------------------|----------|---------|
| **MAE** | Mean Absolute Error | Easy to interpret ("average error in units") | Treats all errors equally |
| **MAPE** | Mean Absolute Percentage Error | Comparing across series of different scales | Undefined when actual = 0; biased toward under-prediction |
| **RMSE** | Root Mean Squared Error | Penalizes large errors more | Sensitive to outliers |
| **sMAPE** | Symmetric MAPE | Bounded between 0–200% | Can still be misleading with near-zero values |
| **MASE** | Mean Absolute Scaled Error (vs naïve) | Scale-free comparison to baseline | Less intuitive to stakeholders |
| **Directional accuracy** | % of times predicted direction matches actual | Finance — direction matters more than magnitude | Ignores magnitude completely |
| **Precision / Recall / F1** | For classification/detection | Anomaly detection | Need to choose threshold |
| **CRPS** | Continuous Ranked Probability Score | Probabilistic forecasts | Harder to explain to business |
| **Coverage** | % of actuals within prediction interval | Calibration of uncertainty | Can be gamed by very wide intervals |
| **Winkler score** | Interval width penalized by non-coverage | Sharpness + calibration together | Less intuitive |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Primary metric** | **MAPE** (business understands "we're off by 15%") + **MASE** (vs seasonal naïve) | **Directional accuracy** + **Sharpe ratio** (risk-adjusted return in backtest) | **Precision @ 95% Recall** (catch 95% of real anomalies; how many false alarms?) | **MAPE** (overall) + **MAE at peak hours** (when errors are costly) | DAU: **MAPE** + MASE. Churn: **Precision@80% Recall** (catch 80% of churners; how many false nudges?) + **AUC-PR** (overall ranking quality) |
| **Secondary metrics** | RMSE (penalizes large errors → stock-out events), Coverage of 90% PI | MAE of returns, max drawdown in backtest, profit factor | F1 score, AUC-PR (precision-recall curve), detection latency (how fast after anomaly starts?) | RMSE, coverage of 90% PI, MAPE by hour-of-day and by season | DAU: RMSE, especially on exam weeks (large errors = server under-provisioning). Churn: **lift@10%** (if we can only nudge top 10% riskiest students, how many actual churners do we catch?), **calibration** (does 0.7 probability mean 70% actually churn?) |
| **Why these metrics?** | MAPE: stakeholders understand it. MASE: fair comparison to baseline. RMSE: large errors = stockouts = very costly | Directional accuracy: in trading, direction > magnitude (you either buy or sell). Sharpe: accounts for risk (consistent small wins > volatile large wins) | Precision@Recall: in ops, missing a real outage (low recall) is worse than false alarms (low precision), but too many false alarms cause alert fatigue | MAPE: overall accuracy. Peak MAE: errors at peak hours cause expensive reserve activation | Precision@Recall for churn: each nudge costs money (push notification, email, discount). High precision = fewer wasted interventions. Lift@10% matters because intervention capacity is limited (can't call every student). AUC-PR: overall ranking |
| **Why NOT the other metrics?** | Not accuracy (continuous problem). Not RMSE alone (hard to interpret for stakeholders). Not R² (misleading for time series with trend) | Not MAPE (a 1% return prediction error is meaningless if direction is wrong). Not R² (returns R² is typically 0.01–0.05, which looks terrible but can be profitable) | Not MAPE/MAE (this isn't a regression problem). Not accuracy (with 99.5% normal data, always predicting "normal" gives 99.5% accuracy — useless) | Not directional accuracy (magnitude matters for grid balancing) | Not AUC-ROC (misleading with class imbalance — ROC looks great at 0.95 but PR-AUC might be only 0.4). Not accuracy (with 85% non-churners, predicting "no churn" gives 85% accuracy — useless) |
| **What "good" looks like** | MAPE 10–20% (grocery), 20–35% (fashion). MASE < 0.8 (beats seasonal naïve by 20%) | Directional accuracy > 52% (net of transaction costs). Out-of-sample Sharpe > 1.0 | Precision > 80% at Recall > 90%. Detection latency < 5 minutes | MAPE < 3–5%. Peak hour MAE < 2% of peak load. 90% PI coverage ≈ 90% | DAU MAPE < 10%. Churn Precision > 70% at Recall 80%. Lift@10% > 3× (top 10% predictions contain 3× more actual churners than random). Calibration: Brier score < 0.15 |
| **Evaluation gotchas** | Don't average MAPE across SKUs equally — weight by revenue. A 50% error on a $1M SKU matters more than 5% on a $100 SKU | **Survivorship bias**: only testing on stocks that still exist today. **Look-ahead bias**: using features computed with future data | **Label quality**: if your anomaly labels are noisy (humans disagree on what's anomalous), metrics are unreliable | Don't evaluate only on average days — evaluate separately on extreme weather days (model's weakest point) | **Churn definition matters**: is 7-day inactive = churn? Or 14 days? Or 30 days? Different definitions give wildly different metrics. Also: evaluate separately for paid vs free-tier students (churn cost is very different). Don't count planned breaks (school holidays) as churn |
| **vs Baseline comparison** | Model MAPE: 18% vs Seasonal Naïve: 32% → **44% improvement** ✓ | Model directional acc: 53% vs Random: 50%. Looks small but can be profitable if consistent | Model F1: 0.82 vs Z-score threshold F1: 0.55 → **49% improvement** ✓ | Model MAPE: 3.2% vs Seasonal Naïve: 9.8% → **67% improvement** ✓ | DAU MAPE: 8% vs Seasonal Naïve: 20% → **60% improvement** ✓. Churn Precision@80%Recall: 72% vs Rule-based: 50% → **44% improvement** ✓ (catches same students 3 days earlier) |

> [!TIP]
> **Always slice your evaluation metrics**: by time period (is the model worse on weekends?), by segment (which SKUs/servers are poorly predicted?), and by forecast horizon (does accuracy degrade at longer horizons?). Aggregate metrics hide problems.

---

## Step 11 — Model Interpretation & Explainability

### 🔑 Fundamentals at This Step

| Technique | What It Does | Model Type |
|-----------|-------------|------------|
| **Feature importance** (built-in) | Rank features by contribution to predictions | Tree models (LightGBM, XGBoost) |
| **SHAP values** | Per-prediction attribution: how much each feature pushes prediction up/down | Any model |
| **Partial Dependence Plots (PDP)** | Effect of one feature on prediction, marginalizing others | Any model |
| **Residual analysis** | Plot errors over time — look for patterns | Any model |
| **Attention weights** | Which past time steps the model focuses on | Transformer / TFT |
| **Decomposition plots** | Trend + Seasonality + Residual components | Prophet, ETS |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Why interpretation matters** | Category managers need to understand forecasts to trust them. "Sales are high because of promotion + weekend" vs black box number | Regulatory requirements (MiFID II). Also: traders won't follow a model they don't understand | Ops team needs to understand WHY an anomaly was flagged to take correct action | Grid operators are legally liable; must explain dispatch decisions to regulators | **Critical for intervention design**: product team needs to know WHY a student is at risk to choose the right action — is it content difficulty (→ recommend easier path), declining engagement (→ motivational nudge), or quiz failure frustration (→ tutoring offer)? |
| **Primary technique** | **SHAP**: show category manager that "this SKU forecast is high because promotion_flag=1 (+200 units) and it's December (+150 units)" | **Attention weights** (Transformer): which past days influenced today's prediction most. Also: SHAP for feature importance | **Reconstruction error decomposition**: which metrics (CPU? memory? disk?) contributed most to the anomaly score | **SHAP + PDP**: show that temperature > 35°C causes non-linear load increase. Feature importance: temperature #1, hour_of_day #2 | **SHAP waterfall per student**: "Riya's churn risk is 78% because: days_since_login=6 (+25%), quiz_score_trend=declining (+18%), session_duration_dropping (+12%), but is_exam_week (-15% protective factor)". For DAU: Prophet decomposition showing exam effect |
| **Residual analysis reveals** | Residuals spike during promotions → need better promotion features. Residuals are seasonal → missed a seasonality pattern | Residuals are autocorrelated → model is missing something. But often residuals look random (which is expected for efficient markets!) | Residuals during "normal" periods should be small and random. Large residuals in "normal" data → model's normal baseline is wrong | Residuals are large on extreme temperature days → model needs more weather data or non-linear temperature features | DAU residuals spike on unplanned events (viral social media mention, competitor outage). Churn: false positives concentrated among students who take natural breaks (audit learners, part-time students) → need a student segment feature |
| **Stakeholder communication** | Dashboard with decomposed forecast: "Base demand: 500, Weekend effect: +80, Promotion lift: +200, Total: 780" | Risk report: "Model is 60% confident on BUY signal. Key factors: positive momentum (30%), sector rotation (20%), low volatility (10%)" | Alert message: "ANOMALY on server-42: CPU spike to 95% (normal: 30-50%), correlated with memory pressure. Possible memory leak." | Report: "Tomorrow peak load forecast: 45,200 MW (+/- 800 MW). Key drivers: 38°C temperature (+3,200 MW vs average), weekday (+500 MW vs weekend)" | Student dashboard: "Riya — HIGH RISK (78%). Top reasons: hasn't logged in for 6 days, quiz scores declining in last 2 weeks. Recommended action: Send personalized email with study tips + link to easier practice set." For DAU: "Next week forecast: 45K DAU. Exam effect: +12K, post-holiday recovery: +3K" |
| **Trust-building** | Show historical forecast accuracy alongside new forecast. "This model has been 85% accurate for this product category over the last 6 months" | Show backtest equity curve. But caveat: past performance ≠ future results | Show historical alert precision: "Of the last 100 alerts, 82 were true anomalies" | Show forecast vs actual for last week. Operators quickly calibrate their trust | Show intervention success rate: "Of 500 students flagged as at-risk last month, we nudged 300. 65% of nudged students returned vs 20% of non-nudged" → proves the model + intervention combo works |

---

## Step 12 — Productionization & Deployment

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Model serialization** | Save trained model to disk (pickle, joblib, ONNX, TorchScript) | Can't retrain every time you need a prediction |
| **Feature pipeline** | Automated pipeline that computes features from raw data | Features in production must match training exactly |
| **Prediction pipeline** | Load model + features → generate predictions → deliver | End-to-end automated workflow |
| **Data validation** | Check incoming data for schema, range, missing values | Bad data in → bad predictions out |
| **Model versioning** | Track which model version is serving (MLflow, DVC, W&B) | Rollback capability; reproducibility |
| **A/B testing** | Compare new model vs current model on live traffic | Ensure new model improves real-world outcomes |
| **Latency requirements** | How fast must predictions be? | Real-time < 100ms vs batch (hours are fine) |
| **Scalability** | Handle growing number of series/requests | Single SKU model ≠ 10K SKU model |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Deployment pattern** | **Batch**: Cron job runs nightly, forecasts next 90 days for all SKUs, writes to database. Planners consume via dashboard | **Both**: Batch for daily positions + Real-time API for intraday signals. Latency < 50ms for real-time | **Real-time streaming**: Model deployed as Kafka consumer or sidecar. Processes each metric data point in < 10ms | **Batch** (day-ahead forecast at 10 PM daily) + **Online** (intra-day updates every 15 minutes) | **Batch nightly**: DAU forecast for next 7 days + churn scores for all active students. **Event-triggered**: re-score student when they complete/fail a quiz, miss a scheduled session, or hit a milestone |
| **Infrastructure** | Airflow DAG: `ingest_data → compute_features → predict → store → alert_on_anomalous_forecast`. Run on Kubernetes | Trading system: model wrapped in C++ or Rust for latency. Feature computation is the bottleneck, not inference | Edge deployment near data source (reduce latency). Or: centralized with Flink/Spark Streaming | Airflow for batch + FastAPI endpoint for intra-day. Model served via TorchServe or Triton | Airflow DAG for nightly batch. For event-triggered: lightweight Lambda/Cloud Function that re-computes features for one student and re-scores. Churn scores feed into CRM/marketing automation (Braze, MoEngage) for nudge delivery |
| **Feature pipeline** | SQL (BigQuery/Redshift) for aggregations + Python for rolling features. **Feature store** (Feast) to ensure train-serve consistency | Real-time feature computation from market data feed. Feature store essential to avoid train-serve skew | Lightweight: rolling mean/std computed in streaming window. Must be stateless per metric (thousands of metrics) | Weather forecast API call → feature computation → model inference. Weather API is the critical external dependency | SQL aggregations on event logs: `COUNT(logins) OVER (7 days)`, `AVG(quiz_score) OVER (14 days)`. Feature store (Feast) to ensure same features used in training and serving. Academic calendar as a static lookup table |
| **Model serialization** | LightGBM: native `.txt` or ONNX. Prophet: pickle (but large). Store in S3 with MLflow tracking | LSTM: TorchScript or ONNX for production inference. GARCH: statsmodels pickle | Isolation Forest: joblib. Autoencoder: TorchScript. Both are small (<100MB) | LightGBM: ONNX. TFT: TorchScript. Ensemble: custom serving logic | Prophet: pickle (~50MB). LightGBM churn model: native `.txt` (~5MB). Both versioned in MLflow. Churn model is tiny — runs in Lambda easily |
| **Data validation** | Check: no negative sales, no future dates, promotion calendar is populated, all SKUs present | Check: market is open (no predictions on holidays), price data is not stale (exchange delay), no stock splits unaccounted for | Check: metric is reporting (missing data = potential outage, don't wait for anomaly detection!), values are within physical range (CPU: 0–100%) | Check: weather forecast received, all 48 hours populated, temperature in plausible range (-40 to 50°C), historical load data complete | Check: event log pipeline is not lagging (>1 hour delay = stale features), exam calendar is populated for upcoming semester, no duplicate student IDs, session_duration within plausible range (0–12 hours) |
| **Scalability challenge** | 10K–1M SKUs × 90 days × daily = up to 90M predictions per run. Need distributed prediction (Spark) or lightweight model | Thousands of securities, each with unique model or features. Prediction must be fast enough for all before market opens | **Thousands of servers × dozens of metrics = millions of time series**. Most extreme scale requirement. Need per-series lightweight models or shared embedding | Hundreds to thousands of grid nodes. More manageable scale than AD | Millions of students × feature computation + inference per student per night. Feature computation (SQL aggregations over event logs) is the bottleneck, not model inference. Use pre-computed feature tables and incremental updates |
| **A/B testing** | Shadow mode: new model runs alongside old. Compare forecast accuracy. Promote when new model wins on MASE for 4 weeks | Paper trading: new model generates signals but doesn't trade. Compare PnL vs live model | Canary deployment: new model on 5% of servers. Compare false positive rate and detection latency | Shadow forecasting: new model's forecast visible to operators alongside production forecast. Promote after 2 months of superior performance | **Randomized controlled trial**: randomly assign 50% of at-risk students to new model's nudge strategy vs old model's. Measure 30-day retention rate. This is the gold standard because you measure the *downstream impact* (retention), not just prediction accuracy |
| **Rollback plan** | If new model's MAPE degrades > 5% relative to old, auto-rollback to previous version. Alert ML team | If live PnL drawdown > 2%, immediate auto-killswitch to flat positions + rollback to previous model | If false positive rate > 20%, auto-rollback. If recall drops, alert and manual investigation | If MAPE > 5% for 3 consecutive days, auto-rollback to previous model | If retention rate in treatment group drops below control for 2 consecutive weeks, auto-rollback to previous model. Also: if nudge fatigue increases (students unsubscribing from notifications), pause and review |

> [!WARNING]
> **Train-serve skew is the #1 production ML bug.** Your features in production must be computed EXACTLY the same way as in training. A common failure: training uses pandas `rolling(7).mean()` (which excludes current row) but production uses a SQL window function that includes it → subtle prediction errors.

---

## Step 13 — Monitoring & Retraining

### 🔑 Fundamentals at This Step

| Concept | What It Means | Why Mandatory |
|---------|---------------|---------------|
| **Data drift** | Input distribution changes (feature values shift) | Model was trained on old distribution → predictions degrade |
| **Concept drift** | Relationship between features and target changes | Same inputs now map to different outputs → model is wrong |
| **Model performance degradation** | Accuracy metrics worsen over time | The whole point — catch problems before business impact |
| **Retraining strategy** | When and how to retrain: scheduled vs triggered | Keep model fresh without unnecessary compute |
| **Champion-challenger** | Always have a fallback model ready | New model might be worse; need quick rollback |
| **Alerting** | Automated notifications when metrics breach thresholds | Humans can't watch dashboards 24/7 |

### Problem Comparison

| Aspect | 🛒 DF | 📈 SP | 🖥️ AD | ⚡ EF | 🎓 ET |
|--------|------|------|------|------|------|
| **Common drift types** | **Concept drift**: new competitor enters market → demand patterns change. **Data drift**: new product categories added | **Constant concept drift**: markets evolve continuously. What worked in 2023 may not work in 2024 (regime change) | **Data drift**: infrastructure upgrades change "normal" (more CPU cores → lower utilization). **Concept drift**: new application deployed → different resource patterns | **Concept drift**: building retrofits (better insulation → lower heating load). **Data drift**: new solar panels → different net load patterns | **Concept drift**: platform UI redesign changes user behavior (new navigation → different engagement patterns). **Data drift**: new student demographics (international expansion), new course categories. **Sudden shift**: pandemic → everyone goes online → model trained on pre-COVID data is useless |
| **How to detect drift** | Monitor MAPE weekly per SKU group. PSI (Population Stability Index) on features. Alert if MAPE > 1.5× historical average | Monitor Sharpe ratio (rolling 30 days). If Sharpe < 0 for 2 weeks, trigger review. Feature distribution monitoring with KL divergence | Monitor false positive rate weekly. If FP rate increases > 50% → "normal" baseline has shifted. Also monitor anomaly score distribution | Monitor MAPE by hour-of-day weekly. If morning peak MAPE degrades → possible infrastructure change. Weather feature correlation check | Monitor churn prediction precision weekly (via intervention outcome tracking). PSI on key features (session_duration distribution). If nudge response rate drops → the model or the intervention is stale. DAU: compare forecast vs actual weekly |
| **Retraining frequency** | **Weekly** (incorporate last week's actuals). Full retrain **monthly** (with hyperparameter search) | **Daily or weekly** (markets evolve fast). Some hedge funds retrain intraday | **Monthly** (retrain "normal" baseline). Or triggered by infrastructure changes (new deployment → immediate retrain) | **Weekly** (new actuals) + **seasonal retrain** (before summer/winter peak season with fresh weather patterns) | **Bi-weekly** (churn model: incorporate 2 weeks of new outcomes). **Semester-start retrain** (full hyperparameter tuning before each new semester). DAU Prophet: monthly retrain |
| **Why this frequency?** | Demand patterns evolve slowly (weeks). Promotions change weekly. Monthly retrain catches seasonal transitions | Markets are non-stationary — stale models lose alpha quickly. Top quant funds retrain continuously | Normal behavior drifts slowly (hardware aging, traffic growth). But discrete events (deployment) need immediate response | Energy patterns are seasonal — weekly captures recent trends, seasonal retrain adapts to changing climate patterns | Student behavior is relatively stable within a semester. Bi-weekly captures recent engagement patterns. Semester-start retrain adapts to new student cohort demographics and course catalog changes |
| **Retraining trigger** | Scheduled (weekly) + triggered (MAPE > threshold for 3 consecutive days) | Scheduled (daily) + triggered (Sharpe < 0 for 1 week) | Scheduled (monthly) + triggered (infrastructure change event OR FP rate spike) | Scheduled (weekly) + triggered (MAE > 2× baseline for 2 consecutive days) | Scheduled (bi-weekly) + triggered (churn precision drops > 10 pts OR major platform change: new app version, pricing change, content library overhaul) |
| **What to monitor (dashboard)** | MAPE by SKU group, forecast bias (consistently over/under?), feature drift scores, data freshness | PnL curve, Sharpe ratio, position sizes, feature importance stability, execution slippage | Alert count per day, precision (from user feedback: was alert useful?), detection latency, system resource usage | MAPE by hour, peak prediction accuracy, weather forecast quality (from provider), model vs baseline comparison | Churn: precision/recall by week, nudge response rate, feature importance stability, student segment performance. DAU: forecast vs actual by day, forecast error on exam weeks vs normal weeks, feature drift scores |
| **Human-in-the-loop** | Category managers can override forecasts for specific events ("we're running a TV ad campaign, add 30%") | Risk manager reviews large positions. Can override model limits | On-call engineer provides feedback: "true anomaly" or "false alarm" → labels fed back for retraining | Grid operator can adjust forecast manually for extreme events (eclipse, World Cup, etc.) | **Counselor/mentor review**: for highest-risk students (>90% churn probability), a human counselor reviews before sending interventions. Counselors can provide feedback: "student is on leave of absence — don't count as churn". Product team adjusts nudge content based on response rates |
| **Feedback loop** | Actual sales come in next day → compute error → automatically logged → feeds retraining data + drift detection | Trade execution and PnL are immediate feedback → know if model was right within hours/days | Engineer response (investigate or dismiss) → label quality improves → model improves | Actual load known within 15 min → immediate error computation → feeds monitoring dashboard | **Delayed feedback**: churn outcome known in 7–30 days (depending on churn definition). Nudge response (opened email? returned to platform?) known in 1–3 days. This delay means you're always evaluating on slightly stale labels — plan for it |

> [!CAUTION]
> **The model is never "done."** In production, a model without monitoring will silently degrade. Budget 40% of ML effort for monitoring and maintenance. The famous quote: "Deploying the model is only 20% of the work."

---

## 🎯 Summary: The Complete Pipeline at a Glance

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                          TIME SERIES ML PIPELINE                                     │
├──────────────┬───────────────────────────────────────────────────────────────────────┤
│ Step         │ Key Decision                                                          │
├──────────────┼───────────────────────────────────────────────────────────────────────┤
│ 1. Define    │ Forecast vs Detect vs Classify? Horizon? Granularity?                │
│ 2. Collect   │ What exogenous data? What's available at prediction time?             │
│ 3. EDA       │ What seasonalities? Trend? ACF/PACF patterns?                        │
│ 4. Transform │ Stationary? What differencing? Log transform?                         │
│ 5. Features  │ Which lags? Rolling windows? Calendar? Exogenous?                    │
│ 6. Split     │ Temporal only! Walk-forward CV? Expanding or sliding?                │
│ 7. Baseline  │ Naïve? Seasonal naïve? Can you even beat it?                         │
│ 8. Model     │ Statistical vs ML vs DL? Single vs global model?                     │
│ 9. Tune      │ Bayesian opt + temporal CV. Watch for overfitting!                    │
│ 10. Evaluate │ Right metric for the problem. Slice by segment/time.                 │
│ 11. Explain  │ SHAP, attention, decomposition. Build stakeholder trust.             │
│ 12. Deploy   │ Batch vs real-time? Feature pipeline parity? Scalability?            │
│ 13. Monitor  │ Drift detection. Retraining triggers. Human-in-the-loop.             │
└──────────────┴───────────────────────────────────────────────────────────────────────┘
```

## 📊 Quick Reference: Which Problem Uses What

| | 🛒 Demand | 📈 Stock | 🖥️ Anomaly | ⚡ Energy | 🎓 EdTech |
|---|---|---|---|---|---|
| **Task** | Regression | Regression | Detection | Regression | Regression (DAU) + Classification (churn) |
| **Stationarity needed?** | Yes (for ARIMA) | Use returns | No | Yes (for ARIMA) | Only for DAU (classical models) |
| **Key transform** | Log + seasonal diff | Returns | Z-score | Log + diff | Log for DAU; none for churn |
| **Top model** | LightGBM / Prophet | LSTM / GARCH | Isolation Forest / Autoencoder | LightGBM / TFT | Prophet (DAU) / LightGBM (churn) |
| **Top feature** | is_promotion | rolling_volatility | z_score | temperature | days_since_last_login / is_exam_week |
| **Primary metric** | MAPE | Directional accuracy | Precision@Recall | MAPE | MAPE (DAU) / AUC-PR (churn) |
| **Deploy mode** | Batch (nightly) | Real-time + Batch | Real-time streaming | Batch + Online | Batch + Event-triggered |
| **Retrain freq** | Weekly | Daily | Monthly | Weekly | Bi-weekly + semester-start |
| **Biggest challenge** | New products (cold start) | Market efficiency (hard to beat random walk) | Class imbalance (99.9% normal) | Extreme weather events | Cold-start (new courses/students), delayed feedback (churn outcome known in 7–30 days) |

---

> [!IMPORTANT]
> **How to use this guide for learning**:
> 1. **Read column 1 first** — master the fundamentals at each step regardless of problem
> 2. **Pick ONE problem column** — follow it top to bottom to see the full journey
> 3. **Compare across problems** — understand WHY different problems make different choices at the same step
> 4. **Try to reason about a NEW problem** (e.g., patient health monitoring, web traffic forecasting, ride-sharing demand) — which column does it resemble most? Where does it differ?
