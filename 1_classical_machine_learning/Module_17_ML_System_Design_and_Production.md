# Module 17: ML System Design & Production (Interview Scenarios)

---

> 📝 **Why this module matters:** Knowing algorithms is necessary but not sufficient. Interviewers at top companies (Google, Meta, Amazon, Netflix) ask **"Design an ML system for X"** to test whether you can go from a vague business problem to a production-ready ML pipeline. This module teaches you to think end-to-end — from data to deployment.

---

## 17.1 End-to-End ML Pipeline Design

### 17.1.1 The Full ML Pipeline — Overview

Every production ML system follows a similar lifecycle. Understanding each stage deeply — and the failure modes at each — is what separates a junior ML engineer from a senior one.

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                        END-TO-END ML PIPELINE                                    │
│                                                                                  │
│  ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌──────────┐  │
│  │   Data     │──▶│   Data    │──▶│  Feature   │──▶│  Model    │──▶│  Model   │  │
│  │ Ingestion  │   │Validation │   │Engineering │   │ Training  │   │Evaluation│  │
│  └───────────┘   └───────────┘   └───────────┘   └───────────┘   └──────────┘  │
│                                                                        │         │
│                                                                        ▼         │
│  ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌──────────┐  │
│  │  Monitor   │◀──│  Logging  │◀──│  Serving   │◀──│ Deployment│◀──│  Model   │  │
│  │  & Alert   │   │ & Metrics │   │(Inference) │   │           │   │ Registry │  │
│  └───────────┘   └───────────┘   └───────────┘   └───────────┘   └──────────┘  │
│                                                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │                    FEEDBACK LOOP (Retraining Trigger)                        │ │
│  └──────────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────────┘
```

Let's walk through each stage in detail.

---

### 17.1.2 Stage 1: Data Ingestion

**What it is:** Collecting raw data from various sources and bringing it into a unified storage system.

**Common data sources in production:**

| Source Type | Examples | Ingestion Method |
|------------|---------|-----------------|
| **Databases** | MySQL, PostgreSQL, MongoDB | ETL pipelines (batch), CDC (real-time) |
| **Event Streams** | User clicks, purchases, page views | Kafka, Kinesis, Pub/Sub (real-time) |
| **APIs** | Third-party services, internal microservices | REST/gRPC calls, webhooks |
| **Files** | CSV, JSON, Parquet on S3/GCS | Batch file ingestion |
| **Logs** | Server logs, application logs | Fluentd, Logstash, CloudWatch |

**Batch vs. Streaming Ingestion:**

```
BATCH INGESTION                         STREAMING INGESTION
─────────────────                       ───────────────────
• Scheduled intervals (hourly/daily)    • Continuous, event-driven
• Higher latency (minutes to hours)     • Low latency (seconds to milliseconds)
• Simpler to implement                  • More complex infrastructure
• Use: Historical analysis, nightly     • Use: Real-time fraud detection,
  model retraining                        live recommendations

Example:                                Example:
  "Every night at 2AM, pull all          "Every time a user clicks,
   yesterday's transactions from          stream the event to Kafka,
   the database into our data lake."      process in Flink, and update
                                          the feature store."
```

**Data Storage Formats:**

| Format | Best For | Key Property |
|--------|---------|-------------|
| **CSV** | Small datasets, quick prototyping | Human-readable, but slow for large data |
| **Parquet** | Large columnar datasets | Column-oriented, compressed, fast reads |
| **Avro** | Streaming data, schema evolution | Row-oriented, schema embedded |
| **ORC** | Hive/Hadoop workloads | Optimized for Hadoop ecosystem |
| **Delta Lake / Iceberg** | ACID transactions on data lakes | Versioning, time travel, ACID guarantees |

**Data Lake vs. Data Warehouse:**

```
DATA LAKE                                    DATA WAREHOUSE
──────────                                   ───────────────
• Raw, unprocessed data (any format)         • Cleaned, structured data (schema-on-write)
• Schema-on-read                             • Schema-on-write
• Cheap storage (S3, GCS, ADLS)              • Optimized for querying (BigQuery, Snowflake, Redshift)
• For data scientists, ML engineers          • For analysts, business intelligence
• Can become a "data swamp" without          • Strict governance, but less flexible
  governance

                            DATA LAKEHOUSE
                            ──────────────
                            • Best of both worlds
                            • Raw storage + structured querying
                            • Delta Lake, Apache Iceberg
                            • Supports ML + BI workloads
```

> 🔑 **Interview tip:** When asked about data ingestion, always mention: (1) data freshness requirements, (2) data volume, (3) data quality checks at ingestion, (4) idempotency (re-running ingestion shouldn't duplicate data).

---

### 17.1.3 Stage 2: Data Validation

**What it is:** Automatically checking that incoming data meets expected quality standards BEFORE it enters the ML pipeline.

**Why it's critical:** Bad data = bad model. "Garbage in, garbage out" is the #1 cause of ML failures in production.

**What to validate:**

```
DATA VALIDATION CHECKS
──────────────────────

1. SCHEMA VALIDATION
   • Expected columns present?
   • Data types correct? (e.g., age is integer, not string)
   • New unexpected columns?

2. STATISTICAL VALIDATION
   • Feature distributions match historical patterns?
   • Mean/variance within expected range?
   • Null rate within acceptable threshold?
   • Min/max values in expected range?

3. DATA COMPLETENESS
   • Expected number of rows? (e.g., "we should have ~1M daily transactions")
   • Missing values below threshold?
   • All expected categories present?

4. DATA FRESHNESS
   • Is data from the correct time period?
   • Is data arriving on time?
   • Any unexpected gaps in timestamps?

5. CROSS-FEATURE VALIDATION
   • Logical consistency (age > 0, income >= 0)
   • Referential integrity (all user_ids exist in user table)
```

**Tools for data validation:**

| Tool | Provider | Key Feature |
|------|---------|-------------|
| **Great Expectations** | Open-source | Define "expectations" as code, generate data docs |
| **TensorFlow Data Validation (TFDV)** | Google | Schema inference, anomaly detection, drift detection |
| **Deequ** | Amazon | Built on Spark, unit tests for data |
| **Pandera** | Open-source | Pandas DataFrame validation with schemas |

**Example with Great Expectations:**

```python
import great_expectations as gx

# Define expectations
validator = context.get_validator(batch_request=batch_request)

# Schema checks
validator.expect_column_to_exist("income")
validator.expect_column_values_to_be_of_type("income", "float64")

# Statistical checks
validator.expect_column_mean_to_be_between("income", min_value=30000, max_value=100000)
validator.expect_column_values_to_not_be_null("income", mostly=0.99)  # 99% non-null

# Range checks
validator.expect_column_values_to_be_between("age", min_value=18, max_value=120)

# Completeness checks
validator.expect_table_row_count_to_be_between(min_value=900000, max_value=1100000)

results = validator.validate()
if not results.success:
    alert_data_team(results)  # Block pipeline and notify
```

> ⚠️ **Data validation should BLOCK the pipeline if critical checks fail.** A model trained on corrupted data is worse than no model at all. Set up alerts and circuit breakers.

---

### 17.1.4 Stage 3: Feature Engineering & Feature Store

**Feature engineering** was covered in Module 3. Here we focus on the **production** side: the Feature Store.

#### What Is a Feature Store?

A **Feature Store** is a centralized repository for storing, managing, serving, and reusing ML features across teams and models.

**The problem it solves:**

```
WITHOUT A FEATURE STORE:                    WITH A FEATURE STORE:
──────────────────────                      ────────────────────
                                           
Team A: Computes "user_avg_spend"           ┌──────────────────┐
  differently than Team B.                  │   Feature Store   │
  Both have bugs, neither knows.            │                   │
                                            │  user_avg_spend   │── Team A uses
Team B: Re-implements same features         │  user_click_rate  │── Team B uses
  from scratch. Wastes 3 weeks.             │  item_popularity  │── Both teams use
                                            │  user_tenure_days │
Training uses Pandas on batch data,         │                   │
  but serving needs real-time.              │  Offline Store ◄──│── Training (batch)
  Features computed differently!            │  Online Store  ◄──│── Serving (real-time)
  → Train-serve skew.                       └──────────────────┘
                                            
Result: Train-serve skew,                   Result: Consistent features,
  duplicated work, bugs.                      reuse across teams, no skew.
```

#### Feature Store Architecture

```
                    ┌──────────────────────────────────────────┐
                    │              FEATURE STORE                │
                    │                                           │
┌──────────┐       │  ┌────────────┐       ┌────────────┐     │
│ Raw Data │──────▶│  │   Feature   │──────▶│  Offline    │     │
│ Sources  │       │  │ Transform   │       │   Store     │─────│──▶ Model Training
└──────────┘       │  │  Pipeline   │       │ (Warehouse) │     │   (batch reads)
                    │  └────────────┘       └────────────┘     │
                    │        │                                   │
                    │        │  Materialization                  │
                    │        ▼                                   │
                    │  ┌────────────┐                            │
                    │  │   Online    │────────────────────────────│──▶ Model Serving
                    │  │   Store    │                            │   (low-latency reads)
                    │  │ (Redis/    │                            │
                    │  │  DynamoDB) │                            │
                    │  └────────────┘                            │
                    │                                           │
                    │  ┌────────────┐                            │
                    │  │  Feature    │  ← Metadata, lineage,     │
                    │  │  Registry   │    versioning, docs       │
                    │  └────────────┘                            │
                    └──────────────────────────────────────────┘
```

**Key components:**

| Component | Purpose | Technology Examples |
|-----------|---------|-------------------|
| **Feature Transform Pipeline** | Compute features from raw data | Spark, Flink, dbt, SQL |
| **Offline Store** | Historical feature values for training | BigQuery, Hive, S3/Parquet |
| **Online Store** | Latest feature values for real-time serving | Redis, DynamoDB, Cassandra |
| **Feature Registry** | Metadata: who created feature, schema, version, docs | Feast, Tecton, Hopsworks |
| **Materialization** | Sync features from offline → online store | Scheduled batch jobs or streaming |

**Popular Feature Store tools:**

| Tool | Type | Key Strength |
|------|------|-------------|
| **Feast** | Open-source | Lightweight, flexible, integrates with many backends |
| **Tecton** | Managed (commercial) | Real-time features, streaming support |
| **Hopsworks** | Open-source + managed | Full platform with model registry |
| **Vertex AI Feature Store** | Google Cloud | Integrated with GCP ecosystem |
| **SageMaker Feature Store** | AWS | Integrated with SageMaker |

#### Online vs. Offline Feature Computation

```
OFFLINE FEATURES                            ONLINE FEATURES
(Pre-computed, batch)                       (Computed in real-time)
────────────────────                        ──────────────────────

• User's average purchase in last 30 days   • Time since last login (right now)
• Number of transactions this month         • Number of items in current cart
• User's historical churn risk score        • Current session duration
• Item's popularity score (last 7 days)     • Real-time fraud score of this transaction

Computation:                                Computation:
  Batch job (daily/hourly)                    Stream processing (Flink, Spark Streaming)
  SQL on data warehouse                       or on-the-fly at inference time
  Materialized to offline + online store      Written to online store immediately

Latency: Minutes to hours                   Latency: Milliseconds
```

**The critical concept — Train-Serve Skew:**

```
TRAIN-SERVE SKEW
────────────────

Definition: The features used during training are computed DIFFERENTLY
than the features used during serving. This causes model performance
to degrade silently in production.

Common causes:
  1. Training uses Pandas, serving uses SQL → different joins, aggregations
  2. Training uses point-in-time correct data, serving accidentally leaks future data
  3. Feature transformations (scaling, encoding) differ between training and serving
  4. Time-window features computed on different time ranges

Prevention:
  ✅ Use a feature store (same computation pipeline for train & serve)
  ✅ Log features at inference time → compare with training features
  ✅ Use exactly the same preprocessing code in training and serving
  ✅ Monitor feature distributions in production
```

> 🔑 **Train-serve skew is one of the most common and insidious bugs in production ML.** Feature stores are the best defense.

---

### 17.1.5 Stage 4: Model Training

In production, model training is not just `model.fit(X, y)` in a notebook. It involves:

**Training Infrastructure:**

```
┌────────────────────────────────────────────────┐
│              TRAINING PIPELINE                  │
│                                                 │
│  1. CONFIGURATION                               │
│     • Hyperparameters (from config file/sweep)  │
│     • Training data version (exact snapshot)    │
│     • Feature set version                       │
│     • Random seeds (for reproducibility)        │
│                                                 │
│  2. DATA LOADING                                │
│     • Load from feature store (offline)         │
│     • Apply train/val/test split               │
│     • Apply any runtime augmentation            │
│                                                 │
│  3. TRAINING                                    │
│     • Train model with specified config         │
│     • Log all metrics per epoch/iteration       │
│     • Save checkpoints periodically             │
│                                                 │
│  4. EXPERIMENT TRACKING                         │
│     • Log: hyperparams, metrics, artifacts      │
│     • Compare with previous experiments         │
│     • Track data version, code version          │
│                                                 │
│  5. ARTIFACT STORAGE                            │
│     • Save trained model (serialized)           │
│     • Save preprocessing pipeline               │
│     • Save feature schema                       │
│     • Save evaluation results                   │
│                                                 │
└────────────────────────────────────────────────┘
```

**Experiment Tracking — What to Log:**

| What to Log | Why | Example |
|-------------|-----|---------|
| **Hyperparameters** | Reproduce the experiment | `learning_rate=0.01, max_depth=6, n_estimators=500` |
| **Metrics** | Compare performance | `AUC=0.94, F1=0.87, precision=0.91` |
| **Training data version** | Reproduce exactly | `dataset_v3_2024_01_15` |
| **Code version** | Reproduce exactly | Git commit hash `a1b2c3d` |
| **Model artifacts** | Deploy later | `model.pkl`, `scaler.pkl`, `encoder.pkl` |
| **Feature importance** | Debugging | SHAP summary plot, permutation importance |
| **Training curves** | Diagnose over/underfitting | Loss vs. epoch, metrics vs. epoch |
| **Environment** | Reproduce exactly | Python version, package versions |

**Experiment Tracking Tools:**

| Tool | Type | Key Strength |
|------|------|-------------|
| **MLflow** | Open-source | Most popular, integrates everywhere |
| **Weights & Biases (W&B)** | Managed | Beautiful UI, real-time dashboards |
| **Neptune** | Managed | Excellent metadata tracking |
| **Comet ML** | Managed | Comparison and visualization |
| **TensorBoard** | Open-source (Google) | Built-in with TensorFlow, also works with PyTorch |

**Example with MLflow:**

```python
import mlflow
import mlflow.sklearn

mlflow.set_experiment("fraud_detection_v2")

with mlflow.start_run(run_name="xgboost_tuned"):
    # Log hyperparameters
    mlflow.log_param("learning_rate", 0.01)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("n_estimators", 500)
    mlflow.log_param("data_version", "v3_2024_01_15")
    
    # Train
    model = XGBClassifier(learning_rate=0.01, max_depth=6, n_estimators=500)
    model.fit(X_train, y_train)
    
    # Log metrics
    y_pred = model.predict(X_val)
    mlflow.log_metric("auc", roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
    mlflow.log_metric("f1", f1_score(y_val, y_pred))
    mlflow.log_metric("precision", precision_score(y_val, y_pred))
    mlflow.log_metric("recall", recall_score(y_val, y_pred))
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
    
    # Log artifacts (SHAP plot, confusion matrix, etc.)
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact("shap_summary.png")
```

---

### 17.1.6 Stage 5: Model Evaluation (Offline)

Before deploying a model, you must rigorously evaluate it **offline**.

**Multi-dimensional evaluation:**

```
MODEL EVALUATION CHECKLIST
──────────────────────────

1. PERFORMANCE METRICS
   ├── Primary metric (what you optimize for)
   │     e.g., AUC-PR for imbalanced fraud detection
   ├── Secondary metrics (what you monitor)
   │     e.g., precision, recall, F1, calibration
   └── Compared to:
         • Previous model version (is it better?)
         • Baseline model (is ML worth it?)
         • Random / majority-class predictor

2. SLICE-BASED EVALUATION ← CRITICAL & OFTEN MISSED
   ├── Does the model perform equally well across:
   │     • Different user segments (new vs. returning)
   │     • Different geographies (US vs. India)
   │     • Different time periods (weekday vs. weekend)
   │     • Different demographics (if applicable)
   └── A model with 0.95 AUC overall can have 0.60 AUC
       on a critical minority segment.

3. FAIRNESS EVALUATION
   ├── Demographic parity across protected groups?
   ├── Equalized odds?
   └── See Module 16 for details.

4. ROBUSTNESS CHECKS
   ├── Performance on adversarial examples?
   ├── Performance on edge cases?
   └── Performance with missing features?

5. CALIBRATION
   ├── Are predicted probabilities well-calibrated?
   └── reliability diagram, Brier score

6. SPEED & RESOURCE REQUIREMENTS
   ├── Inference latency (p50, p95, p99)
   ├── Model size (memory footprint)
   └── Can it run within the serving budget?
```

**Slice-based evaluation — worked example:**

```
Overall model performance: AUC = 0.94  ← Looks great!

But when you slice by user tenure:
  
  User Segment          AUC    Count    % of Users
  ──────────────────────────────────────────────────
  New users (< 30 days)  0.72   15,000   15%     ← PROBLEM!
  Mid users (30-180d)    0.93   35,000   35%
  Veteran (> 180 days)   0.97   50,000   50%

  The model is TERRIBLE for new users because it relies heavily
  on historical behavioral features that new users don't have.

  Fix: Create separate features for new users (session-based features)
  or train a separate model for the cold-start segment.
```

> 🔑 **Always do slice-based evaluation.** Aggregate metrics can hide catastrophic failures on important subpopulations. This is a very common interview discussion point.

---

### 17.1.7 Stage 6: Model Registry & Versioning

A **Model Registry** is a centralized catalog of all trained models, their versions, metadata, and lifecycle stage.

```
MODEL REGISTRY
──────────────

┌──────────────────────────────────────────────────────────┐
│                    Model: FraudDetector                   │
│──────────────────────────────────────────────────────────│
│  Version │ Stage       │ AUC   │ Date       │ Author     │
│─────────│────────────│──────│───────────│───────────│
│  v1.0    │ Archived    │ 0.88  │ 2024-01-15 │ Alice      │
│  v1.1    │ Archived    │ 0.91  │ 2024-03-01 │ Alice      │
│  v2.0    │ Production  │ 0.94  │ 2024-05-10 │ Bob        │
│  v2.1    │ Staging     │ 0.95  │ 2024-06-01 │ Bob        │
│  v3.0    │ Development │ 0.93  │ 2024-06-15 │ Carol      │
│──────────────────────────────────────────────────────────│
│  Stages:                                                  │
│    Development → Staging → Production → Archived          │
│                                                           │
│  Each version stores:                                     │
│    • Serialized model file                                │
│    • Training code (git hash)                             │
│    • Training data version                                │
│    • Preprocessing pipeline                               │
│    • Evaluation metrics                                   │
│    • Feature schema                                       │
│    • Approval status                                      │
└──────────────────────────────────────────────────────────┘
```

**Model lifecycle stages:**

| Stage | Meaning | Who Approves |
|-------|---------|-------------|
| **Development** | Model is being trained and iterated on | ML engineer |
| **Staging** | Model passed offline evaluation, undergoing A/B test or shadow deployment | ML engineer + peer review |
| **Production** | Model is actively serving predictions to users | ML lead + product manager |
| **Archived** | Previous production model, kept for rollback | Automatic |

```python
# MLflow Model Registry example
import mlflow

# Register a new model version
result = mlflow.register_model(
    model_uri="runs:/abc123/model",
    name="FraudDetector"
)
# result.version = "3"

# Transition model stage
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="FraudDetector",
    version="3",
    stage="Staging"
)

# Load production model for serving
model = mlflow.pyfunc.load_model("models:/FraudDetector/Production")
prediction = model.predict(new_data)
```

---

### 17.1.8 Stage 7: Model Deployment & Serving

**Deployment Patterns:**

```
DEPLOYMENT PATTERN COMPARISON
─────────────────────────────

1. BATCH PREDICTION (Offline)
   ┌─────┐    ┌─────────┐    ┌────────┐    ┌──────────┐
   │Data │───▶│  Model   │───▶│Results │───▶│ Database │
   │Store│    │(scheduled│    │ File   │    │  / API   │
   └─────┘    │  job)    │    └────────┘    └──────────┘
              └─────────┘
   • Predictions computed periodically (hourly/daily)
   • Results stored in a table, served via lookup
   • Low infra complexity
   • Use: Email recommendations, churn scores, credit scores

2. REAL-TIME PREDICTION (Online)
   ┌──────┐    ┌───────────┐    ┌─────┐
   │Client│───▶│Model      │───▶│Reply│
   │      │◀───│ Server    │◀───│     │
   └──────┘    │(REST/gRPC)│    └─────┘
               └───────────┘
   • Model served as a microservice (API endpoint)
   • Low-latency (< 100ms typically)
   • Scales horizontally
   • Use: Fraud detection, search ranking, ad targeting

3. EDGE DEPLOYMENT
   ┌──────────┐
   │ Mobile   │  ← Model runs ON the device
   │ Device / │  ← No network call needed
   │ IoT      │  ← TFLite, ONNX, CoreML
   └──────────┘
   • Ultra-low latency, works offline
   • Limited compute/memory
   • Model must be small and optimized
   • Use: On-device keyboard predictions, wake word detection

4. STREAMING PREDICTION
   ┌──────┐    ┌─────────┐    ┌─────┐    ┌──────┐
   │Event │───▶│ Stream   │───▶│Model│───▶│Action│
   │Stream│    │Processor │    │     │    │      │
   │(Kafka│    │(Flink/   │    │     │    │      │
   │)     │    │ Spark)   │    │     │    │      │
   └──────┘    └─────────┘    └─────┘    └──────┘
   • Process each event as it arrives
   • Good for event-driven architectures
   • Use: Real-time anomaly detection, IoT monitoring
```

**Serving Infrastructure:**

| Tool | Type | Key Feature |
|------|------|-------------|
| **TensorFlow Serving** | Google | Optimized for TF models, gRPC support |
| **TorchServe** | PyTorch | Multi-model serving, model management |
| **Triton Inference Server** | NVIDIA | Multi-framework, GPU optimization |
| **Seldon Core** | Kubernetes-native | Model serving + monitoring + explainability |
| **BentoML** | Open-source | Easy packaging, multi-framework |
| **FastAPI** | Python | Lightweight, custom serving |
| **SageMaker Endpoints** | AWS | Managed, auto-scaling |
| **Vertex AI Prediction** | GCP | Managed, auto-scaling |

**Example: Serving with FastAPI:**

```python
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# Load model and preprocessor at startup
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

class PredictionRequest(BaseModel):
    income: float
    age: int
    credit_score: int
    debt: float
    employment_years: int

class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    model_version: str

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    # Transform input
    features = np.array([[
        request.income, request.age, request.credit_score,
        request.debt, request.employment_years
    ]])
    features_scaled = scaler.transform(features)
    
    # Predict
    prob = model.predict_proba(features_scaled)[0, 1]
    label = "approved" if prob >= 0.5 else "denied"
    
    return PredictionResponse(
        prediction=label,
        probability=round(prob, 4),
        model_version="v2.0"
    )
```

**Latency Optimization Strategies:**

```
REDUCING INFERENCE LATENCY
──────────────────────────

1. MODEL OPTIMIZATION
   • Model distillation (train smaller model to mimic larger one)
   • Pruning (remove low-weight connections)
   • Quantization (float32 → int8)
   • Feature reduction (fewer features → faster preprocessing)

2. SERVING OPTIMIZATION
   • Batch inference (group multiple requests)
   • Model caching (keep model in memory, not loaded per request)
   • Async preprocessing (pipeline parallelism)
   • GPU inference for heavy models

3. INFRASTRUCTURE
   • Horizontal scaling (multiple model replicas)
   • Auto-scaling based on traffic
   • Geographic distribution (serve from nearest region)
   • Connection pooling and load balancing

4. FEATURE OPTIMIZATION
   • Pre-compute features (feature store online store)
   • Cache frequently requested features
   • Minimize feature store lookups
```

---

### 17.1.9 Stage 8: Monitoring, Logging & Alerting

> ⚠️ **A model that performs well at deployment can silently degrade over time.** Without monitoring, you won't know until business metrics drop — and by then, the damage is done.

**What to monitor:**

```
MONITORING LAYERS
─────────────────

LAYER 1: INFRASTRUCTURE METRICS
  • CPU/Memory usage
  • Request latency (p50, p95, p99)
  • Throughput (requests/second)
  • Error rate (5xx, 4xx responses)
  • Model server uptime

LAYER 2: MODEL INPUT MONITORING
  • Feature distributions (are inputs changing?)
  • Missing value rates
  • Out-of-range values
  • New categories in categorical features
  → Detects DATA DRIFT

LAYER 3: MODEL OUTPUT MONITORING
  • Prediction distribution (are predictions changing?)
  • Confidence scores distribution
  • Prediction rate changes (e.g., suddenly approving 90% vs. usual 60%)
  → Detects PREDICTION DRIFT

LAYER 4: MODEL PERFORMANCE MONITORING
  • Actual vs. predicted (when ground truth becomes available)
  • Performance metrics over time (AUC, F1, precision, recall)
  • Performance by segment/slice
  → Detects CONCEPT DRIFT (requires labels!)

LAYER 5: BUSINESS METRICS
  • Conversion rate, revenue, click-through rate
  • Customer satisfaction, churn rate
  • False positive cost, false negative cost
  → The ultimate measure of model value
```

**Types of Drift:**

| Drift Type | What Changes | Detection | Example |
|-----------|-------------|-----------|---------|
| **Data Drift** (Covariate Shift) | Input feature distributions $P(X)$ | Compare feature distributions over time | Users' income distribution shifts due to inflation |
| **Concept Drift** | Relationship between features and target $P(Y \mid X)$ | Monitor model performance with ground truth labels | What constitutes "fraud" changes (new attack patterns) |
| **Prediction Drift** | Model output distribution $P(\hat{Y})$ | Compare prediction distributions over time | Model suddenly predicting more "high risk" cases |
| **Label Drift** | Target distribution $P(Y)$ | Monitor ground truth label distribution | Fraud rate increases from 0.1% to 0.5% |

**Drift Detection Methods:**

```
DRIFT DETECTION TECHNIQUES
──────────────────────────

1. STATISTICAL TESTS
   • Kolmogorov-Smirnov Test (KS Test)
     - Compares two distributions
     - "Are these two distributions significantly different?"
     - Works for continuous features
   
   • Chi-Square Test
     - For categorical features
     
   • Population Stability Index (PSI)
     - PSI < 0.1: No significant drift
     - 0.1 ≤ PSI < 0.25: Moderate drift (investigate)
     - PSI ≥ 0.25: Significant drift (retrain!)
     
   Formula: PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)

2. DISTANCE-BASED METHODS
   • Jensen-Shannon Divergence
   • Wasserstein Distance (Earth Mover's Distance)

3. WINDOW-BASED METHODS
   • Compare recent window (last 7 days) vs. reference window (training data)
   • Rolling statistics with alerting thresholds
   
4. MODEL-BASED DETECTION
   • Train a classifier to distinguish "old" vs. "new" data
   • If the classifier can distinguish them well → distribution has changed
```

**PSI (Population Stability Index) — Step-by-step:**

```
PSI CALCULATION EXAMPLE
───────────────────────

Feature: "income"
Reference (training): 100,000 samples
Current (production, last week): 10,000 samples

Step 1: Bin the reference distribution into 10 buckets (deciles)
Step 2: Calculate % of reference data in each bucket
Step 3: Calculate % of current data in each bucket
Step 4: Compute PSI

Bucket │ Reference %  │ Current %  │ Diff    │ ln(Curr/Ref)│ Contribution
───────│─────────────│───────────│────────│────────────│─────────────
  1    │   10.0%      │   12.5%    │  2.5%   │   0.223     │   0.006
  2    │   10.0%      │   11.0%    │  1.0%   │   0.095     │   0.001
  3    │   10.0%      │    9.5%    │ -0.5%   │  -0.051     │   0.000
  ...  │    ...       │    ...     │  ...    │    ...      │    ...
  10   │   10.0%      │    6.0%    │ -4.0%   │  -0.511     │   0.020
─────────────────────────────────────────────────────────────────────
                                               Total PSI:    0.08

PSI = 0.08 < 0.1 → No significant drift ✅
```

```python
import numpy as np

def calculate_psi(reference, current, bins=10):
    """Calculate Population Stability Index"""
    # Create bins from reference distribution
    breakpoints = np.percentile(reference, np.arange(0, 101, 100/bins))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    
    # Calculate proportions
    ref_counts = np.histogram(reference, bins=breakpoints)[0] / len(reference)
    cur_counts = np.histogram(current, bins=breakpoints)[0] / len(current)
    
    # Avoid division by zero
    ref_counts = np.clip(ref_counts, 1e-6, None)
    cur_counts = np.clip(cur_counts, 1e-6, None)
    
    # PSI
    psi = np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts))
    return psi

psi_value = calculate_psi(training_income, production_income)
if psi_value >= 0.25:
    trigger_retraining_alert("income", psi_value)
```

**Monitoring Tools:**

| Tool | Type | Best For |
|------|------|---------|
| **Evidently AI** | Open-source | Data/model drift, dashboards |
| **Whylogs / WhyLabs** | Open-source + managed | Data profiling, drift detection |
| **NannyML** | Open-source | Performance estimation without labels |
| **Arize AI** | Managed | Full model observability platform |
| **Prometheus + Grafana** | Open-source | Infrastructure metrics + custom dashboards |
| **DataDog** | Managed | Full-stack monitoring |

---

### 17.1.10 Stage 9: A/B Testing ML Models

**A/B testing** is the gold standard for evaluating whether a new model actually improves business outcomes in production.

**How it works:**

```
A/B TEST SETUP
──────────────

                    ┌──────────────────┐
                    │   TRAFFIC ROUTER  │
                    │   (Load Balancer) │
                    └────────┬─────────┘
                             │
                    ┌────────┴────────┐
                    │                  │
              ┌─────▼─────┐    ┌─────▼─────┐
              │  Control   │    │ Treatment  │
              │  (Model A) │    │ (Model B)  │
              │  50% users │    │  50% users │
              └───────────┘    └───────────┘
                    │                  │
              ┌─────▼─────┐    ┌─────▼─────┐
              │  Measure   │    │  Measure   │
              │  Business  │    │  Business  │
              │  Metrics   │    │  Metrics   │
              └───────────┘    └───────────┘
                    │                  │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │ Statistical Test │
                    │ (Is B better    │
                    │  than A?)       │
                    └─────────────────┘
```

**A/B Testing Checklist:**

```
A/B TEST DESIGN CHECKLIST
─────────────────────────

1. HYPOTHESIS
   "Model B will increase click-through rate by at least 2%
    compared to Model A"

2. METRICS
   • Primary metric: Click-through rate (CTR)
   • Guardrail metrics: Revenue per user, page load time, user satisfaction
   • Guardrails prevent deploying a model that improves CTR
     but hurts revenue (unintended side effects)

3. SAMPLE SIZE & DURATION
   • Power analysis to determine required sample size
   • Typical: 80% power, 5% significance level
   • Run for at least 1-2 full business cycles (weeks)
   • Account for novelty effect (users may behave differently
     just because something is new, not because it's better)

4. RANDOMIZATION
   • Random assignment at USER level (not request level!)
   • User A always sees Model A (consistency)
   • Use consistent hashing: hash(user_id) % 100 < 50 → Model A
   
5. ANALYSIS
   • Two-sample t-test or z-test for proportions
   • Check statistical significance (p < 0.05)
   • Check practical significance (effect size large enough to matter)
   • Check across segments (don't let aggregation hide problems)
```

**Common A/B testing pitfalls:**

| Pitfall | Problem | Solution |
|---------|---------|---------|
| **Peeking** | Checking results too early and stopping when p < 0.05 | Pre-register test duration, use sequential testing |
| **Multiple testing** | Testing 20 metrics → some will be significant by chance | Bonferroni correction, focus on primary metric |
| **Selection bias** | Non-random assignment | Consistent hashing, randomization checks |
| **Novelty/Primacy** | Users react differently to change itself, not the model | Run test long enough for novelty to wear off |
| **Network effects** | Users in group A influence users in group B | Cluster-based randomization (by geography) |
| **Simpson's paradox** | Overall result contradicts subgroup results | Always analyze by key segments |

---

### 17.1.11 Putting It All Together — Full Pipeline Architecture

```
PRODUCTION ML SYSTEM ARCHITECTURE
──────────────────────────────────

┌──────────────────────────────────────────────────────────────────────────┐
│                         DATA LAYER                                       │
│  Sources → Kafka → Data Lake (S3) → Data Warehouse (BigQuery/Redshift)  │
│                                       │                                  │
│                          Data Validation (TFDV / Great Expectations)     │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────────────┐
│                       FEATURE LAYER                                      │
│  Feature Engineering Pipeline (Spark/Flink/dbt)                          │
│  Feature Store:  Offline Store (Parquet/BQ) ←→ Online Store (Redis)      │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────────────┐
│                      TRAINING LAYER                                      │
│  Experiment Tracker (MLflow/W&B) ←→ Training Pipeline (Kubeflow/Airflow)│
│  Hyperparameter Tuning (Optuna) ←→ Distributed Training (if needed)     │
│  Model Registry (MLflow) — version, stage, metadata                     │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────────────┐
│                       SERVING LAYER                                      │
│  Model Server (TF Serving / Triton / FastAPI)                           │
│  A/B Test Router → Model A (control) / Model B (treatment)              │
│  Feature Store Online Lookup → Inference → Response                     │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────────────┐
│                     MONITORING LAYER                                     │
│  Data Drift (Evidently) │ Model Perf (custom) │ Infra (Prometheus)      │
│  Alerting (PagerDuty/Slack) → Retraining Trigger                        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 17.2 Common Interview System Design Questions

> 📝 **Framework for ML system design interviews:** Use the following structure for EVERY ML system design question. It shows the interviewer you think end-to-end, not just about model selection.

```
ML SYSTEM DESIGN INTERVIEW FRAMEWORK
─────────────────────────────────────

1. CLARIFY REQUIREMENTS (2-3 min)
   • What is the business goal?
   • What metrics define success?
   • What are the constraints (latency, scale, cost)?
   • Is labeled data available?
   • Real-time or batch predictions?

2. DEFINE THE ML PROBLEM (3-5 min)
   • Frame as classification, regression, ranking, etc.
   • Define input (features) and output (prediction)
   • Define the target variable precisely

3. DATA (5 min)
   • What data is available?
   • How to collect labels?
   • Data preprocessing and feature engineering
   • Handle class imbalance

4. MODEL SELECTION & TRAINING (5-7 min)
   • Baseline model (start simple!)
   • Advanced model options
   • Training pipeline
   • Offline evaluation metrics

5. SERVING & DEPLOYMENT (5 min)
   • Batch vs. real-time?
   • Latency requirements
   • Feature serving (feature store)
   • A/B testing plan

6. MONITORING & ITERATION (3-5 min)
   • What metrics to monitor?
   • How to detect drift?
   • Retraining strategy
   • Feedback loops

7. POTENTIAL IMPROVEMENTS (2-3 min)
   • What would you do with more time/data?
   • Advanced techniques
   • Scalability considerations
```

---

### 17.2.1 Design a Fraud Detection System

**Step 1: Clarify Requirements**

```
Questions to ask:
• What type of fraud? (Credit card transactions, account takeover, payment fraud?)
• Scale: How many transactions per day? (e.g., 10 million/day)
• Latency: Must we block transactions in real-time? (Yes — < 100ms)
• Current fraud rate? (e.g., 0.1% — highly imbalanced!)
• Cost of false positive? (Blocked legitimate transaction → customer frustration)
• Cost of false negative? (Missed fraud → financial loss)
• Is labeled historical data available? (Yes — chargebacks with ~30 day delay)
```

**Step 2: Define the ML Problem**

```
• TYPE: Binary Classification
• INPUT: Transaction features + user features + contextual features
• OUTPUT: Fraud probability (0 to 1)
• DECISION: Block if probability > threshold (tuned for business cost)

The threshold is NOT 0.5. It's tuned based on:
  Cost of false positive (blocking legit transaction) = $5 (customer annoyance)
  Cost of false negative (missing fraud) = $500 (average fraud amount)
  → Optimal threshold is much lower (e.g., 0.1-0.3) to catch more fraud
```

**Step 3: Data & Features**

```
FEATURE ENGINEERING FOR FRAUD DETECTION
───────────────────────────────────────

TRANSACTION FEATURES (Raw)
• Transaction amount
• Merchant category
• Payment method (card, wallet, bank)
• Transaction time (hour, day of week)
• Transaction location (country, city)

USER HISTORICAL FEATURES (Aggregated, from Feature Store)
• Average transaction amount (7 / 30 / 90 days)
• Number of transactions (1 / 7 / 30 days)
• Number of unique merchants (7 / 30 days)
• Max transaction amount (30 days)
• Typical transaction time (average hour)
• Typical transaction location(s)

VELOCITY FEATURES (Real-time, critical!)
• Number of transactions in last 1 / 5 / 15 / 60 minutes
• Total amount in last 1 / 5 / 15 / 60 minutes
• Number of unique merchants in last hour
• Number of failed transactions in last hour
• Number of distinct cards used from same device

DEVIATION FEATURES (Comparing this transaction to user's history)
• Amount deviation: (current_amount - avg_amount) / std_amount
• Distance from typical location (km)
• Time deviation from typical transaction time
• Is this a new merchant? (never used before)
• Is this a new device/IP?

NETWORK/GRAPH FEATURES (Advanced)
• Is merchant associated with known fraud ring?
• Is device/IP shared with known fraudsters?
• Transaction graph anomaly score
```

**Step 4: Model Selection**

```
MODELING STRATEGY
─────────────────

BASELINE: Rule-based system
  • IF amount > $5000 AND new_merchant AND unusual_time → flag
  • Easy to implement, interpretable, but limited

MODEL v1: LightGBM / XGBoost (Start here!)
  • Handles imbalanced data well (scale_pos_weight)
  • Handles missing values natively
  • Fast training and inference
  • Easy to explain with SHAP

MODEL v2: Ensemble
  • XGBoost + LightGBM + Neural Network
  • Stacking or blending
  • Better performance but more complex

HANDLING IMBALANCE (0.1% fraud rate):
  • Use scale_pos_weight = (n_negative / n_positive)
  • Or SMOTE on training data only (never on validation!)
  • Use Precision-Recall AUC as primary metric (NOT ROC AUC)
  • Stratified cross-validation

EVALUATION METRICS:
  • Primary: Precision-Recall AUC (imbalanced data!)
  • Secondary: Precision@K, Recall at fixed FPR
  • Business: Dollar amount of fraud caught / total fraud
  • Operational: Number of legitimate transactions blocked
```

**Step 5: Serving Architecture**

```
FRAUD DETECTION SERVING ARCHITECTURE
─────────────────────────────────────

                    ┌──────────────────┐
  Transaction  ──▶  │  API Gateway     │
  (from app)        └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Feature Service  │ ← Fetches user features from
                    │                   │   online feature store (Redis)
                    │  Computes real-   │ ← Computes real-time velocity
                    │  time features    │   features from event stream
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  ML Model Server  │ ← XGBoost model
                    │  (< 20ms latency)│ ← Returns fraud probability
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Decision Engine  │ ← Apply threshold
                    │                   │ ← Apply business rules
                    │  Actions:         │ ← (e.g., always allow < $1)
                    │  • Approve        │
                    │  • Block          │
                    │  • Review (queue  │ ← Manual review for borderline
                    │    for human)     │   cases (0.3 < prob < 0.7)
                    └──────────────────┘
                    
  Total latency budget: < 100ms
    Feature lookup:  ~10ms
    Model inference: ~15ms
    Decision logic:  ~5ms
    Network:         ~20ms
    Buffer:          ~50ms
```

**Step 6: Monitoring & Feedback Loop**

```
MONITORING FOR FRAUD DETECTION
──────────────────────────────

1. REAL-TIME MONITORING
   • Fraud score distribution (is it shifting?)
   • Block rate (sudden increase → possible model issue)
   • Latency (p99 < 100ms?)
   • Error rate (model server failures)

2. DELAYED GROUND TRUTH
   • Chargebacks arrive ~30 days later
   • Compute actual precision/recall monthly
   • Compare new fraud patterns vs. training data

3. FEEDBACK LOOP
   ┌─────────────────────────────────────────────────────┐
   │  Transaction → Model Predicts → Decision Made       │
   │       │                              │               │
   │       ▼                              ▼               │
   │  Log features                   Log decision         │
   │  + prediction                   + outcome            │
   │       │                              │               │
   │       └──────── After 30 days ───────┘               │
   │                      │                               │
   │                      ▼                               │
   │              Chargeback arrives                       │
   │              → Label: FRAUD                          │
   │              → Add to training data                  │
   │              → Retrain model weekly                  │
   └─────────────────────────────────────────────────────┘

4. DRIFT DETECTION
   • PSI on top 10 features (weekly)
   • If PSI > 0.25 → trigger retraining alert
   • Monitor new merchant categories, new geographies
```

---

### 17.2.2 Design a Recommendation Engine

**Step 1: Clarify Requirements**

```
Questions to ask:
• What platform? (E-commerce, streaming, news, social media?)
• What are we recommending? (Products, movies, articles, users to follow?)
• Scale: How many users? How many items? (e.g., 100M users, 10M products)
• Latency: Real-time or can be pre-computed?
• Is it homepage recommendations, "similar items", or "you might also like"?
• What signals do we have? (Views, clicks, purchases, ratings, time spent?)
• Cold start: How do we handle new users / new items?
```

**Step 2: Define the ML Problem**

```
RECOMMENDATION = RANKING PROBLEM
────────────────────────────────

Given a user U, rank all candidate items by relevance/interest.

Two stages (because ranking 10M items per request is too expensive):

STAGE 1: CANDIDATE GENERATION (narrow to ~1000 items)
  • Fast, recall-focused (find potentially relevant items)
  • Multiple candidate generators in parallel

STAGE 2: RANKING (rank ~1000 → show top 20)
  • Slower, precision-focused (order by predicted engagement)
  • More sophisticated model with more features

STAGE 3: RE-RANKING (business rules + diversity)
  • Remove already-seen items
  • Ensure diversity (don't show 5 similar items)
  • Apply business rules (promoted items, content policies)
```

**Step 3: Architecture**

```
RECOMMENDATION SYSTEM ARCHITECTURE
───────────────────────────────────

User Request ("Show me homepage recommendations")
         │
         ▼
┌─────────────────────────────────────────────────────┐
│              CANDIDATE GENERATION (Stage 1)          │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────┐│
│  │ Collaborative │  │ Content-Based│  │  Popular   ││
│  │  Filtering    │  │  Filtering   │  │  Items     ││
│  │ (ALS / SVD)  │  │ (Embedding   │  │  (Trending)││
│  │              │  │  similarity) │  │            ││
│  │ ~500 items   │  │  ~300 items  │  │  ~200 items││
│  └──────┬───────┘  └──────┬───────┘  └─────┬──────┘│
│         └──────────────────┼────────────────┘       │
│                            ▼                         │
│                  Merge & Deduplicate                  │
│                  → ~1000 candidates                  │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────┐
│                  RANKING (Stage 2)                   │
│                                                      │
│  For each candidate, compute features:               │
│  • User features (age, history, preferences)         │
│  • Item features (category, price, popularity)       │
│  • Cross features (user-item interactions)           │
│  • Context features (time of day, device)            │
│                                                      │
│  Ranking Model (XGBoost / LightGBM / Deep model):   │
│  → Predict: P(click), P(purchase), P(engagement)    │
│  → Score = w₁·P(click) + w₂·P(purchase)             │
│                                                      │
│  Sort by score → Top 50                              │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────┐
│               RE-RANKING (Stage 3)                   │
│                                                      │
│  • Remove already-seen items                         │
│  • Diversity: MMR (Maximal Marginal Relevance)       │
│    → Ensure variety across categories/genres         │
│  • Business rules: boost promoted items              │
│  • Content policy: filter restricted content         │
│  • Freshness: boost new/recent items                 │
│                                                      │
│  Final: Top 20 items to show                         │
└──────────────────────────────────────────────────────┘
```

**Step 4: Candidate Generation — Deep Dive**

```
CANDIDATE GENERATION METHODS
─────────────────────────────

1. COLLABORATIVE FILTERING (from Module 15)
   
   User-Item Interaction Matrix:
              Item1  Item2  Item3  Item4  Item5
   User1  [    5     3      ?      1      ?   ]
   User2  [    4     ?      ?      1      ?   ]
   User3  [    1     1      ?      5      4   ]
   User4  [    ?     1      5      4      ?   ]

   Matrix Factorization (ALS):
     User matrix (U) × Item matrix (V^T) ≈ Rating matrix
     U: [n_users × k], V: [n_items × k], where k = embedding dimension

     User embedding ≈ user's preferences in k dimensions
     Item embedding ≈ item's characteristics in k dimensions
     
     Score(user, item) = dot_product(user_embedding, item_embedding)

   Fast retrieval: Use Approximate Nearest Neighbors (ANN)
     • FAISS (Facebook), ScaNN (Google), Annoy (Spotify)
     • Pre-compute item embeddings → build ANN index
     • At query time: find 500 nearest items to user embedding
     • Latency: < 10ms for 10M items!

2. CONTENT-BASED FILTERING
   
   For each item, create a feature vector:
     Movie: [genre_action=1, genre_comedy=0, director=Nolan, year=2023, ...]
     Product: [category=electronics, brand=Apple, price_range=high, ...]
   
   Find items similar to what the user has interacted with:
     Similarity = cosine(user_profile_vector, item_feature_vector)
   
   User profile = weighted average of item vectors they've engaged with

3. POPULARITY-BASED
   • Trending items (last 24 hours)
   • Most popular in user's region/category
   • Good for cold-start users

4. KNOWLEDGE-BASED / RULE-BASED
   • "Users who bought X often buy Y"
   • Category-based recommendations
   • Business-driven selections
```

**Step 5: Handling Cold Start**

```
COLD START SOLUTIONS
────────────────────

NEW USER (No interaction history):
  ┌────────────────────────────────────────────────────┐
  │ Phase 1: First visit                               │
  │   → Show popular/trending items                    │
  │   → Use demographic features (age, location)       │
  │   → Ask preferences during onboarding              │
  │                                                    │
  │ Phase 2: After a few interactions (5-10 clicks)    │
  │   → Use content-based filtering on those items     │
  │   → Nearest neighbor in user embedding space       │
  │     (find similar users based on initial behavior) │
  │                                                    │
  │ Phase 3: After sufficient history (50+ interactions)│
  │   → Full collaborative filtering works well        │
  └────────────────────────────────────────────────────┘

NEW ITEM (No interaction data):
  ┌────────────────────────────────────────────────────┐
  │ • Use content features to place in embedding space │
  │ • Show to a small random sample (exploration)      │
  │ • Boost exposure initially ("new item bonus")      │
  │ • Use metadata similarity to existing items        │
  └────────────────────────────────────────────────────┘
```

**Step 6: Evaluation Metrics**

```
RECOMMENDATION EVALUATION
─────────────────────────

OFFLINE METRICS (on held-out data):
  • Recall@K: Of items the user actually engaged with, what fraction
    did we include in our top-K recommendations?
  • Precision@K: Of our top-K recommendations, what fraction did the
    user actually engage with?
  • NDCG@K (Normalized Discounted Cumulative Gain):
    Measures ranking quality — relevant items ranked higher is better
  • MAP@K (Mean Average Precision at K):
    Average precision across all users at cutoff K
  • Hit Rate@K: Fraction of users where at least one recommendation
    was relevant

ONLINE METRICS (A/B test):
  • Click-through rate (CTR)
  • Conversion rate (purchases)
  • Revenue per user
  • Time spent on platform
  • Diversity of consumed content
  • User retention (long-term)
```

---

### 17.2.3 Design a Churn Prediction Pipeline

**Step 1: Clarify Requirements**

```
Questions to ask:
• What type of business? (SaaS, telecom, streaming, e-commerce?)
• Definition of churn? (Cancel subscription? No activity for 30 days?)
• How often do we predict? (Daily? Weekly?)
• What action will we take? (Send offer? Call? Nothing?)
• How far in advance should we predict? (7 days? 30 days?)
• Scale: Number of customers?
```

**Step 2: Define the ML Problem**

```
PROBLEM FRAMING
───────────────

• TYPE: Binary Classification
• INPUT: Customer features (behavioral, transactional, demographic)
• OUTPUT: P(churn within next 30 days)
• LABEL DEFINITION: 
    Churned = 1 if customer cancels/becomes inactive within 30 days of prediction
    Not churned = 0 otherwise

CRITICAL: PREDICTION WINDOW
────────────────────────────

  Feature Window             Gap      Prediction Window
  (data used for features)   (avoid   (label period)
                              leakage)
  ◄──── 90 days ────►        ◄ 7d ►   ◄── 30 days ──►
  
  │                 │         │        │              │
  Data from         Prediction         Observe        End
  this period       Date               churn here

  The GAP prevents using features that are too close to the
  churn event (which would be leakage). Example: a feature
  "number of support tickets in last 3 days" computed 1 day
  before cancellation is almost a label leak.
```

**Step 3: Features**

```
CHURN PREDICTION FEATURES
─────────────────────────

USAGE FEATURES
  • Logins per week (current, avg last 3 months, trend)
  • Features used (breadth of product usage)
  • Session duration (average, trend)
  • Days since last login
  • Usage intensity change: (usage_last_7d / usage_prev_7d)

ENGAGEMENT FEATURES
  • Email open rate
  • Push notification click rate
  • Support ticket count (last 30/90 days)
  • NPS (Net Promoter Score) if available
  • Feature adoption rate (new features used)

TRANSACTIONAL FEATURES
  • Payment plan (monthly vs. annual — monthly churns more)
  • Payment failures in last 90 days
  • Upgrade/downgrade history
  • Discount usage
  • Days until subscription renewal

DEMOGRAPHIC FEATURES
  • Account age (tenure)
  • Company size (B2B)
  • Industry
  • Geography

DERIVED / TREND FEATURES  ← These are the MOST important!
  • Usage trend: slope of weekly usage over last 8 weeks
  • Engagement change: (engagement_last_30d - engagement_prev_30d)
  • Login frequency change: (logins_week / avg_logins_week_90d)
  • Any downgrade in last 30 days (binary)
  
  Trend features capture CHANGES in behavior, which are
  the strongest predictors of churn.
```

**Step 4: Model & Evaluation**

```
MODELING STRATEGY
─────────────────

BASELINE: Rule-based
  • IF days_since_login > 14 AND usage_trend < -0.5 → high risk
  • Simple but captures obvious cases

MODEL v1: LightGBM (start here)
  • Handles mixed feature types
  • Built-in feature importance
  • Fast training and serving

EVALUATION:
  • Primary: Precision-Recall AUC (churn is often imbalanced: 5-15%)
  • Business metric: 
    Value_saved = Σ (correctly predicted churners × intervention_success_rate × CLV)
    Cost = Σ (false positives × intervention_cost)
    ROI = (Value_saved - Cost) / Cost

IMPORTANT: Churn prediction is meaningless without ACTION.
  The model is only valuable if the business can:
  1. Identify high-risk customers (model's job)
  2. Intervene effectively (business's job)
     → Personalized offers, proactive support, feature education
  3. Measure intervention effectiveness (A/B test)
```

**Step 5: Serving & Action**

```
CHURN PREDICTION PIPELINE (BATCH)
─────────────────────────────────

Daily/Weekly batch job:
  1. Extract features for all active customers from feature store
  2. Run model → churn probability for each customer
  3. Segment customers:
  
  ┌──────────────────────────────────────────────────────────┐
  │  Segment      │ Churn Prob │ Count  │ Action              │
  │───────────────│───────────│───────│─────────────────────│
  │  Critical     │  > 0.8    │  500   │ Personal call from  │
  │               │           │        │ account manager     │
  │  High Risk    │ 0.5-0.8   │  2000  │ Targeted email +    │
  │               │           │        │ 20% discount offer  │
  │  Medium Risk  │ 0.3-0.5   │  5000  │ Re-engagement email │
  │               │           │        │ + feature highlights│
  │  Low Risk     │  < 0.3    │ 42500  │ Normal lifecycle    │
  │               │           │        │ marketing           │
  └──────────────────────────────────────────────────────────┘

  4. Push segments to CRM / marketing automation tool
  5. Track intervention outcomes (did they churn after intervention?)
  6. Feed back into model as training data
```

---

### 17.2.4 Design a Search Ranking System

**Step 1: Clarify Requirements**

```
Questions:
• What type of search? (Web search, e-commerce product search, internal docs?)
• Scale: Queries per second? Number of documents/products?
• Latency: < 200ms end-to-end?
• Do we have click logs / engagement data for training?
• Is this text-only or multi-modal (text + images)?
```

**Step 2: Architecture (Multi-stage Ranking)**

```
SEARCH RANKING ARCHITECTURE
────────────────────────────

User types: "wireless headphones bluetooth noise cancelling"
         │
         ▼
┌──────────────────────────────────────────────────┐
│              QUERY UNDERSTANDING                  │
│  • Query parsing: extract key terms               │
│  • Spell correction: "headphnes" → "headphones"   │
│  • Query expansion: add synonyms                  │
│  • Intent classification: product search (not FAQ) │
│  • Category prediction: Electronics > Headphones   │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────┐
│           RETRIEVAL / CANDIDATE GENERATION        │
│  (From millions of products → ~1000 candidates)   │
│                                                    │
│  Method 1: Inverted Index (BM25 / Elasticsearch)  │
│    • Term-frequency based matching                 │
│    • Very fast, handles billions of documents      │
│    • Weakness: lexical matching only               │
│      ("wireless earbuds" won't match "bluetooth    │
│       headphones" even though semantically similar) │
│                                                    │
│  Method 2: Semantic Search (Dense Retrieval)       │
│    • Encode query + documents as dense vectors     │
│    • Use bi-encoder (e.g., Sentence-BERT)          │
│    • ANN search (FAISS) for nearest neighbors      │
│    • Captures semantic similarity                  │
│    • "wireless earbuds" ≈ "bluetooth headphones"   │
│                                                    │
│  → Combine both: hybrid retrieval                  │
│    Candidates = BM25_results ∪ Semantic_results    │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────┐
│             RANKING (Stage 2)                     │
│  (From ~1000 candidates → ranked top 100)         │
│                                                    │
│  Features for each (query, document) pair:        │
│                                                    │
│  QUERY-DOCUMENT FEATURES:                         │
│  • BM25 score                                     │
│  • Semantic similarity (cosine of embeddings)     │
│  • Title match score                              │
│  • Category match (query predicted category       │
│    matches product category?)                     │
│                                                    │
│  DOCUMENT FEATURES:                               │
│  • Product rating, number of reviews              │
│  • Sales velocity (units sold/day)                │
│  • Product age, price competitiveness             │
│  • Image quality score                            │
│                                                    │
│  USER FEATURES (personalization):                 │
│  • Purchase history, brand preferences            │
│  • Price sensitivity, category affinity           │
│  • Click history on similar queries               │
│                                                    │
│  MODEL: LambdaMART (LightGBM with ranking loss)  │
│  → Optimizes NDCG directly                        │
│  → Learns pairwise preferences from click data    │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────┐
│           RE-RANKING & BUSINESS RULES             │
│  • Diversify results (not all same brand)         │
│  • Boost sponsored/promoted products              │
│  • Apply content policies                         │
│  • Freshness boost for new products               │
│  → Final top 20 results to display                │
└──────────────────────────────────────────────────┘
```

**Step 3: Learning to Rank**

```
LEARNING TO RANK APPROACHES
────────────────────────────

1. POINTWISE
   • Treat as regression: predict relevance score for each (query, doc)
   • Loss: MSE between predicted and true relevance
   • Simple but ignores relative ordering

2. PAIRWISE (Most commonly used)
   • For each query, consider pairs of documents (A, B)
   • Learn: "A should be ranked higher than B"
   • Loss: How many pairs are wrongly ordered?
   • Examples: RankNet, LambdaRank, LambdaMART

3. LISTWISE
   • Optimize the entire ranked list at once
   • Directly optimizes ranking metrics (NDCG)
   • Examples: ListNet, AdaRank

TRAINING DATA FROM CLICK LOGS:
  Query: "bluetooth headphones"
  Results shown: [A, B, C, D, E]
  User clicked: B, D
  
  Implicit labels (click-through data):
    B > A (B was clicked, A was not — B is probably more relevant)
    D > C (D was clicked, C was not)
    
  Bias correction needed:
    Position bias: Users click higher-ranked results more often
    → Item at position 1 gets more clicks regardless of relevance
    → Use position as a feature, or use unbiased LTR techniques
```

---

### 17.2.5 Design a Real-Time Spam Classifier

**Step 1: Clarify Requirements**

```
Questions:
• Platform: Email, social media comments, SMS, reviews?
• Scale: Messages per second? (e.g., 10K/sec for email)
• Latency: Must classify before delivery? (< 50ms?)
• False positive cost: Legitimate email goes to spam → user misses it
• False negative cost: Spam reaches inbox → annoying but less critical
• Adversarial: Spammers actively try to evade detection
```

**Step 2: Feature Engineering**

```
SPAM CLASSIFICATION FEATURES
─────────────────────────────

TEXT FEATURES
  • TF-IDF vectors (top 10K terms)
  • N-grams (bigrams, trigrams)
  • Character-level features (unusual character patterns)
  • Spam keyword density ("free", "winner", "urgent", "click here")
  • Capitalization ratio (ALL CAPS percentage)
  • Exclamation/question mark count
  • URL count and URL analysis (shorteners, suspicious domains)
  • Email subject analysis

SENDER FEATURES
  • Sender reputation score (historical spam rate)
  • Sender domain age
  • SPF/DKIM/DMARC authentication results
  • Sender's historical complaint rate
  • Is sender in user's contacts? (strong anti-spam signal!)
  • Account age
  • Number of recipients (mass-send detection)

BEHAVIORAL FEATURES
  • Sending rate (messages per hour from this sender)
  • Recipient overlap (same message to many different users?)
  • Bounce rate (sending to invalid addresses → spam signal)
  • Time of send (spam often sent at unusual hours)

CONTENT STRUCTURE FEATURES
  • HTML-to-text ratio (spam often heavy on HTML)
  • Image-to-text ratio (image spam to evade text filters)
  • Attachment analysis (type, size, count)
  • Link-to-text ratio
```

**Step 3: Model Architecture**

```
MULTI-LAYER SPAM DEFENSE
─────────────────────────

Layer 1: RULE-BASED FILTERS (< 1ms)
  ├── Blocklists (known spam IPs, domains)
  ├── Rate limiting (> 100 msgs/min from same sender → block)
  ├── Authentication checks (SPF/DKIM fail → flag)
  └── Obvious patterns (no subject, 1000+ recipients)
  → Catches: ~60% of spam, near-zero false positives

Layer 2: ML CLASSIFIER (< 20ms)
  ├── Model: LightGBM on engineered features
  ├── Trained on millions of labeled messages
  ├── Outputs probability P(spam)
  ├── High confidence (> 0.95) → auto-block
  ├── Medium confidence (0.5 - 0.95) → send to spam folder
  └── Low confidence (< 0.5) → deliver to inbox
  → Catches: ~35% more spam

Layer 3: USER FEEDBACK LOOP
  ├── "Report spam" button → feeds back to training data
  ├── "Not spam" button → corrects false positives
  └── Personalized per-user model over time
  → Continuously improves

ADVERSARIAL ROBUSTNESS:
  • Spammers evolve tactics → model must be retrained frequently
  • Use character-level features (robust to obfuscation:
    "FR33 V1AGRA" → detected by character-level model)
  • Monitor for sudden changes in spam patterns
  • Ensemble methods (harder to fool all models simultaneously)
```

---

## 17.3 MLOps Concepts

> 📝 **MLOps = DevOps for Machine Learning.** It applies software engineering best practices (CI/CD, testing, monitoring, automation) to the ML lifecycle. Without MLOps, deploying and maintaining ML models in production is a nightmare.

### 17.3.1 Model Versioning & Experiment Tracking

**Why version everything:**

```
WHAT TO VERSION IN ML
─────────────────────

In traditional software, you version CODE.
In ML, you must version EVERYTHING:

  ┌──────────────────────────────────────────────┐
  │  1. CODE VERSION (Git)                        │
  │     • Training scripts                        │
  │     • Feature engineering code                 │
  │     • Serving code                            │
  │     • Tests                                    │
  │                                                │
  │  2. DATA VERSION                               │
  │     • Training data snapshot (DVC, Delta Lake) │
  │     • Validation data snapshot                 │
  │     • Feature schema version                   │
  │                                                │
  │  3. MODEL VERSION (Model Registry)            │
  │     • Serialized model file                    │
  │     • Hyperparameters used                     │
  │     • Preprocessing pipeline                   │
  │     • Dependencies (Python packages)           │
  │                                                │
  │  4. ENVIRONMENT VERSION (Docker)              │
  │     • OS, Python version                       │
  │     • Package versions (requirements.txt)      │
  │     • System libraries                         │
  │                                                │
  │  5. CONFIGURATION VERSION                      │
  │     • Hyperparameter configs                   │
  │     • Feature configs                          │
  │     • Serving configs                          │
  └──────────────────────────────────────────────┘

WHY: If the model's performance degrades, you need to reproduce
exactly what was deployed before. Without versioning, debugging
is impossible.
```

**Data Versioning Tools:**

| Tool | Approach | Key Feature |
|------|---------|-------------|
| **DVC (Data Version Control)** | Git-like for data | Tracks large files, stores in S3/GCS, integrates with Git |
| **Delta Lake** | Versioned data lake | ACID transactions, time travel, schema enforcement |
| **LakeFS** | Git-like branching for data | Branch/merge/commit data like code |
| **Pachyderm** | Data-aware pipelines | Automatic data versioning and lineage |

**Example with DVC:**

```bash
# Initialize DVC
dvc init

# Track a large data file
dvc add data/training_data.parquet
# Creates data/training_data.parquet.dvc (pointer file)
# Actual data stored in remote (S3, GCS, etc.)

# Push data to remote storage
dvc remote add -d myremote s3://my-bucket/dvc-data
dvc push

# Commit pointer file to Git
git add data/training_data.parquet.dvc .gitignore
git commit -m "Add training data v1"

# Later, when data changes:
dvc add data/training_data.parquet  # Track new version
git add data/training_data.parquet.dvc
git commit -m "Update training data v2"

# Time travel: go back to previous data version
git checkout v1.0
dvc checkout  # Restores data from that Git commit
```

---

### 17.3.2 CI/CD for ML Pipelines

**Traditional CI/CD vs. ML CI/CD:**

```
TRADITIONAL SOFTWARE CI/CD           ML CI/CD (ML + Data + Model)
───────────────────────────           ────────────────────────────

Code change → Build → Test →         Code/Data change →
  Deploy                               Validate Data →
                                        Build Features →
Only code changes trigger pipeline      Train Model →
Tests: unit tests, integration tests    Evaluate Model →
Artifacts: compiled binaries            Compare to Champion →
                                        Deploy (if better) →
                                        Monitor

ML ADDS COMPLEXITY:
  • Data can change even if code doesn't → pipeline must re-run
  • "Tests" include model performance tests
  • Deployment requires model validation gates
  • Rollback is harder (data may have changed)
```

**ML CI/CD Pipeline:**

```
ML CI/CD PIPELINE
─────────────────

┌────────────────────────────────────────────────────────────────────┐
│                                                                    │
│  TRIGGER: Code push OR Data change OR Scheduled (weekly)           │
│                                                                    │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  CI: CONTINUOUS INTEGRATION                                  │  │
│  │                                                              │  │
│  │  1. Code Quality                                             │  │
│  │     • Linting (flake8, black)                                │  │
│  │     • Type checking (mypy)                                   │  │
│  │     • Unit tests for feature engineering functions           │  │
│  │     • Unit tests for data preprocessing                     │  │
│  │                                                              │  │
│  │  2. Data Validation                                          │  │
│  │     • Schema validation (Great Expectations)                 │  │
│  │     • Data quality checks                                    │  │
│  │     • Data drift checks vs. baseline                         │  │
│  │                                                              │  │
│  │  3. Model Training                                           │  │
│  │     • Train model on validated data                          │  │
│  │     • Log experiment (MLflow)                                │  │
│  │                                                              │  │
│  │  4. Model Validation                                         │  │
│  │     • Performance on test set > minimum threshold?           │  │
│  │     • Performance vs. current production model?              │  │
│  │     • Slice-based evaluation passes?                         │  │
│  │     • Fairness metrics within bounds?                        │  │
│  │     • Inference latency within budget?                       │  │
│  │     • Model size within limit?                               │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                    │
│  IF ALL CHECKS PASS:                                               │
│                                                                    │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  CD: CONTINUOUS DEPLOYMENT                                   │  │
│  │                                                              │  │
│  │  1. Register model in Model Registry (stage: Staging)        │  │
│  │  2. Deploy to staging environment                            │  │
│  │  3. Run integration tests on staging                         │  │
│  │  4. Shadow deployment (parallel with production)             │  │
│  │  5. A/B test (if shadow results look good)                   │  │
│  │  6. Gradual rollout (10% → 50% → 100%)                     │  │
│  │  7. Promote to production in Model Registry                  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

**ML-Specific Tests (Beyond Traditional Unit Tests):**

| Test Type | What It Checks | Example |
|-----------|---------------|---------|
| **Data Schema Test** | Data matches expected schema | "Column 'age' should be int, not string" |
| **Data Distribution Test** | Feature distributions are stable | "Mean income within [40K, 80K]" |
| **Model Performance Test** | Model meets minimum quality | "AUC > 0.85 on test set" |
| **Champion-Challenger Test** | New model beats current one | "New AUC > production AUC - 0.01" |
| **Inference Speed Test** | Model is fast enough | "p99 latency < 50ms" |
| **Model Size Test** | Model fits in deployment | "Model size < 500MB" |
| **Bias/Fairness Test** | Model is fair across groups | "TPR difference across groups < 5%" |
| **Invariance Test** | Robust to irrelevant changes | "Changing gender shouldn't change prediction (if not relevant)" |
| **Directional Test** | Sensitive to relevant changes | "Increasing income should increase approval probability" |

```python
# Example: Model performance test in CI
def test_model_performance():
    model = train_model(X_train, y_train)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, model.predict(X_test))
    
    # Minimum performance thresholds
    assert auc >= 0.85, f"AUC {auc:.4f} below minimum threshold 0.85"
    assert f1 >= 0.75, f"F1 {f1:.4f} below minimum threshold 0.75"

def test_model_fairness():
    model = load_model("model.pkl")
    
    for group in ['male', 'female']:
        mask = X_test['gender'] == group
        tpr = recall_score(y_test[mask], model.predict(X_test[mask]))
        
    tpr_male = recall_score(y_test[X_test['gender']=='male'], 
                            model.predict(X_test[X_test['gender']=='male']))
    tpr_female = recall_score(y_test[X_test['gender']=='female'],
                              model.predict(X_test[X_test['gender']=='female']))
    
    assert abs(tpr_male - tpr_female) < 0.05, \
        f"TPR gap ({abs(tpr_male - tpr_female):.4f}) exceeds fairness threshold"

def test_inference_latency():
    model = load_model("model.pkl")
    
    latencies = []
    for _ in range(1000):
        start = time.time()
        model.predict(sample_input)
        latencies.append(time.time() - start)
    
    p99 = np.percentile(latencies, 99)
    assert p99 < 0.050, f"p99 latency {p99:.3f}s exceeds 50ms budget"
```

**Pipeline Orchestration Tools:**

| Tool | Type | Best For |
|------|------|---------|
| **Apache Airflow** | Open-source | General workflow orchestration |
| **Kubeflow Pipelines** | Open-source (K8s) | ML-specific, Kubernetes-native |
| **Prefect** | Open-source + managed | Modern alternative to Airflow |
| **Dagster** | Open-source | Data-aware orchestration |
| **Vertex AI Pipelines** | GCP managed | Google Cloud ML pipelines |
| **SageMaker Pipelines** | AWS managed | AWS ML pipelines |
| **Metaflow** | Open-source (Netflix) | Data science focused, easy to use |
| **ZenML** | Open-source | MLOps framework, integrates with many tools |

---

### 17.3.3 Model Monitoring in Production — Deep Dive

#### Data Drift Detection

```
DATA DRIFT MONITORING STRATEGY
───────────────────────────────

Frequency: Check DAILY for critical features, WEEKLY for all features

For EACH feature:
  1. Compare current distribution vs. reference (training) distribution
  2. Compute drift metric (PSI, KS statistic, JSD)
  3. Apply threshold → alert if exceeded

AUTOMATED DRIFT REPORT:
┌──────────────────────────────────────────────────────────┐
│  Daily Drift Report — Fraud Detection Model (2024-06-15) │
│──────────────────────────────────────────────────────────│
│  Feature           │ PSI   │ Status │ Trend              │
│────────────────────│──────│───────│───────────────────│
│  transaction_amount│ 0.03  │ ✅ OK  │ Stable              │
│  user_age          │ 0.08  │ ✅ OK  │ Slight shift (+)    │
│  merchant_category │ 0.12  │ ⚠️ WARN│ New category seen!  │
│  velocity_1h       │ 0.31  │ 🚨 ALERT│ Major shift!       │
│  device_type       │ 0.05  │ ✅ OK  │ Stable              │
│──────────────────────────────────────────────────────────│
│  ACTIONS NEEDED:                                         │
│  1. Investigate velocity_1h drift (possible bot attack?)│
│  2. Add new merchant category to feature encoding       │
│  3. Consider retraining if drift persists 3+ days       │
└──────────────────────────────────────────────────────────┘
```

#### Concept Drift Detection

```
CONCEPT DRIFT — THE HARDEST DRIFT TO DETECT
────────────────────────────────────────────

Problem: The relationship between X and Y changes, but you often
don't have ground truth labels in real-time.

Example: A fraud detection model trained in 2023.
  In 2023: Unusual purchase location → strong fraud signal
  In 2024: Remote work culture → people buy from many locations
  → The same feature now means something different!
  → Model's performance degrades, but feature distributions
     might look fine (no data drift!)

DETECTION STRATEGIES:

1. DELAYED GROUND TRUTH
   • Wait for labels (chargebacks, customer complaints)
   • Monitor actual model performance weekly/monthly
   • Issue: Delay can be 30-90 days

2. PROXY METRICS
   • Monitor business metrics in real-time
   • Sudden drop in CTR, conversion, revenue?
   • Proxy for model performance

3. DRIFT DETECTION ALGORITHMS (when labels stream in)
   • ADWIN (Adaptive Windowing)
     - Maintains a sliding window of errors
     - Detects change points where error distribution shifts
   • DDM (Drift Detection Method)
     - Monitors error rate with confidence bounds
     - Alerts when error rate exceeds bounds
   • Page-Hinkley Test
     - Sequential analysis method
     - Detects changes in the mean of a signal

4. PERFORMANCE ESTIMATION WITHOUT LABELS
   • NannyML (open-source tool)
   • Uses the Confidence-Based Performance Estimation (CBPE)
   • Estimates performance from prediction probabilities alone
   • Can alert you before ground truth arrives
```

#### Feature Drift Detection

```
FEATURE DRIFT = Data Drift applied to engineered features
──────────────────────────────────────────────────────────

Why it's separate: Raw data might not drift, but derived features can.

Example:
  Raw features: purchase amounts (no drift)
  Derived feature: purchase_amount_zscore 
    = (amount - rolling_30d_mean) / rolling_30d_std
  
  If the rolling window changes (e.g., due to a data pipeline bug
  that uses 7 days instead of 30 days), the derived feature drifts
  even though raw data is fine.

MONITORING STRATEGY:
  1. Monitor BOTH raw features AND engineered features
  2. Track feature computation pipeline health
  3. Alert on feature staleness (feature not updated for > X hours)
  4. Compare feature distributions at training vs. serving (train-serve skew)
```

---

### 17.3.4 Deployment Strategies — Deep Dive

```
DEPLOYMENT STRATEGIES COMPARISON
─────────────────────────────────

1. SHADOW DEPLOYMENT (Dark Launch)
   ┌─────────────────────────────────────────────┐
   │  Request → Production Model (serves user)   │
   │          → Shadow Model (logs predictions   │
   │            but does NOT serve user)          │
   │                                              │
   │  Compare predictions side-by-side            │
   │  No risk: shadow model doesn't affect users  │
   │                                              │
   │  Use when: Testing a new model before going  │
   │  live. You want to verify performance on     │
   │  real traffic without any risk.              │
   └─────────────────────────────────────────────┘

2. CANARY DEPLOYMENT
   ┌─────────────────────────────────────────────┐
   │  Request → 95% to Production Model          │
   │          → 5% to New Model (canary)          │
   │                                              │
   │  Monitor canary closely:                     │
   │  • Latency OK?                               │
   │  • Error rate OK?                            │
   │  • Business metrics OK?                      │
   │                                              │
   │  Gradually increase: 5% → 10% → 25% → 100% │
   │                                              │
   │  Rollback immediately if canary has issues   │
   │                                              │
   │  Use when: You want real user exposure with  │
   │  minimal risk. Good for catching issues      │
   │  that shadow deployment can't find           │
   │  (e.g., performance under load).             │
   └─────────────────────────────────────────────┘

3. BLUE-GREEN DEPLOYMENT
   ┌─────────────────────────────────────────────┐
   │  Two identical environments:                 │
   │  BLUE (current) ← all traffic               │
   │  GREEN (new) ← no traffic (ready to go)     │
   │                                              │
   │  When ready: Switch ALL traffic to GREEN     │
   │  BLUE stays running as instant rollback      │
   │                                              │
   │  Advantage: Instant rollback, no gradual     │
   │             transition complexity            │
   │  Disadvantage: No gradual validation,        │
   │               2x infrastructure cost         │
   │                                              │
   │  Use when: You need instant switchover       │
   │  and instant rollback capability.            │
   └─────────────────────────────────────────────┘

4. A/B TEST DEPLOYMENT
   ┌─────────────────────────────────────────────┐
   │  Request → 50% to Model A (control)          │
   │          → 50% to Model B (treatment)        │
   │                                              │
   │  Run for predetermined duration              │
   │  Statistical test: Is B significantly better?│
   │  If yes → promote B to 100%                  │
   │                                              │
   │  Use when: You want statistically rigorous   │
   │  comparison of two models.                   │
   └─────────────────────────────────────────────┘
```

**Typical deployment progression:**

```
SAFE MODEL DEPLOYMENT SEQUENCE
───────────────────────────────

Step 1: Shadow deployment (1-2 weeks)
  → Verify: predictions are reasonable, no errors, latency OK
  
Step 2: Canary deployment (1 week)
  → 5% of traffic to new model
  → Verify: real-world performance, no degradation

Step 3: A/B test (2-4 weeks)
  → 50/50 split
  → Verify: statistically significant improvement

Step 4: Full rollout (gradual)
  → 50% → 75% → 100%
  → Monitor intensively for 1 week after full rollout

Step 5: Archive old model
  → Keep for rollback (at least 30 days)
```

---

### 17.3.5 Model Retraining Strategies

```
RETRAINING STRATEGIES
─────────────────────

1. SCHEDULED RETRAINING
   • Retrain on a fixed schedule (daily, weekly, monthly)
   • Simple to implement
   • May retrain unnecessarily (wasted compute)
   • May not retrain soon enough (drift between schedules)
   
   Best for: Stable domains with predictable data patterns
   Example: Weekly retraining for a recommendation system

2. TRIGGERED RETRAINING
   • Retrain when a trigger condition is met:
     - Data drift detected (PSI > threshold)
     - Model performance drops below threshold
     - Significant new data volume available
   
   Best for: Dynamic domains where drift is unpredictable
   Example: Retrain fraud model when new attack patterns emerge

3. ONLINE LEARNING (Continuous Update)
   • Update model incrementally with each new data point
   • No periodic retraining needed
   • Model always reflects latest data
   
   Best for: Rapidly changing environments, streaming data
   Example: News article recommendation, ad click prediction
   
   Challenges:
     - Stability (catastrophic forgetting)
     - Concept drift can corrupt model silently
     - Harder to reproduce and debug
     - Need careful learning rate management

4. HYBRID APPROACH (Most Common in Practice)
   • Scheduled retraining as baseline (e.g., weekly)
   • Triggered retraining for urgent situations
   • Online updates for fast-changing features
```

**Retraining Data Window:**

```
HOW MUCH HISTORICAL DATA TO USE FOR RETRAINING?
─────────────────────────────────────────────────

Option 1: ALL HISTORICAL DATA
  • More data → potentially better model
  • But old data may no longer be relevant
  • Training time grows linearly
  • Risk: Old patterns override new patterns

Option 2: SLIDING WINDOW (e.g., last 90 days)
  • Model reflects recent behavior
  • Training time stays constant
  • May lose rare but important patterns (e.g., annual events)

Option 3: WEIGHTED (Decay older data)
  • All data included but recent data weighted more
  • Best of both worlds
  • Example: Exponential decay with half-life of 60 days

Option 4: STRATIFIED WINDOW
  • Last 90 days of normal data
  • + All historical rare events (e.g., all past fraud cases)
  • Ensures rare patterns aren't lost

  BEST PRACTICE: Use a sliding window (e.g., 90-180 days)
  with oversampling of rare events from all history.
```

---

### 17.3.6 ML Infrastructure Summary

```
ML INFRASTRUCTURE LANDSCAPE
────────────────────────────

┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  STORAGE           │  COMPUTE           │  ORCHESTRATION       │
│  • S3 / GCS        │  • GPUs (A100)     │  • Airflow           │
│  • Delta Lake      │  • Spot instances  │  • Kubeflow          │
│  • Feature Store   │  • Kubernetes      │  • Prefect           │
│                    │  • Spark           │  • Dagster           │
│                                                                 │
│  EXPERIMENT        │  MODEL SERVING     │  MONITORING          │
│  TRACKING          │  • TF Serving      │  • Evidently         │
│  • MLflow          │  • Triton          │  • WhyLabs           │
│  • W&B             │  • Seldon          │  • Prometheus        │
│  • Neptune         │  • BentoML        │  • Grafana           │
│                    │  • SageMaker EP   │  • Arize             │
│                                                                 │
│  DATA QUALITY      │  CI/CD             │  DATA VERSIONING     │
│  • Great Expect.   │  • GitHub Actions  │  • DVC               │
│  • TFDV            │  • Jenkins         │  • Delta Lake        │
│  • Deequ           │  • GitLab CI       │  • LakeFS            │
│                                                                 │
│  END-TO-END PLATFORMS                                           │
│  • AWS SageMaker                                                │
│  • Google Vertex AI                                             │
│  • Azure ML                                                     │
│  • Databricks                                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 17.4 Complete Interview Checklist

```
ML SYSTEM DESIGN INTERVIEW — EVALUATION CRITERIA
──────────────────────────────────────────────────

What interviewers are looking for:

✅ PROBLEM FORMULATION
   • Can you translate a vague business problem into a precise ML task?
   • Do you define the right target variable?
   • Do you consider edge cases?

✅ DATA AWARENESS
   • Do you think about what data is available vs. what you need?
   • Do you address data quality, labeling, and class imbalance?
   • Do you think about train-serve skew?

✅ FEATURE ENGINEERING
   • Can you generate creative, domain-relevant features?
   • Do you consider feature computation cost?
   • Do you think about feature freshness (online vs. offline)?

✅ MODEL SELECTION
   • Do you start simple (logistic regression / rule-based baseline)?
   • Can you justify why a more complex model is needed?
   • Do you consider inference latency and model size?

✅ EVALUATION RIGOR
   • Do you choose the right metrics for the problem?
   • Do you think about slice-based evaluation?
   • Do you consider fairness?

✅ SYSTEM THINKING
   • Do you design for scale (millions of users)?
   • Do you think about latency budgets?
   • Do you consider failure modes and fallbacks?

✅ PRODUCTION READINESS
   • Do you mention monitoring and drift detection?
   • Do you plan for A/B testing?
   • Do you think about retraining strategy?
   • Do you consider rollback plans?

❌ COMMON MISTAKES
   • Jumping to "I'd use a neural network" without justification
   • Ignoring data quality and preprocessing
   • Not defining the target variable precisely
   • Forgetting about serving latency
   • Not mentioning monitoring or feedback loops
   • Over-engineering the first version (start simple!)
```

---

## 17.5 Interview Questions

1. **Walk me through a complete ML pipeline** from data to deployment. What are the key stages?
2. **What is a feature store?** Why is it important? What problems does it solve?
3. **What is train-serve skew?** How do you prevent it?
4. **How would you design a fraud detection system?** Walk through all stages.
5. **What deployment strategies exist for ML models?** When would you use each?
6. **What is the difference between data drift and concept drift?** How do you detect each?
7. **How do you A/B test an ML model?** What are common pitfalls?
8. **What is PSI (Population Stability Index)?** How is it calculated and used?
9. **How would you handle model retraining?** What strategies exist?
10. **What is MLOps?** Why is it necessary? What tools would you use?
11. **Design a recommendation system** for an e-commerce platform. Walk through the architecture.
12. **How would you evaluate a model before deploying it?** What is slice-based evaluation?
13. **What is shadow deployment vs. canary deployment?** When would you use each?
14. **How do you version ML models, data, and experiments?** What tools would you use?
15. **Design a search ranking system.** Explain the multi-stage ranking approach.

---

*← Previous: Module 16 — Model Interpretability & Explainability | This is the final module of Classical Machine Learning! →*

> 🎉 **Congratulations!** You've completed the entire Classical Machine Learning syllabus. You now have a comprehensive, interview-ready understanding of ML — from mathematical foundations to production systems. Go ace those interviews!
