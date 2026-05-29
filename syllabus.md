# Complete Syllabus: Time Series Analysis & Forecasting

## What is Time Series Data and Time Series Analysis?
- Definition & Core Concepts
- Time Series vs. Cross-Sectional vs. Panel Data
- Real-Life Examples & Applications
- Key Characteristics of Time Series Data
  - Trend, Seasonality, Cycles, and Irregular/Noise components
  - Frequency (Daily, Weekly, Monthly, etc.)
- Goals of Time Series Analysis (Description, Explanation, Forecasting, Control)

## Time Series Decomposition
- Components of Decomposition:
  - Trend-Cycle ($T_t$)
  - Seasonal ($S_t$)
  - Remainder/Residuals ($I_t$)
- Classical Decomposition Models:
  - Additive Decomposition ($Y_t = T_t + S_t + I_t$)
  - Multiplicative Decomposition ($Y_t = T_t \times S_t \times I_t$)
- Strengths and Limitations of Classical Decomposition

## STL Decomposition (Seasonal and Trend Decomposition using LOESS)
- What is LOESS (Locally Estimated Scatterplot Smoothing)?
- How does STL differ from classical decomposition?
  - Handling changing seasonality over time
  - Robustness to outliers and anomalous data points
- Choosing the right decomposition method for your dataset

## Stationarity
- Why do we need stationarity? (Mathematical foundations of forecasting)
- Types of Stationarity:
  - Strict Stationarity
  - Weak Stationarity (Covariance Stationarity: constant mean, constant variance, autocovariance depends only on lag)
- Testing for Stationarity (Unit Root Tests):
  - Augmented Dickey-Fuller (ADF) Test
  - Kwiatkowski–Phillips–Schmidt–Shin (KPSS) Test
  - Phillips-Perron (PP) Test *[Added]*
- Making a Time Series Stationary:
  - Differencing:
    - First-order Differencing
    - Second-order Differencing
    - Seasonal Differencing *[Added]*
  - Mathematical Transformations:
    - Logarithmic Transform
    - Power Transform
    - Box-Cox & Yeo-Johnson Transformations
  - De-trending Methods:
    - Linear/Polynomial Regression Detrending
    - Moving Average Subtraction
- Seasonal Adjustment (Deseasonalization)
- Choosing the right stabilization methods

## White Noise and Random Walk
- White Noise (The baseline of unpredictability):
  - Definition & Mathematical Properties
  - Residual Analysis (Testing if residuals are white noise)
- Random Walk (The non-stationary limit):
  - Random Walk without Drift ($Y_t = Y_{t-1} + \epsilon_t$)
  - Random Walk with Drift ($Y_t = c + Y_{t-1} + \epsilon_t$)
  - Key Characteristics & Difference from Stationary Processes
- Identifying White Noise and Random Walk

## Time Series Forecasting Models (Classical & Statistical)
- Autoregressive (AR) Models — $AR(p)$
- Moving Average (MA) Models — $MA(q)$
- Autoregressive Moving Average (ARMA) Models — $ARMA(p, q)$
- Autoregressive Integrated Moving Average (ARIMA) Models — $ARIMA(p, d, q)$
- Seasonal ARIMA (SARIMA) Models — $SARIMA(p, d, q)(P, D, Q)_m$
- SARIMAX / ARIMAX (ARIMA with Exogenous Regressors) *[Added]*
- Vector AutoRegressive (VAR) Models (Multivariate Forecasting)
- Vector Moving Average (VMA) Models
- Vector AutoRegressive Moving Average (VARMA) Models
- Vector AutoRegressive Integrated Moving Average (VARIMA) Models
- VARMAX (VARMA with Exogenous Regressors) *[Added]*
- Volatility Modeling (Financial Time Series) *[Added Section]*:
  - Autoregressive Conditional Heteroskedasticity (ARCH)
  - Generalized Autoregressive Conditional Heteroskedasticity (GARCH)

## Smoothing Methods
- Importance of Smoothing (Noise Reduction vs. Lag Tradeoff)
- Moving Average Smoothing:
  - Simple Moving Average (SMA)
  - Weighted Moving Average (WMA)
  - Exponential Moving Average (EMA)
- Exponential Smoothing (ES) State Space Models:
  - Parameter Selection (Alpha $\alpha$, Beta $\beta$, Gamma $\gamma$)
  - Simple Exponential Smoothing (SES) (Level only)
  - Double Exponential Smoothing / Holt's Linear (Level + Trend)
  - Triple Exponential Smoothing / Holt-Winters Method (Level + Trend + Seasonality: Additive & Multiplicative)
- Difference between EMA and Exponential Smoothing

## Granger Causality Test
- Understanding Causality vs. Correlation in Time Series
- Mathematical Formulation & Assumptions
- Implementation in Multi-variable Systems (e.g., VAR Models)

## Autocorrelation and Partial Autocorrelation Function
- Autocorrelation Function (ACF)
- Partial Autocorrelation Function (PACF)
- Key differences and geometric interpretation of ACF and PACF
- Determining Model Orders ($p$, $d$, $q$, $m$) using ACF/PACF plots
- Statistical Tests for Autocorrelation:
  - Ljung-Box Test *[Added]*
  - Durbin-Watson Statistic *[Added]*

## Model Evaluation & Validation *[Expanded Section]*
- Evaluation Metrics:
  - Mean Absolute Error (MAE)
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - Mean Absolute Percentage Error (MAPE)
  - Symmetric Mean Absolute Percentage Error (sMAPE) *[Added]*
  - Mean Absolute Scaled Error (MASE) (Crucial for comparing across series) *[Added]*
  - Information Criteria: Akaike (AIC), corrected AIC (AICc), and Bayesian (BIC)
- Validation Strategies (Preventing Data Leakage) *[Added]*:
  - Rolling Window / Walk-Forward Validation
  - Expanding Window Validation
  - Train-Test Split considerations in sequential data

## Data Preprocessing & Feature Engineering
- Handling Missing Values in Time Series:
  - Forward Fill / Backward Fill
  - Linear, Spline, and Polynomial Interpolation *[Added]*
  - Seasonal Imputation *[Added]*
- Handling Outliers & Anomalies (Detection and Treatment)
- Resampling & Aggregation (Upsampling/Interpolation vs. Downsampling/Downaveraging)
- Feature Engineering for Machine Learning Models *[Added]*:
  - Lag Features (t-1, t-2, etc.)
  - Rolling Window Statistics (Mean, Std, Min, Max over windows)
  - Expanding Window Statistics
  - Date-Time Features (Day of week, Month, Quarter, Holiday flags)
  - Fourier Terms for complex/multiple seasonalities

## Machine Learning & Deep Learning for Time Series *[Completely New Section]*
- **Machine Learning Approaches**:
  - Formulating Time Series Forecasting as a Supervised Tabular Regression Task
  - Tree-Based Ensemble Models (Random Forest, XGBoost, LightGBM, CatBoost)
- **Modern Forecasting Frameworks**:
  - Meta's Prophet (Additive Regressive Model with Piecewise Linear/Logistic Growth)
  - NeuralProphet
- **Deep Learning Architectures**:
  - Recurrent Neural Networks (RNN), LSTMs, and GRUs
  - Temporal Convolutional Networks (TCN)
  - Transformer-Based Models (PatchTST, Informer)
  - N-BEATS (Neural Basis Expansion Analysis for Time Series)
