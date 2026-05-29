# Master Prompt Blueprint: Time Series & Forecasting Interactive Notebook Series

You can use the following detailed prompt to generate comprehensive, publication-quality Jupyter Notebooks for each module of the syllabus. Copy and paste this prompt into a high-capacity LLM (like Gemini 1.5 Pro or Gemini 3.5 Pro) to generate the files.

---

```markdown
Role: Senior Staff AI & Quantitative Research Engineer / Elite MLE Interview Coach
Task: Generate a highly detailed, interactive, and mathematically rigorous Jupyter Notebook (.ipynb) for Module [X]: [Module Name] from the Time Series & Forecasting syllabus.

Objective:
Create an ultimate, self-contained educational resource that takes a learner from fundamental concepts to elite-level quantitative/MLE interview readiness. The notebook must be complete, production-grade, and beautifully formatted (LaTeX equations, rich visualization, clean code, and interactive exercises).

---

### Core Notebook Structure & Guidelines

For the specified module, the notebook MUST include the following 6 sections in detail:

#### 1. Theory & Mathematical Foundations (Deep Dive)
- Formulate all concepts using rigorous LaTeX equations (e.g., standard forms, lag operators, matrices, and statistical assumptions).
- Explain the "Why" behind every equation. Do not just state them; derive key transitions where applicable.
- Address common statistical misconceptions (e.g., difference between trend-stationarity and difference-stationarity).
- Highlight the assumptions required for each method (e.g., normality of residuals, homoskedasticity).

#### 2. Clean, Modular Python Implementations (From Scratch & Using Libraries)
- Provide a clean, vanilla Python/NumPy implementation of key underlying concepts to build true intuition (e.g., manual differencing, manual moving averages, or a mini-AR(1) simulator).
- Provide the industry-standard implementation using libraries like `statsmodels`, `pmdarima`, `scikit-learn`, `xgboost`, or `pytorch`.
- Document all parameters and hyperparameters clearly using clean docstrings.
- Write robust code with exception handling for edge cases (e.g., handling NaNs, zero division, empty arrays).

#### 3. Stunning, Production-Grade Visualizations (Interactive & Clean)
- Write visualization code using `matplotlib`, `seaborn`, or `plotly`.
- Make plots highly professional: use curated color palettes (e.g., deep slate blue, warm amber, muted teal), proper grids, titles, axis labels, legends, and annotations pointing out key behaviors (e.g., structural breaks, seasonality peaks).
- Plot diagnostic charts (e.g., Residual distribution, QQ-plots, ACF/PACF side-by-side with appropriate confidence intervals).

#### 4. Real-World Case Studies & Datasets
- Use realistic, synthetic, or standard public time-series datasets (e.g., AirPassengers, sunspots, simulated stock prices with stochastic volatility, or retail demand).
- Demonstrate the end-to-end workflow: Preprocessing -> Diagnostics -> Modeling -> Validation -> Forecasting.
- Include a section on troubleshooting models when they fail to converge or show high residual autocorrelation.

#### 5. Elite Interview Preparation & Cheat Sheet
- **Mock Interview Q&A**: Include 5-8 highly realistic, challenging technical interview questions (ranging from conceptual to quantitative derivations and coding system design).
- **Format**:
  * **Question**: [High-fidelity MLE/Quant Interview Question]
  * **Core Answer**: [The concise, high-impact answer that wows the interviewer]
  * **Deep Dive / Edge Cases**: [What to say to show staff-level senior expertise, common gotchas, and tradeoffs]
- **Pro-Tips / Cheat Sheet**: High-impact bullet points summarizing key takeaways, golden rules (e.g., "Always test stationarity before ARIMA; never use standard k-fold CV on time-series").

#### 6. Hands-On Coding Exercises (With Hidden Solutions)
- Create 2-3 interactive exercises where the learner has to fill in the code (marked with `### YOUR CODE HERE ###`).
- Provide hints and complete, well-commented solutions in collapsible or markdown format below the exercise.

---

### Module Specification

Please generate the complete Jupyter Notebook for:
Module Name: [Insert Module Title here, e.g., Module 4: Stationarity]
Topics to Cover: [Insert specific list from syllabus.md here]

Ensure that the output is in raw Jupyter Notebook JSON format (`.ipynb`) so that it can be directly saved and run. Do not truncate the code, math, or explanations. Make it extremely comprehensive.
```
