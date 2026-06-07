# Customer Churn Prediction — Project Report

## Project Title
**Customer Churn Prediction Using Machine Learning**

## Objective
Predict whether a telecom customer is likely to **churn** (cancel service) using demographic and service-usage attributes, so the business can act proactively with retention offers.

## Dataset Description
A realistic synthetic dataset of **3,200 customers** with the following features:

| Feature | Type | Description |
|---|---|---|
| CustomerID | ID | Unique customer identifier |
| Gender | Categorical | Male / Female |
| Age | Numeric | 18 – 80 |
| Tenure | Numeric | Months with company |
| MonthlyCharges | Numeric | Current monthly bill |
| TotalCharges | Numeric | Lifetime billed amount |
| ContractType | Categorical | Month-to-month / One year / Two year |
| InternetService | Categorical | DSL / Fiber optic / No |
| PaymentMethod | Categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| TechSupport | Categorical | Yes / No / No internet |
| OnlineSecurity | Categorical | Yes / No / No internet |
| StreamingTV | Categorical | Yes / No / No internet |
| SeniorCitizen | Binary | 1 if senior |
| **Churn** | **Target** | **Yes / No** |

The generator embeds realistic relationships (month-to-month contracts, fiber-optic users, low tenure, and electronic-check payers churn more often) so models learn meaningful signal.

## Data Cleaning Process
- Standardized column names, fixed dtypes (`TotalCharges` → numeric).
- Removed duplicates on `CustomerID`.
- Imputed missing `TotalCharges` with median; missing `TechSupport` with "No".
- IQR-based outlier capping for `Age`, `Tenure`, `MonthlyCharges`, `TotalCharges`.
- One-hot encoded categorical variables (`drop_first=True`).
- Standard-scaled numeric features.
- **Feature engineering**:
  - `AvgChargesPerMonth = TotalCharges / Tenure`
  - `IsLoyal = (Tenure >= 24)`
  - `HighSpender = (MonthlyCharges > median)`

Output: `data/clean_data.csv`.

## Exploratory Data Analysis
Generated under `visualizations/`:
- `churn_distribution.png` — class balance overview
- `histograms.png` — numeric distributions
- `boxplots.png` — numeric features vs churn
- `countplots.png` — categorical features vs churn
- `correlation_heatmap.png` — numeric correlations
- `pairplot.png` — multivariate view

Key findings: short tenure, high monthly charges, month-to-month contracts and lack of tech support correlate strongly with churn.

## Machine Learning Models
1. **Logistic Regression** (max_iter=1000)
2. **Decision Tree** (max_depth=8)
3. **Random Forest** (300 trees, depth 12)
4. **Gradient Boosting** (250 estimators, lr 0.08)

Split: 80/20 stratified, `random_state=42`.

## Evaluation Metrics

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.7625** | **0.6852** | **0.5236** | **0.5936** | **0.7990** |
| Gradient Boosting | 0.7484 | 0.6667 | 0.4811 | 0.5589 | 0.7809 |
| Random Forest | 0.7297 | 0.6403 | 0.4198 | 0.5071 | 0.7727 |
| Decision Tree | 0.7016 | 0.5614 | 0.4528 | 0.5013 | 0.7084 |

Saved to `model_performance.csv`. Confusion matrix and ROC curves in `visualizations/`.

## Model Comparison
**Logistic Regression** is the best performer on this dataset (highest ROC-AUC and F1), and it is also the most interpretable — a strong default for a regulated/business setting.

## Feature Importance
Top drivers (see `visualizations/feature_importance.png`):
- ContractType_Month-to-month (+)
- Tenure (–)
- InternetService_Fiber optic (+)
- MonthlyCharges (+)
- TechSupport_No (+)
- PaymentMethod_Electronic check (+)
- SeniorCitizen (+)

## Business Insights
- Month-to-month subscribers churn ~3× more than annual customers.
- Customers without tech-support add-ons leave faster — bundling support reduces churn.
- Fiber-optic users with high bills are a high-risk, high-value segment.
- New customers (tenure < 12 months) need stronger onboarding.

## Recommendations
1. Offer discounted **annual contract upgrades** to month-to-month users in months 2–6.
2. Bundle **OnlineSecurity + TechSupport** at a small uplift to lock in stickiness.
3. Target a **retention campaign** at fiber-optic customers with bills > $80.
4. Run a **senior-citizen concierge program** (assisted billing, autopay).
5. Switch electronic-check payers to autopay with a one-time credit.

## Conclusion
The pipeline cleans the data, explores it visually, trains four classifiers, picks the best by ROC-AUC, and ships a reusable model (`models/trained_model.pkl`) plus a one-glance `dashboard.png`. Logistic Regression provides the best balance of accuracy and interpretability for production deployment.

## Technologies
Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-Learn · Joblib
