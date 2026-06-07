# Customer Churn Prediction Using Machine Learning

End-to-end machine learning project that predicts whether a customer will churn, based on demographic and service-usage data. Built as an **internship-ready, GitHub-ready** template by a Senior Data Scientist.

---

## Highlights
- Realistic **3,200-row synthetic dataset** with embedded churn signal
- Full **cleaning, EDA, feature engineering, scaling**
- **4 classifiers** trained & compared: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- **Best model auto-selected** by ROC-AUC and saved with `joblib`
- One-glance **dashboard** + per-step visualizations
- Auto-generated **`REPORT.md`** with metrics, insights & recommendations

**Best model in this run:** Logistic Regression — Accuracy **0.76**, ROC-AUC **0.80**

---

## Project Structure
```
machine_learning_project/
├── code/
│   └── predictive_model.py        # Full end-to-end pipeline
├── data/
│   ├── raw_data.csv               # Generated raw data
│   └── clean_data.csv             # Cleaned + engineered data
├── models/
│   └── trained_model.pkl          # Best trained model
├── visualizations/
│   ├── churn_distribution.png
│   ├── histograms.png
│   ├── boxplots.png
│   ├── countplots.png
│   ├── correlation_heatmap.png
│   ├── pairplot.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── dashboard.png
├── REPORT.md
├── model_performance.csv
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Prerequisites
- **Python 3.9+** (3.10 / 3.11 recommended)
- `pip` (bundled with Python)

Check:
```bash
python --version
pip --version
```

### 2. (Recommended) create a virtual environment
**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```
**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

Packages installed:
| Package | Purpose |
|---|---|
| pandas | Data manipulation |
| numpy | Numerical ops |
| matplotlib | Plotting |
| seaborn | Statistical plots |
| scikit-learn | ML models, metrics, preprocessing |
| joblib | Model persistence |

---

## How to Run

From the project root:
```bash
python code/predictive_model.py
```

The script will:
1. Generate `data/raw_data.csv` (3,200 rows)
2. Clean & engineer → `data/clean_data.csv`
3. Produce all EDA plots in `visualizations/`
4. Train 4 models, print classification reports
5. Save `model_performance.csv`
6. Save confusion matrix, ROC curve, feature importance, **dashboard.png**
7. Save best model → `models/trained_model.pkl`

Total runtime: ~30–60 seconds on a normal laptop.

---

## Using the Saved Model
```python
import joblib, pandas as pd

bundle = joblib.load("models/trained_model.pkl")
model, feature_cols = bundle["model"], bundle["features"]

# new_customer must be preprocessed the same way (one-hot + scaled)
# new_customer = pd.DataFrame([{...}]).reindex(columns=feature_cols, fill_value=0)
# prob = model.predict_proba(new_customer)[0, 1]
# print(f"Churn probability: {prob:.2%}")
```

---

## Pipeline Steps (mapped to the brief)

| Step | What it does | Output |
|---|---|---|
| 1 | Cleaning + encoding + scaling + feature engineering | `data/clean_data.csv` |
| 2 | EDA charts (hist / box / count / heatmap / pairplot) | `visualizations/*.png` |
| 3 | 80/20 stratified split, `random_state=42` | — |
| 4 | Train LR, DT, RF, GBM | — |
| 5 | Accuracy / Precision / Recall / F1 / ROC-AUC | `model_performance.csv` |
| 6 | Comparison table, best-model pick | console + report |
| 7 | Feature importance plot + top features | `visualizations/feature_importance.png` |
| 8 | Combined summary dashboard | `visualizations/dashboard.png` |
| 9 | Persist best model | `models/trained_model.pkl` |
| 10 | Final write-up | `REPORT.md` |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate venv, then `pip install -r requirements.txt` |
| Plots not appearing | Script saves PNGs to `visualizations/` — open them from there |
| Different metrics on re-run | All randomness seeded with `random_state=42` / generator seed 42 |
| Want your own data? | Drop a CSV with the same schema into `data/raw_data.csv` and skip `generate_dataset()` in `main()` |

---

## License
MIT — free to use, modify and submit as your own internship/portfolio project.

