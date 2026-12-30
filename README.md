# Customer Intelligence & Predictive Analytics Platform

**Customer Behaviour Analysis Using Data Mining Techniques with AI-Driven Recommendations**

An end-to-end, production-quality Customer Intelligence & Predictive Analytics Platform built with **Python 3.12**, **Streamlit**, **Pandas**, **NumPy**, **Scikit-learn**, **MLxtend**, **Plotly**, **Matplotlib/Seaborn**, **ReportLab**, **OpenPyXL**, and **SQLite**.

Every KPI, cohort matrix, CLV forecast, churn probability, sales forecast, anomaly flag, association rule, recommendation, and BI Assistant answer is computed strictly from **genuine validated transaction records** — zero fabricated metrics or synthetic customer data.

---

## Key Platform Capabilities (18 Analytics Pages + 6 Admin Console Pages)

| Category | Module / Page | Core Capabilities |
| --- | --- | --- |
| **LLM AI Assistant** | **Customer Intelligence AI** | Real **Google Gemini API** (`google-genai`) chatbot grounded strictly in verified SQLite & ML outputs, multi-turn history, suggested questions, Business Insights Generator, Customer Behaviour Explainer, Marketing & Retention Playbooks |
| **Executive BI** | Executive Overview | Global sidebar filters (Date, Country, Product), KPI cards, MoM revenue & customer growth indicators, monthly/yearly comparisons |
| **Descriptive Analytics** | Customer Analytics | Revenue trends, purchase frequency buckets, repeat vs one-time buyers, top products/countries, day-hour order heatmap |
| **Retention** | Cohort & Retention Analysis | Monthly acquisition cohorts, interactive retention % heatmap, new vs returning customer split, purchase lifecycle stages |
| **Behavioural Scoring** | RFM Analysis | Tie-safe quantile scoring (1–5), loyalty tiers (`Platinum`–`Bronze`), segment revenue share, SQLite persistence |
| **Clustering** | Customer Segmentation | K-Means (`log1p` + `StandardScaler`), Elbow & Silhouette evaluation, optimal `k`, 2D PCA & 3D RFM plots, data-driven descriptions |
| **Predictive ML** | CLV Prediction | Leakage-free temporal split, Ridge / Random Forest / Gradient Boosting comparison, MAE/RMSE/R²/Spearman, actual vs predicted, feature importance |
| **Predictive ML** | Churn Prediction | Leakage-free inactivity proxy classifier, Logistic Regression / Random Forest / GBM, confusion matrix, ROC/PR-AUC, Precision/Recall/F1, retention strategies |
| **Time Series** | Sales Forecasting | Daily, Weekly & Monthly forecasts with chronological backtest vs moving-average baseline & 80%/95% uncertainty bands |
| **Monitoring** | Anomaly Detection | Rolling Z-score + IQR + IsolationForest detecting daily revenue spikes/drops & invoices (distinguishing bulk orders from DQ outliers) |
| **Data Mining** | Market Basket Analysis | Apriori & FP-Growth association rules, lift/confidence bubble chart, top rules bar chart, product network graph |
| **AI Personalization** | AI Recommendations | Hybrid **Item-Based Collaborative Filtering** (cosine similarity) + **Apriori rules** + co-purchase explanations; excludes already-purchased items |
| **Conversational BI** | AI BI Assistant | Safe natural-language Q&A routed strictly to parameterized SQLite queries & live model results (**blocks arbitrary user SQL**) |
| **Customer 360** | Customer Drill-Down | Individual customer timeline, SQLite invoices, RFM/CLV/churn risk profile & hybrid recommendations |
| **MLOps** | Model Monitoring | SQLite `model_runs` evaluation log, saved `.joblib` artifact tracker, downloadable run history |
| **Data Engineering** | Dataset Management | CSV/Excel/Parquet upload, auto column mapping, cleaning audit report, genuine UCI loader, SQLite SHA-256 duplicate prevention |
| **Reporting** | Reports & Exports | Multi-sheet **Excel (`.xlsx`)**, **CSV**, and executive **PDF** (ReportLab + embedded Matplotlib charts) exports |
| **Documentation** | About Project | Architecture overview, dataset attribution, ML techniques & explicit limitations |

---

## Genuine Public Dataset Attribution

- **Dataset:** Online Retail (UCI Machine Learning Repository, ID: 352)
- **Author:** Dr. Daqing Chen, School of Engineering, London South Bank University
- **Coverage:** `01/12/2010` – `09/12/2011` (`541,909` raw rows → `391,150` cleaned rows, `4,334` customers, `18,402` invoices, `£8,737,227.64` revenue)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **DOI:** https://doi.org/10.24432/C5BW33
- **Citation:** `Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33`

---

## Verified Model Evaluation Results (Genuine UCI Online Retail)

All predictive models use **strict temporal cutoff splits** (`cutoff = 2011-09-10`, zero future data leakage).

### 1. Customer Lifetime Value Prediction (90-Day Horizon)
| Model | Holdout MAE (£) | Holdout RMSE (£) | R² | Spearman Rank ρ |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** *(Selected)* | £880.06 | £7,043.53 | 0.2003 | 0.5388 |
| Gradient Boosting | £871.13 | £7,061.70 | 0.1962 | 0.5525 |
| Ridge Regression | £1,857.34 | £14,478.68 | -2.3790 | 0.5071 |

*Note:* Individual dollar variance is heavily influenced by skewed wholesale bulk orders; Spearman rank correlation (`~0.54–0.55`) confirms meaningful customer value ordering.

### 2. Customer Churn Prediction (90-Day Inactivity Proxy, Base Rate = 43.02%)
| Model | ROC-AUC | PR-AUC | F1-Score | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Selected)* | **0.7411** | **0.6500** | **0.6594** | 0.5858 | **0.7541** |
| Gradient Boosting | 0.7301 | 0.6456 | 0.6129 | 0.6070 | 0.6188 |
| Logistic Regression | 0.7282 | 0.6370 | 0.6441 | 0.5733 | 0.7348 |

*Confusion Matrix (Random Forest, n=842 holdout):* `TN=287, FP=193, FN=89, TP=273`.

### 3. Sales Forecasting (Chronological Backtest vs Moving-Average Baseline)
| Granularity | Model RMSE (£) | Baseline RMSE (£) | Model sMAPE (%) | Model MAE (£) |
| --- | ---: | ---: | ---: | ---: |
| **Daily (D)** | **£30,042.78** | £33,656.66 | **48.82%** | **£14,712.31** |
| **Weekly (W)** | £54,179.48 | **£40,521.07** | 16.28% | £41,737.24 |
| **Monthly (M)** | **£310,779.51** | £322,499.35 | **36.34%** | **£296,454.92** |

*Limitation:* With only 12 months of history (1 seasonal cycle), harmonic regression outperforms the moving-average baseline on Daily and Monthly horizons while the 4-week moving average achieves lower error on the volatile Q4 Weekly holdout. Forecasts are probabilistic estimates, never guarantees.

### 4. K-Means Segmentation & Cohort Highlights
- **K-Means:** Optimal `k=2` (silhouette `0.433`, PCA explained variance `93.86%`).
- **Cohort & Retention:** `13` monthly cohorts, Month-1 avg retention `20.43%`, overall repeat buyer rate **`65.27%`**, median inter-purchase gap **`54.0` days**.
- **Anomaly Detection:** `7` daily revenue spikes (`305` days), `368` abnormal invoices (`18,402` total), **`8`** potential data-quality flags.
- **Market Basket (Apriori):** `14,905` baskets, `162` frequent itemsets, **`117` rules** (top lift **`19.33x`**).

---

## Project Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the Mermaid data-flow diagram and SQLite schema.

```text
Customer-Behaviour-Analysis/
├── .streamlit/config.toml            # Light theme with navy & purple accents
├── data/raw/                         # Genuine UCI dataset + user uploads
├── data/processed/                   # Cleaned Parquet/CSV + SQLite DB
├── docs/ARCHITECTURE.md              # Architecture diagram & DB schema
├── logs/app.log                      # Rotating application logs
├── models/                           # Saved joblib artifacts (kmeans, clv, churn)
├── outputs/                          # Generated PDF reports
├── screenshots/                      # Dashboard screenshots directory
├── src/
│   ├── config.py                     # Centralized paths, theme & attribution
│   ├── logger.py                     # Thread-safe rotating logger
│   ├── database/db_manager.py        # Normalized SQLite CRUD & BI queries
│   ├── preprocessing/data_manager.py # Multi-format load, mapping, cleaning, UCI fetch
│   ├── analysis/
│   │   ├── customer_analytics.py     # Core KPIs, trends, products, heatmap
│   │   ├── rfm_analysis.py           # RFM scoring & loyalty tiers
│   │   ├── cohort_analysis.py        # Cohorts, retention heatmap & lifecycle
│   │   ├── anomaly_detection.py      # Z-score + IQR + IsolationForest
│   │   └── bi_assistant.py           # Safe natural-language BI Assistant
│   ├── models/
│   │   ├── segmentation.py           # K-Means + Elbow/Silhouette + PCA
│   │   ├── clv_model.py              # Leakage-free CLV regression
│   │   ├── churn_model.py            # Leakage-free Churn classification
│   │   └── forecasting.py            # Daily/Weekly/Monthly sales forecasting
│   ├── recommendations/
│   │   ├── market_basket.py          # Apriori / FP-Growth association rules
│   │   ├── recommender.py            # Rule, co-purchase & peer-segment recs
│   │   └── collaborative_filtering.py# Sparse Item-CF cosine similarity & hybrid
│   ├── reports/report_generator.py   # CSV, multi-sheet Excel & ReportLab PDF
│   ├── ui/
│   │   ├── styles.py                 # Executive CSS & card components
│   │   ├── charts.py                 # Plotly & Matplotlib/Seaborn builders
│   │   ├── pages.py                  # Core 8 pages
│   │   └── advanced_pages.py         # Advanced 9 intelligence pages
│   ├── run_pipeline.py               # CLI core pipeline runner
│   └── run_advanced_eval.py          # CLI advanced ML evaluator
├── tests/
│   ├── test_pipeline.py              # Core module tests (10 tests)
│   └── test_advanced.py              # Advanced, anti-leakage & SQL safety tests (8 tests)
├── app.py                            # Streamlit entry point with global filters
├── requirements.txt
└── README.md
```

---

## Setup & Execution (Windows PowerShell)

```powershell
cd C:\Users\madhu\Customer-Behaviour-Analysis
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run automated tests (18 tests incl. anti-leakage & SQL safety)
pytest -v

# Optional: Run core & advanced CLI pipelines against genuine UCI data
python -m src.run_pipeline
python -m src.run_advanced_eval

# Launch the interactive dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Customer Intelligence AI Assistant (Google Gemini LLM)

### Architecture

```text
Streamlit UI (src/ui/ai_assistant_page.py)
        ↓
AI Assistant Service (src/ai/assistant_service.py)
        ↓
Modular LLM Provider (src/ai/llm_provider.py — Google Gemini via google-genai)
        ↓
Analytics Context Builder (src/ai/context_builder.py)
        ↓
Existing Python ML Models + Read-Only Parameterized SQLite Queries
        ↓
Grounded AI Response (ML predictions separated from AI explanations)
```

### Streamlit Secrets Configuration

**On Streamlit Community Cloud** (`https://customer-behaviour-analysis-madhu.streamlit.app/`):
1. Go to **App Settings → Secrets**.
2. Paste (never commit real keys to GitHub):

```toml
[gemini]
api_key = "YOUR_GOOGLE_GEMINI_API_KEY"
model = "gemini-3.6-flash"
timeout_seconds = 30
max_retries = 2
```

**Locally (Windows PowerShell):**
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (gitignored) and add your key, or run:

```powershell
$env:GEMINI_API_KEY = "YOUR_GOOGLE_GEMINI_API_KEY"
streamlit run app.py
```

### Security Guarantees
- API keys are never hardcoded or exposed in logs/error messages (scrubbed automatically).
- Arbitrary SQL and database mutation requests are strictly blocked before reaching the LLM.
- If the Gemini API key is missing, the UI degrades gracefully and displays setup instructions without returning fabricated responses.


## Live Demo

[Open Customer Behaviour Analysis Dashboard](https://customer-behaviour-analysis-madhu.streamlit.app/)## Dashboard Screenshots

### Executive Overview
![Executive Overview](screenshots/executive-overview.png)

### Customer Analytics
![Customer Analytics](screenshots/customer-analytics.png)

### Cohort & Retention
![Cohort & Retention](screenshots/cohort-retention.png)

### RFM Analysis
![RFM Analysis](screenshots/rfm-analysis.png)

### Customer Segmentation
![Customer Segmentation](screenshots/customer-segmentation.png)

### CLV Prediction
![CLV Prediction](screenshots/clv-prediction.png)

### Churn Prediction
![Churn Prediction](screenshots/churn-prediction.png)

### Sales Forecasting
![Sales Forecasting](screenshots/sales-forecasting.png)

### Anomaly Detection
![Anomaly Detection](screenshots/anomaly-detection.png)

### Market Basket Analysis
![Market Basket Analysis](screenshots/market-basket-analysis.png)

### AI Recommendations
![AI Recommendations](screenshots/ai-recommendations.png)

### AI BI Assistant
![AI BI Assistant](screenshots/ai-bi-assistant.png)

### Customer Drill-Down
![Customer Drill-Down](screenshots/customer-drill-down.png)

### Model Monitoring
![Model Monitoring](screenshots/model-monitoring.png)

### Dataset Management
![Dataset Management](screenshots/dataset-management.png)

### Reports & Exports
![Reports & Exports](screenshots/reports-exports.png)

### About Project
![About Project](screenshots/about-project.png)

