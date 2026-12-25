# Project Architecture Documentation

## System Overview

The **Customer Behaviour Analysis Using Data Mining Techniques with AI-Driven Recommendations** platform follows a clean, layered architecture separating data ingestion, persistent SQLite storage, analytical/ML engines, report generation, and the interactive Streamlit UI.

```mermaid
flowchart TD
    A["Raw Sources (CSV / Excel / Parquet / UCI Online Retail)"] --> B["Module 1: Dataset Manager\nsrc/preprocessing/data_manager.py"]
    B --> C["Cleaned Transactions Parquet\ndata/processed/cleaned_transactions.parquet"]
    B --> D["Module 8: SQLite Database Manager\nsrc/database/db_manager.py"]
    D --> E["customer_behaviour.db\n(imports, customers, transactions, customer_segments)"]
    C --> F["Module 2: Customer Analytics\nsrc/analysis/customer_analytics.py"]
    C --> G["Module 3: RFM Analysis\nsrc/analysis/rfm_analysis.py"]
    G --> H["Module 4: K-Means Segmentation\nsrc/models/segmentation.py"]
    H --> I["Saved Model Bundle\nmodels/kmeans_segmentation.joblib"]
    G --> D
    H --> D
    C --> J["Module 5: Market Basket Analysis\nsrc/recommendations/market_basket.py"]
    J --> K["Module 6: AI Recommendation Engine\nsrc/recommendations/recommender.py"]
    G --> K
    H --> K
    F --> L["Module 9: CSV & PDF Reports\nsrc/reports/report_generator.py"]
    G --> L
    H --> L
    J --> L
    F --> M["Module 7: Streamlit Dashboard\napp.py & src/ui/"]
    G --> M
    H --> M
    J --> M
    K --> M
    L --> M
```

## Module Responsibilities

| Module | File(s) | Core Responsibility |
| --- | --- | --- |
| Config & Paths | `src/config.py` | Centralized directories, brand palette, UCI attribution metadata, workspace status |
| Logging | `src/logger.py` | Rotating file (`logs/app.log`) + console warning logger safe for Streamlit reruns |
| Module 1 | `src/preprocessing/data_manager.py` | Multi-format loading, column auto-mapping, validation, cleaning audit report, UCI download/cache |
| Module 2 | `src/analysis/customer_analytics.py` | KPIs, monthly trends, frequency buckets, repeat vs one-time split, top products/countries, heatmap |
| Module 3 | `src/analysis/rfm_analysis.py` | Recency/Frequency/Monetary computation, safe quantile scoring, loyalty tiers, RFM segments |
| Module 4 | `src/models/segmentation.py` | Log1p + StandardScaler, K-Means, Elbow & Silhouette evaluation, PCA 2D, data-driven descriptions, `joblib` persistence |
| Module 5 | `src/recommendations/market_basket.py` | Boolean basket matrix, Apriori & FP-Growth mining, support/confidence/lift/leverage/conviction rules |
| Module 6 | `src/recommendations/recommender.py` | Frequently ordered items, item-based rules/co-purchase recs, cross-sell bundles, personalized history recs with explanations |
| Module 7 | `app.py`, `src/ui/styles.py`, `src/ui/charts.py`, `src/ui/pages.py` | Light navy/purple executive theme, interactive Plotly/Seaborn visuals, 8 responsive pages |
| Module 8 | `src/database/db_manager.py` | Normalized SQLite schema, SHA-256 dataset duplicate prevention, row-level dedup, parameterized CRUD |
| Module 9 | `src/reports/report_generator.py` | UTF-8 CSV exports & ReportLab executive PDF with embedded Matplotlib charts |
| Module 10 | `tests/test_pipeline.py` | Automated `pytest` coverage across Modules 1–9 |

## SQLite Database Schema

- **`dataset_imports`**: Tracks imported datasets, source attribution, SHA-256 `file_hash` (`UNIQUE`), row/customer counts, and UTC timestamp to block duplicate imports.
- **`customers`**: Unique customer profiles with country, first/last purchase dates, order count, and cumulative spend.
- **`transactions`**: Validated line-item purchases (`CHECK(quantity > 0)`, `CHECK(unit_price > 0)`) linked by foreign keys to `dataset_imports` and `customers`, deduplicated via `row_hash UNIQUE`.
- **`customer_segments`**: Persisted RFM metrics, scores, loyalty/RFM labels, and K-Means cluster assignments.
