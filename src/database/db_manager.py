"""Reusable, safe SQLite operations for customer & transaction storage (Module 8).

Features:
- Normalized tables: imports, customers, transactions, rfm_segments.
- Duplicate import prevention via SHA-256 dataset fingerprint.
- Natural row-level deduplication constraint on transactions.
- Parameterized queries, WAL mode, foreign keys, and clean context managers.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd

from src.config import DB_PATH
from src.logger import get_logger

logger = get_logger("cba.database")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dataset_imports (
    import_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    source_attribution TEXT,
    file_hash TEXT NOT NULL UNIQUE,
    row_count INTEGER NOT NULL,
    customer_count INTEGER NOT NULL,
    imported_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    country TEXT,
    first_purchase_date TEXT,
    last_purchase_date TEXT,
    total_orders INTEGER DEFAULT 0,
    total_spend REAL DEFAULT 0.0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    import_id INTEGER NOT NULL,
    invoice_no TEXT NOT NULL,
    stock_code TEXT,
    description TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK(quantity > 0),
    invoice_date TEXT NOT NULL,
    unit_price REAL NOT NULL CHECK(unit_price > 0),
    total_price REAL NOT NULL,
    customer_id TEXT NOT NULL,
    country TEXT,
    row_hash TEXT NOT NULL UNIQUE,
    FOREIGN KEY (import_id) REFERENCES dataset_imports (import_id) ON DELETE CASCADE,
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

CREATE INDEX IF NOT EXISTS idx_transactions_customer ON transactions(customer_id);
CREATE INDEX IF NOT EXISTS idx_transactions_invoice ON transactions(invoice_no);
CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(invoice_date);
CREATE INDEX IF NOT EXISTS idx_transactions_description ON transactions(description);
CREATE INDEX IF NOT EXISTS idx_transactions_country ON transactions(country);

CREATE TABLE IF NOT EXISTS customer_segments (
    customer_id TEXT PRIMARY KEY,
    recency INTEGER,
    frequency INTEGER,
    monetary REAL,
    r_score INTEGER,
    f_score INTEGER,
    m_score INTEGER,
    rfm_segment TEXT,
    cluster_id INTEGER,
    cluster_label TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    model_type TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    params_json TEXT,
    data_rows INTEGER DEFAULT 0,
    artifact_path TEXT,
    notes TEXT,
    trained_at TEXT NOT NULL
);
"""


def compute_dataframe_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint for a cleaned DataFrame."""
    sample_cols = [
        col
        for col in [
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
        ]
        if col in df.columns
    ]
    if df.empty or not sample_cols:
        return hashlib.sha256(b"empty").hexdigest()

    normalized = df[sample_cols].astype(str).sort_values(by=sample_cols).reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(normalized, index=False).to_numpy()
    digest = hashlib.sha256()
    digest.update(str(len(df)).encode("utf-8"))
    digest.update(",".join(sample_cols).encode("utf-8"))
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


class DatabaseManager:
    """Encapsulates safe SQLite storage, deduplication, and retrieval."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a safe SQLite connection with foreign keys and automatic commit/rollback."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            logger.error("SQLite error on %s: %s", self.db_path, exc)
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create required tables and indexes if they do not exist."""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
        logger.info("Initialized SQLite schema at %s", self.db_path)

    def has_import_hash(self, file_hash: str) -> Optional[Dict[str, object]]:
        """Check whether a dataset fingerprint was already imported."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_imports WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
            return dict(row) if row else None

    def save_transactions(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        source_attribution: str = "",
        file_hash: Optional[str] = None,
        replace_existing: bool = False,
    ) -> Dict[str, object]:
        """Store validated transaction data and upsert customer summaries safely.

        Prevents duplicate imports via SHA-256 dataset hash unless replace_existing=True.
        Uses row-level SHA-256 hashes with INSERT OR IGNORE to prevent duplicate rows.
        """
        if df is None or df.empty:
            raise ValueError("Cannot save an empty DataFrame to the database.")

        required_cols = {
            "invoice_no",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "total_price",
            "customer_id",
        }
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns for DB import: {sorted(missing)}")

        work_df = df.copy()
        work_df["invoice_date_str"] = pd.to_datetime(work_df["invoice_date"]).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        if "stock_code" not in work_df.columns:
            work_df["stock_code"] = ""
        if "country" not in work_df.columns:
            work_df["country"] = "Unknown"

        dataset_hash = file_hash or compute_dataframe_hash(work_df)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if not replace_existing:
            existing = self.has_import_hash(dataset_hash)
            if existing is not None:
                logger.info(
                    "Skipped duplicate dataset import '%s' (hash=%s).",
                    dataset_name,
                    dataset_hash[:12],
                )
                return {
                    "status": "duplicate_skipped",
                    "import_id": existing["import_id"],
                    "rows_inserted": 0,
                    "rows_skipped": len(work_df),
                    "message": (
                        f"Dataset '{existing['dataset_name']}' with identical content was "
                        f"already imported on {existing['imported_at']}."
                    ),
                }

        # Deterministic per-row key hash for duplicate-row prevention.
        # Including an occurrence index preserves legitimate identical line items inside the same invoice.
        key_cols = [
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date_str",
            "unit_price",
            "customer_id",
        ]
        work_df["_dup_idx"] = work_df.groupby(key_cols, dropna=False).cumcount()
        key_series = (
            work_df["invoice_no"].astype(str)
            + "|"
            + work_df["stock_code"].astype(str)
            + "|"
            + work_df["description"].astype(str)
            + "|"
            + work_df["quantity"].astype(str)
            + "|"
            + work_df["invoice_date_str"].astype(str)
            + "|"
            + work_df["unit_price"].round(4).astype(str)
            + "|"
            + work_df["customer_id"].astype(str)
            + "|"
            + work_df["_dup_idx"].astype(str)
        )
        row_hashes = [hashlib.sha256(k.encode("utf-8")).hexdigest() for k in key_series]

        customer_agg = (
            work_df.groupby("customer_id", as_index=False)
            .agg(
                country=("country", "first"),
                first_purchase_date=("invoice_date_str", "min"),
                last_purchase_date=("invoice_date_str", "max"),
                total_orders=("invoice_no", "nunique"),
                total_spend=("total_price", "sum"),
            )
        )

        with self.connect() as conn:
            if replace_existing:
                conn.execute("DELETE FROM customer_segments;")
                conn.execute("DELETE FROM transactions;")
                conn.execute("DELETE FROM customers;")
                conn.execute("DELETE FROM dataset_imports;")

            cursor = conn.execute(
                """
                INSERT INTO dataset_imports
                    (dataset_name, source_attribution, file_hash, row_count, customer_count, imported_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_name,
                    source_attribution,
                    dataset_hash,
                    int(len(work_df)),
                    int(customer_agg["customer_id"].nunique()),
                    now_iso,
                ),
            )
            import_id = int(cursor.lastrowid)

            customer_rows: List[Tuple] = [
                (
                    str(r.customer_id),
                    str(r.country),
                    str(r.first_purchase_date),
                    str(r.last_purchase_date),
                    int(r.total_orders),
                    float(round(r.total_spend, 2)),
                    now_iso,
                )
                for r in customer_agg.itertuples(index=False)
            ]
            conn.executemany(
                """
                INSERT INTO customers
                    (customer_id, country, first_purchase_date, last_purchase_date, total_orders, total_spend, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    country = excluded.country,
                    first_purchase_date = MIN(customers.first_purchase_date, excluded.first_purchase_date),
                    last_purchase_date = MAX(customers.last_purchase_date, excluded.last_purchase_date),
                    total_orders = excluded.total_orders,
                    total_spend = excluded.total_spend,
                    updated_at = excluded.updated_at
                """,
                customer_rows,
            )

            before_count = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]

            tx_rows = list(
                zip(
                    [import_id] * len(work_df),
                    work_df["invoice_no"].astype(str).tolist(),
                    work_df["stock_code"].astype(str).tolist(),
                    work_df["description"].astype(str).tolist(),
                    work_df["quantity"].astype(int).tolist(),
                    work_df["invoice_date_str"].tolist(),
                    work_df["unit_price"].astype(float).tolist(),
                    work_df["total_price"].astype(float).tolist(),
                    work_df["customer_id"].astype(str).tolist(),
                    work_df["country"].astype(str).tolist(),
                    row_hashes,
                )
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO transactions
                    (import_id, invoice_no, stock_code, description, quantity,
                     invoice_date, unit_price, total_price, customer_id, country, row_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tx_rows,
            )
            after_count = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
            inserted = int(after_count - before_count)
            skipped = int(len(work_df) - inserted)

        logger.info(
            "Imported dataset '%s': %d rows inserted, %d skipped (import_id=%d).",
            dataset_name,
            inserted,
            skipped,
            import_id,
        )
        return {
            "status": "imported",
            "import_id": import_id,
            "rows_inserted": inserted,
            "rows_skipped": skipped,
            "message": f"Successfully stored {inserted:,} transactions ({skipped:,} duplicates skipped).",
        }

    def save_customer_segments(self, rfm_df: pd.DataFrame) -> int:
        """Persist RFM and optional K-Means segment assignments for real customers."""
        if rfm_df is None or rfm_df.empty:
            return 0
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rows: List[Tuple] = []
        for r in rfm_df.itertuples(index=False):
            rows.append(
                (
                    str(getattr(r, "customer_id")),
                    int(getattr(r, "recency", 0)),
                    int(getattr(r, "frequency", 0)),
                    float(getattr(r, "monetary", 0.0)),
                    int(getattr(r, "r_score", 0)),
                    int(getattr(r, "f_score", 0)),
                    int(getattr(r, "m_score", 0)),
                    str(getattr(r, "rfm_segment", "")),
                    int(getattr(r, "cluster_id")) if hasattr(r, "cluster_id") and pd.notna(getattr(r, "cluster_id")) else None,
                    str(getattr(r, "cluster_label")) if hasattr(r, "cluster_label") and pd.notna(getattr(r, "cluster_label")) else None,
                    now_iso,
                )
            )

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO customer_segments
                    (customer_id, recency, frequency, monetary, r_score, f_score, m_score,
                     rfm_segment, cluster_id, cluster_label, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    recency = excluded.recency,
                    frequency = excluded.frequency,
                    monetary = excluded.monetary,
                    r_score = excluded.r_score,
                    f_score = excluded.f_score,
                    m_score = excluded.m_score,
                    rfm_segment = excluded.rfm_segment,
                    cluster_id = COALESCE(excluded.cluster_id, customer_segments.cluster_id),
                    cluster_label = COALESCE(excluded.cluster_label, customer_segments.cluster_label),
                    updated_at = excluded.updated_at
                """,
                rows,
            )
        logger.info("Saved %d customer segment records to SQLite.", len(rows))
        return len(rows)

    def load_transactions(self, limit: Optional[int] = None) -> pd.DataFrame:
        """Load validated transactions from SQLite into a typed DataFrame."""
        query = (
            "SELECT invoice_no, stock_code, description, quantity, invoice_date, "
            "unit_price, total_price, customer_id, country "
            "FROM transactions ORDER BY invoice_date"
        )
        params: Tuple = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)

        with self.connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if not df.empty:
            df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
        return df

    def get_import_history(self) -> pd.DataFrame:
        """Return import history sorted newest first."""
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT import_id, dataset_name, source_attribution, row_count, "
                "customer_count, imported_at, substr(file_hash, 1, 12) AS hash_short "
                "FROM dataset_imports ORDER BY import_id DESC",
                conn,
            )

    def get_table_counts(self) -> Dict[str, int]:
        """Return exact row counts for all core tables."""
        tables = ["dataset_imports", "customers", "transactions", "customer_segments", "model_runs"]
        counts: Dict[str, int] = {}
        with self.connect() as conn:
            for table in tables:
                val = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
                counts[table] = int(val[0]) if val else 0
        return counts

    def log_model_run(
        self,
        model_name: str,
        model_type: str,
        algorithm: str,
        metrics: Dict[str, object],
        params: Optional[Dict[str, object]] = None,
        data_rows: int = 0,
        artifact_path: str = "",
        notes: str = "",
    ) -> int:
        """Persist a real ML model training/evaluation run for monitoring."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO model_runs
                    (model_name, model_type, algorithm, metrics_json, params_json,
                     data_rows, artifact_path, notes, trained_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(model_name),
                    str(model_type),
                    str(algorithm),
                    json.dumps(metrics, default=str),
                    json.dumps(params or {}, default=str),
                    int(data_rows),
                    str(artifact_path),
                    str(notes),
                    now_iso,
                ),
            )
            run_id = int(cursor.lastrowid)
        logger.info("Logged model run #%d: %s (%s)", run_id, model_name, algorithm)
        return run_id

    def get_model_runs(self, limit: int = 50) -> pd.DataFrame:
        """Return recent ML model evaluation runs newest first."""
        with self.connect() as conn:
            df = pd.read_sql_query(
                "SELECT run_id, model_name, model_type, algorithm, metrics_json, "
                "params_json, data_rows, artifact_path, notes, trained_at "
                "FROM model_runs ORDER BY run_id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )
        return df

    def query_customer_transactions(self, customer_id: str) -> pd.DataFrame:
        """Parameterized lookup of all transactions for a single customer."""
        with self.connect() as conn:
            df = pd.read_sql_query(
                "SELECT invoice_no, stock_code, description, quantity, invoice_date, "
                "unit_price, total_price, country "
                "FROM transactions WHERE customer_id = ? ORDER BY invoice_date DESC",
                conn,
                params=(str(customer_id).strip(),),
            )
        if not df.empty:
            df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
        return df

    def query_revenue_summary(self) -> Dict[str, object]:
        """Fast SQL aggregate summary used by the safe BI assistant."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT customer_id) AS total_customers,
                    COUNT(DISTINCT invoice_no) AS total_transactions,
                    COUNT(*) AS total_line_items,
                    COUNT(DISTINCT description) AS total_products,
                    COALESCE(SUM(quantity), 0) AS total_units,
                    COALESCE(SUM(total_price), 0.0) AS total_revenue,
                    MIN(invoice_date) AS min_date,
                    MAX(invoice_date) AS max_date
                FROM transactions
                """
            ).fetchone()
            return dict(row) if row else {}

    def query_top_products(self, limit: int = 10) -> pd.DataFrame:
        """Fast parameterized SQL top-products lookup by revenue."""
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT
                    description,
                    ROUND(SUM(total_price), 2) AS revenue,
                    SUM(quantity) AS units_sold,
                    COUNT(DISTINCT invoice_no) AS orders,
                    COUNT(DISTINCT customer_id) AS customers
                FROM transactions
                GROUP BY description
                ORDER BY revenue DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )

    def query_top_customers(self, limit: int = 10) -> pd.DataFrame:
        """Fast parameterized SQL top-customers lookup by total spend."""
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT
                    customer_id,
                    country,
                    total_orders,
                    ROUND(total_spend, 2) AS total_spend,
                    last_purchase_date
                FROM customers
                ORDER BY total_spend DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )

    def query_country_summary(self, limit: int = 10) -> pd.DataFrame:
        """Fast parameterized SQL revenue summary by country."""
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT
                    country,
                    ROUND(SUM(total_price), 2) AS revenue,
                    COUNT(DISTINCT invoice_no) AS orders,
                    COUNT(DISTINCT customer_id) AS customers
                FROM transactions
                GROUP BY country
                ORDER BY revenue DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )

    def query_monthly_revenue(self) -> pd.DataFrame:
        """Fast SQL monthly revenue aggregation."""
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT
                    strftime('%Y-%m', invoice_date) AS year_month,
                    ROUND(SUM(total_price), 2) AS revenue,
                    COUNT(DISTINCT invoice_no) AS orders,
                    COUNT(DISTINCT customer_id) AS customers
                FROM transactions
                GROUP BY year_month
                ORDER BY year_month
                """,
                conn,
            )

    def query_rfm_segment_breakdown(self) -> pd.DataFrame:
        """Fast SQL breakdown of persisted RFM segments."""
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT
                    rfm_segment,
                    COUNT(*) AS customers,
                    ROUND(AVG(recency), 1) AS avg_recency,
                    ROUND(AVG(frequency), 2) AS avg_frequency,
                    ROUND(AVG(monetary), 2) AS avg_monetary,
                    ROUND(SUM(monetary), 2) AS total_revenue
                FROM customer_segments
                WHERE rfm_segment IS NOT NULL AND rfm_segment != ''
                GROUP BY rfm_segment
                ORDER BY total_revenue DESC
                """,
                conn,
            )

    def clear_all_data(self) -> None:
        """Delete all stored rows while keeping the schema intact."""
        with self.connect() as conn:
            conn.execute("DELETE FROM customer_segments;")
            conn.execute("DELETE FROM transactions;")
            conn.execute("DELETE FROM customers;")
            conn.execute("DELETE FROM dataset_imports;")
        logger.warning("Cleared all records from SQLite database %s", self.db_path)
