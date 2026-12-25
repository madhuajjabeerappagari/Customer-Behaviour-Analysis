"""Shared project paths, metadata, and safe workspace inspection helpers.

No synthetic data or fabricated metrics live here. All helpers inspect real
files, models, and database state on disk with defensive error handling.
"""

from pathlib import Path
import sqlite3
from typing import Dict, List

# Core project directories resolved relative to this file.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
BACKUPS_DIR: Path = DATA_DIR / "backups"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

DB_PATH: Path = DATA_PROCESSED_DIR / "customer_behaviour.db"
LOG_FILE_PATH: Path = LOGS_DIR / "app.log"
CLEANED_PARQUET_PATH: Path = DATA_PROCESSED_DIR / "cleaned_transactions.parquet"
CLEANED_CSV_PATH: Path = DATA_PROCESSED_DIR / "cleaned_transactions.csv"
KMEANS_MODEL_PATH: Path = MODELS_DIR / "kmeans_segmentation.joblib"
CLV_MODEL_PATH: Path = MODELS_DIR / "clv_model.joblib"
CHURN_MODEL_PATH: Path = MODELS_DIR / "churn_model.joblib"

SUPPORTED_DATA_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}
IGNORED_FILENAMES = {".gitkeep", "README.md"}

# Genuine public dataset attribution (UCI Machine Learning Repository).
UCI_DATASET_INFO: Dict[str, str] = {
    "name": "Online Retail (UCI ML Repository, ID: 352)",
    "author": "Dr. Daqing Chen, School of Engineering, London South Bank University",
    "year": "2015",
    "license": "CC BY 4.0",
    "doi": "https://doi.org/10.24432/C5BW33",
    "landing_url": "https://archive.ics.uci.edu/dataset/352/online+retail",
    "download_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx",
    "local_filename": "online_retail_uci.xlsx",
    "cached_parquet": "online_retail_uci.parquet",
    "citation": (
        "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5BW33"
    ),
    "description": (
        "Genuine transnational dataset containing transactions occurring between "
        "01/12/2010 and 09/12/2011 for a UK-based registered non-store online retail business."
    ),
}

# Brand palette (Light theme with navy blue & purple accents).
THEME_COLORS: Dict[str, str] = {
    "navy": "#0F172A",
    "royal_navy": "#1E3A8A",
    "blue": "#2563EB",
    "purple": "#7C3AED",
    "violet_soft": "#EDE9FE",
    "indigo": "#4F46E5",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "rose": "#E11D48",
    "slate": "#475569",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
}

PROJECT_TITLE = (
    "Customer Behaviour Analysis Using Data Mining Techniques "
    "with AI-Driven Recommendations"
)
PROJECT_SHORT_TITLE = "Customer Behaviour Analytics"


def ensure_directories() -> None:
    """Ensure required project directories exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        BACKUPS_DIR,
        NOTEBOOKS_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        LOGS_DIR,
        SCREENSHOTS_DIR,
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def list_directory_files(directory: Path, allowed_extensions: set | None = None) -> List[str]:
    """Return sorted filenames in a directory, ignoring placeholder files.

    Raises RuntimeError with a friendly message if the path cannot be read.
    """
    try:
        if not directory.exists() or not directory.is_dir():
            return []

        files: List[str] = []
        for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.name in IGNORED_FILENAMES:
                continue
            if allowed_extensions is not None and entry.suffix.lower() not in allowed_extensions:
                continue
            files.append(entry.name)
        return files
    except OSError as exc:
        raise RuntimeError(f"Unable to read directory '{directory}': {exc}") from exc


def get_sqlite_status(db_path: Path = DB_PATH) -> Dict[str, object]:
    """Check whether the local SQLite database exists and report table row counts safely."""
    status: Dict[str, object] = {
        "exists": False,
        "path": str(db_path),
        "tables": [],
        "row_counts": {},
        "error": None,
    }
    try:
        if not db_path.exists():
            return status

        status["exists"] = True
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            )
            tables = [row[0] for row in cursor.fetchall()]
            status["tables"] = tables
            counts: Dict[str, int] = {}
            for table in tables:
                safe_table = table.replace('"', '""')
                cnt = conn.execute(f'SELECT COUNT(*) FROM "{safe_table}"').fetchone()
                counts[table] = int(cnt[0]) if cnt else 0
            status["row_counts"] = counts
    except (sqlite3.Error, OSError) as exc:
        status["error"] = f"Database check failed: {exc}"
    return status


def get_workspace_status() -> Dict[str, object]:
    """Collect real-time readiness information about project directories and storage."""
    status: Dict[str, object] = {
        "raw_files": [],
        "processed_files": [],
        "model_files": [],
        "output_files": [],
        "database": get_sqlite_status(),
        "errors": [],
    }

    checks = [
        ("raw_files", DATA_RAW_DIR, SUPPORTED_DATA_EXTENSIONS),
        ("processed_files", DATA_PROCESSED_DIR, SUPPORTED_DATA_EXTENSIONS),
        ("model_files", MODELS_DIR, None),
        ("output_files", OUTPUTS_DIR, None),
    ]

    for key, directory, extensions in checks:
        try:
            status[key] = list_directory_files(directory, extensions)
        except RuntimeError as exc:
            status["errors"].append(str(exc))

    return status
