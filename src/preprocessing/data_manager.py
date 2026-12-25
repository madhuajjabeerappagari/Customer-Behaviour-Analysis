"""Dataset management: loading, validation, cleaning, and genuine UCI dataset loader.

Supports CSV, Excel (.xlsx/.xls), and Parquet formats with smart column mapping,
transparent cleaning statistics, and full exception handling & logging.
"""

from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re

import numpy as np
import pandas as pd
import requests

from src.config import (
    CLEANED_CSV_PATH,
    CLEANED_PARQUET_PATH,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    UCI_DATASET_INFO,
)
from src.logger import get_logger

logger = get_logger("cba.preprocessing")

REQUIRED_COLUMNS = [
    "invoice_no",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
]

OPTIONAL_COLUMNS = ["stock_code", "country"]
CANONICAL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

COLUMN_ALIASES: Dict[str, List[str]] = {
    "invoice_no": [
        "invoiceno",
        "invoice_no",
        "invoice",
        "orderid",
        "order_id",
        "transactionid",
        "transaction_id",
        "billno",
        "receiptno",
    ],
    "stock_code": [
        "stockcode",
        "stock_code",
        "sku",
        "productid",
        "product_id",
        "itemcode",
        "item_code",
    ],
    "description": [
        "description",
        "product",
        "productname",
        "product_name",
        "item",
        "itemname",
        "item_name",
    ],
    "quantity": ["quantity", "qty", "units", "count", "item_qty"],
    "invoice_date": [
        "invoicedate",
        "invoice_date",
        "orderdate",
        "order_date",
        "transactiondate",
        "transaction_date",
        "date",
        "timestamp",
        "purchasedate",
    ],
    "unit_price": [
        "unitprice",
        "unit_price",
        "price",
        "itemprice",
        "item_price",
        "rate",
        "amount_per_unit",
    ],
    "customer_id": [
        "customerid",
        "customer_id",
        "custid",
        "cust_id",
        "userid",
        "user_id",
        "clientid",
        "client_id",
        "memberid",
    ],
    "country": ["country", "region", "market", "nation", "location"],
}

NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "D",
    "CRUK",
    "S",
    "AMAZONFEE",
    "PADS",
    "C2",
    "B",
}


@dataclass
class CleaningReport:
    """Transparent audit trail summarizing every cleaning operation performed."""

    dataset_name: str
    raw_rows: int
    cleaned_rows: int
    duplicates_removed: int = 0
    missing_customer_id_removed: int = 0
    cancelled_invoices_removed: int = 0
    invalid_dates_removed: int = 0
    invalid_quantity_removed: int = 0
    invalid_price_removed: int = 0
    missing_description_removed: int = 0
    non_product_codes_removed: int = 0
    unique_customers: int = 0
    unique_invoices: int = 0
    unique_products: int = 0
    date_min: str = ""
    date_max: str = ""
    total_revenue: float = 0.0
    warnings: List[str] = field(default_factory=list)

    @property
    def total_removed(self) -> int:
        return self.raw_rows - self.cleaned_rows

    @property
    def retention_rate(self) -> float:
        return (self.cleaned_rows / self.raw_rows * 100.0) if self.raw_rows > 0 else 0.0

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["total_removed"] = self.total_removed
        data["retention_rate"] = round(self.retention_rate, 2)
        return data


def _normalize_col_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def auto_map_columns(columns: List[str]) -> Dict[str, Optional[str]]:
    """Suggest canonical column mappings from arbitrary dataset headers."""
    normalized_map = {_normalize_col_name(col): col for col in columns}
    mapping: Dict[str, Optional[str]] = {}
    used_sources: set[str] = set()

    for canonical, aliases in COLUMN_ALIASES.items():
        matched: Optional[str] = None
        for alias in aliases:
            key = _normalize_col_name(alias)
            if key in normalized_map and normalized_map[key] not in used_sources:
                matched = normalized_map[key]
                used_sources.add(matched)
                break
        mapping[canonical] = matched
    return mapping


def load_dataset_from_path(path: Path | str) -> pd.DataFrame:
    """Load CSV, Excel (.xlsx/.xls), or Parquet file safely into a DataFrame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = file_path.suffix.lower()
    logger.info("Loading dataset from %s (ext=%s)", file_path.name, ext)

    try:
        if ext == ".csv":
            try:
                return pd.read_csv(file_path, encoding="utf-8", low_memory=False)
            except UnicodeDecodeError:
                return pd.read_csv(file_path, encoding="latin1", low_memory=False)
        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(file_path)
        if ext == ".parquet":
            return pd.read_parquet(file_path)
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: CSV, Excel (.xlsx/.xls), Parquet."
        )
    except Exception as exc:
        logger.error("Failed to load dataset %s: %s", file_path, exc)
        raise RuntimeError(f"Could not read '{file_path.name}': {exc}") from exc


def load_dataset_from_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load an uploaded Streamlit file buffer safely by extension."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    buffer = BytesIO(file_bytes)
    logger.info("Loading uploaded dataset '%s' (%d bytes)", filename, len(file_bytes))

    try:
        if ext == ".csv":
            try:
                return pd.read_csv(buffer, encoding="utf-8", low_memory=False)
            except UnicodeDecodeError:
                buffer.seek(0)
                return pd.read_csv(buffer, encoding="latin1", low_memory=False)
        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(buffer)
        if ext == ".parquet":
            return pd.read_parquet(buffer)
        raise ValueError(
            f"Unsupported file format '{ext}'. Upload a CSV, Excel (.xlsx/.xls), or Parquet file."
        )
    except Exception as exc:
        logger.error("Failed to parse uploaded file '%s': %s", filename, exc)
        raise RuntimeError(f"Could not parse '{filename}': {exc}") from exc


def validate_mapped_dataframe(
    df: pd.DataFrame,
    column_mapping: Dict[str, Optional[str]],
) -> List[str]:
    """Validate that required columns are mapped, present, and non-empty."""
    errors: List[str] = []
    if df is None or df.empty:
        return ["The dataset contains zero rows."]

    missing_required = [
        col for col in REQUIRED_COLUMNS if not column_mapping.get(col)
    ]
    if missing_required:
        errors.append(
            "Missing required column mappings: " + ", ".join(missing_required)
        )

    for canonical, source_col in column_mapping.items():
        if source_col and source_col not in df.columns:
            errors.append(
                f"Mapped column '{source_col}' for '{canonical}' was not found in dataset."
            )

    if not errors:
        qty_col = column_mapping["quantity"]
        price_col = column_mapping["unit_price"]
        if qty_col and pd.to_numeric(df[qty_col], errors="coerce").notna().sum() == 0:
            errors.append(f"Quantity column '{qty_col}' contains no numeric values.")
        if price_col and pd.to_numeric(df[price_col], errors="coerce").notna().sum() == 0:
            errors.append(f"Unit price column '{price_col}' contains no numeric values.")

    return errors


def _clean_customer_id_series(series: pd.Series) -> pd.Series:
    """Normalize customer IDs cleanly (handles float-encoded IDs like 17850.0)."""
    cleaned = series.copy()
    mask_notna = cleaned.notna()
    str_vals = cleaned[mask_notna].astype(str).str.strip()
    # Strip trailing ".0" from numeric IDs parsed as float.
    str_vals = str_vals.str.replace(r"\.0+$", "", regex=True)
    str_vals = str_vals.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NULL": np.nan})
    result = pd.Series(pd.NA, index=series.index, dtype="object")
    result.loc[mask_notna] = str_vals
    return result


def clean_transactions(
    df: pd.DataFrame,
    column_mapping: Optional[Dict[str, Optional[str]]] = None,
    dataset_name: str = "uploaded_dataset",
    remove_non_product_codes: bool = True,
    remove_duplicates: bool = True,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Validate and clean raw retail transaction data with a complete audit trail.

    Returns:
        Tuple of (cleaned_dataframe, CleaningReport)
    """
    if df is None or df.empty:
        raise ValueError("Cannot clean an empty dataset.")

    mapping = column_mapping or auto_map_columns(list(df.columns))
    validation_errors = validate_mapped_dataframe(df, mapping)
    if validation_errors:
        raise ValueError(" | ".join(validation_errors))

    raw_rows = int(len(df))
    report = CleaningReport(dataset_name=dataset_name, raw_rows=raw_rows, cleaned_rows=0)

    # Rename mapped columns to canonical names.
    rename_map = {src: dst for dst, src in mapping.items() if src is not None}
    work = df[list(rename_map.keys())].rename(columns=rename_map).copy()

    if "stock_code" not in work.columns:
        work["stock_code"] = ""
    if "country" not in work.columns:
        work["country"] = "Unknown"

    # 1. Exact duplicates
    if remove_duplicates:
        before = len(work)
        work = work.drop_duplicates()
        report.duplicates_removed = int(before - len(work))

    # 2. Missing customer IDs
    work["customer_id"] = _clean_customer_id_series(work["customer_id"])
    before = len(work)
    work = work.dropna(subset=["customer_id"])
    work["customer_id"] = work["customer_id"].astype(str)
    report.missing_customer_id_removed = int(before - len(work))

    # 3. Cancelled invoices (e.g., InvoiceNo starting with 'C' in UCI Online Retail)
    work["invoice_no"] = work["invoice_no"].astype(str).str.strip()
    cancelled_mask = work["invoice_no"].str.upper().str.startswith("C")
    report.cancelled_invoices_removed = int(cancelled_mask.sum())
    work = work.loc[~cancelled_mask].copy()

    # 4. Invalid dates
    work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    before = len(work)
    work = work.dropna(subset=["invoice_date"])
    report.invalid_dates_removed = int(before - len(work))

    # 5. Invalid quantities (non-numeric or <= 0)
    work["quantity"] = pd.to_numeric(work["quantity"], errors="coerce")
    before = len(work)
    work = work.loc[work["quantity"].notna() & (work["quantity"] > 0)].copy()
    work["quantity"] = work["quantity"].round().astype("int64")
    report.invalid_quantity_removed = int(before - len(work))

    # 6. Invalid unit prices (non-numeric or <= 0)
    work["unit_price"] = pd.to_numeric(work["unit_price"], errors="coerce")
    before = len(work)
    work = work.loc[work["unit_price"].notna() & (work["unit_price"] > 0)].copy()
    work["unit_price"] = work["unit_price"].astype(float)
    report.invalid_price_removed = int(before - len(work))

    # 7. Clean product descriptions
    work["description"] = (
        work["description"]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    blank_desc_mask = work["description"].isin(["", "nan", "None", "NULL"])
    report.missing_description_removed = int(blank_desc_mask.sum())
    work = work.loc[~blank_desc_mask].copy()

    # 8. Optional non-product fee/adjustment codes
    work["stock_code"] = work["stock_code"].fillna("").astype(str).str.strip()
    if remove_non_product_codes:
        non_prod_mask = work["stock_code"].str.upper().isin(NON_PRODUCT_CODES)
        report.non_product_codes_removed = int(non_prod_mask.sum())
        work = work.loc[~non_prod_mask].copy()

    # 9. Clean country & compute line-item revenue
    work["country"] = (
        work["country"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    )
    work["total_price"] = (work["quantity"] * work["unit_price"]).round(4)

    # Order columns consistently and reset index.
    final_cols = [
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "total_price",
        "customer_id",
        "country",
    ]
    work = work[final_cols].sort_values("invoice_date").reset_index(drop=True)

    # Populate summary stats
    report.cleaned_rows = int(len(work))
    if not work.empty:
        report.unique_customers = int(work["customer_id"].nunique())
        report.unique_invoices = int(work["invoice_no"].nunique())
        report.unique_products = int(work["description"].nunique())
        report.date_min = work["invoice_date"].min().strftime("%Y-%m-%d")
        report.date_max = work["invoice_date"].max().strftime("%Y-%m-%d")
        report.total_revenue = round(float(work["total_price"].sum()), 2)
    else:
        report.warnings.append("No valid transactions remained after cleaning rules.")

    logger.info(
        "Cleaned dataset '%s': %d -> %d rows (%.1f%% retained), %d customers, revenue=%.2f",
        dataset_name,
        report.raw_rows,
        report.cleaned_rows,
        report.retention_rate,
        report.unique_customers,
        report.total_revenue,
    )
    return work, report


def save_cleaned_dataset(
    df: pd.DataFrame,
    parquet_path: Path = CLEANED_PARQUET_PATH,
    csv_path: Path = CLEANED_CSV_PATH,
) -> Tuple[Path, Path]:
    """Persist cleaned dataset to Parquet (fast reload) and CSV (portable)."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    logger.info("Saved cleaned dataset to %s and %s", parquet_path.name, csv_path.name)
    return parquet_path, csv_path


def download_uci_online_retail(force: bool = False) -> Path:
    """Download the genuine UCI Online Retail dataset (ID: 352, CC BY 4.0)."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    excel_path = DATA_RAW_DIR / UCI_DATASET_INFO["local_filename"]

    if excel_path.exists() and excel_path.stat().st_size > 1_000_000 and not force:
        return excel_path

    url = UCI_DATASET_INFO["download_url"]
    logger.info("Downloading genuine UCI Online Retail dataset from %s", url)
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        excel_path.write_bytes(response.content)
        logger.info("Downloaded %d bytes to %s", excel_path.stat().st_size, excel_path)
        return excel_path
    except requests.RequestException as exc:
        logger.error("Failed to download UCI dataset: %s", exc)
        raise RuntimeError(
            f"Unable to download UCI Online Retail dataset: {exc}. "
            "Check your internet connection or upload the file manually."
        ) from exc


def load_uci_online_retail(download_if_missing: bool = True) -> pd.DataFrame:
    """Load genuine UCI Online Retail dataset, using a local Parquet cache for speed."""
    excel_path = DATA_RAW_DIR / UCI_DATASET_INFO["local_filename"]
    cache_path = DATA_RAW_DIR / UCI_DATASET_INFO["cached_parquet"]

    if cache_path.exists():
        logger.info("Loading cached genuine UCI dataset from %s", cache_path.name)
        return pd.read_parquet(cache_path)

    if not excel_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(
                f"UCI Online Retail dataset not found at {excel_path}."
            )
        download_uci_online_retail()

    df = load_dataset_from_path(excel_path)
    # Normalize object columns safely for Parquet serialization.
    for col in ["InvoiceNo", "StockCode", "Description", "Country"]:
        if col in df.columns:
            df[col] = df[col].astype("string")
    df.to_parquet(cache_path, index=False)
    logger.info("Cached genuine UCI dataset to %s (%d rows)", cache_path.name, len(df))
    return df
