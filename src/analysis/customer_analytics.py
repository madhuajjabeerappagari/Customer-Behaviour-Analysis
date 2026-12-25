"""Module 2: Customer Analytics & Purchasing Behaviour Calculations.

Every metric is derived directly from cleaned, validated transaction data.
"""

from typing import Dict

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger("cba.analytics")


def _ensure_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot compute analytics.")
    work = df.copy()
    if "invoice_date" in work.columns and not pd.api.types.is_datetime64_any_dtype(
        work["invoice_date"]
    ):
        work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    if "total_price" not in work.columns:
        work["total_price"] = work["quantity"] * work["unit_price"]
    return work


def compute_kpis(df: pd.DataFrame) -> Dict[str, float | int | str]:
    """Compute core customer & revenue KPIs from validated transactions."""
    work = _ensure_df(df)

    total_customers = int(work["customer_id"].nunique())
    total_transactions = int(work["invoice_no"].nunique())
    total_line_items = int(len(work))
    total_units = int(work["quantity"].sum())
    total_revenue = float(work["total_price"].sum())
    total_products = int(work["description"].nunique())

    order_totals = work.groupby("invoice_no")["total_price"].sum()
    avg_order_value = float(order_totals.mean()) if not order_totals.empty else 0.0
    median_order_value = float(order_totals.median()) if not order_totals.empty else 0.0
    avg_basket_size = (
        float(work.groupby("invoice_no")["quantity"].sum().mean())
        if total_transactions > 0
        else 0.0
    )
    purchase_frequency = (
        float(total_transactions / total_customers) if total_customers > 0 else 0.0
    )
    revenue_per_customer = (
        float(total_revenue / total_customers) if total_customers > 0 else 0.0
    )

    date_min = work["invoice_date"].min()
    date_max = work["invoice_date"].max()

    return {
        "total_customers": total_customers,
        "total_transactions": total_transactions,
        "total_line_items": total_line_items,
        "total_units": total_units,
        "total_products": total_products,
        "total_revenue": round(total_revenue, 2),
        "avg_order_value": round(avg_order_value, 2),
        "median_order_value": round(median_order_value, 2),
        "avg_basket_size": round(avg_basket_size, 2),
        "purchase_frequency": round(purchase_frequency, 2),
        "revenue_per_customer": round(revenue_per_customer, 2),
        "date_min": date_min.strftime("%Y-%m-%d") if pd.notna(date_min) else "N/A",
        "date_max": date_max.strftime("%Y-%m-%d") if pd.notna(date_max) else "N/A",
    }


def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly revenue, orders, active customers, and AOV."""
    work = _ensure_df(df)
    work["year_month"] = work["invoice_date"].dt.to_period("M").astype(str)

    monthly = (
        work.groupby("year_month", as_index=False)
        .agg(
            revenue=("total_price", "sum"),
            orders=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
            units=("quantity", "sum"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly["avg_order_value"] = np.where(
        monthly["orders"] > 0, monthly["revenue"] / monthly["orders"], 0.0
    )
    monthly["revenue_mom_pct"] = monthly["revenue"].pct_change() * 100.0
    return monthly


def compute_purchase_frequency_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return customer order-count distribution for purchase frequency analysis."""
    work = _ensure_df(df)
    orders_per_cust = work.groupby("customer_id")["invoice_no"].nunique()
    buckets = pd.cut(
        orders_per_cust,
        bins=[0, 1, 2, 3, 5, 10, 20, float("inf")],
        labels=["1 order", "2 orders", "3 orders", "4–5 orders", "6–10 orders", "11–20 orders", "21+ orders"],
    )
    dist = (
        buckets.value_counts(sort=False)
        .rename_axis("frequency_bucket")
        .reset_index(name="customer_count")
    )
    total = dist["customer_count"].sum()
    dist["customer_pct"] = (dist["customer_count"] / total * 100.0) if total > 0 else 0.0
    return dist


def compute_repeat_vs_onetime(df: pd.DataFrame) -> pd.DataFrame:
    """Compare one-time buyers against repeat customers by count and revenue."""
    work = _ensure_df(df)
    cust_summary = work.groupby("customer_id", as_index=False).agg(
        orders=("invoice_no", "nunique"),
        revenue=("total_price", "sum"),
    )
    cust_summary["buyer_type"] = np.where(
        cust_summary["orders"] > 1, "Repeat Customers", "One-Time Customers"
    )
    agg = (
        cust_summary.groupby("buyer_type", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            revenue=("revenue", "sum"),
            total_orders=("orders", "sum"),
            avg_spend=("revenue", "mean"),
        )
    )
    total_cust = agg["customers"].sum()
    total_rev = agg["revenue"].sum()
    agg["customer_pct"] = (agg["customers"] / total_cust * 100.0) if total_cust > 0 else 0.0
    agg["revenue_pct"] = (agg["revenue"] / total_rev * 100.0) if total_rev > 0 else 0.0
    return agg


def compute_top_products(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top N products by revenue with units, orders, and average price."""
    work = _ensure_df(df)
    products = (
        work.groupby("description", as_index=False)
        .agg(
            revenue=("total_price", "sum"),
            units_sold=("quantity", "sum"),
            orders=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
            avg_unit_price=("unit_price", "mean"),
        )
        .sort_values("revenue", ascending=False)
        .head(int(top_n))
        .reset_index(drop=True)
    )
    return products


def compute_country_revenue(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top N countries/regions by revenue."""
    work = _ensure_df(df)
    if "country" not in work.columns:
        return pd.DataFrame(columns=["country", "revenue", "orders", "customers", "revenue_pct"])
    countries = (
        work.groupby("country", as_index=False)
        .agg(
            revenue=("total_price", "sum"),
            orders=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = countries["revenue"].sum()
    countries["revenue_pct"] = (countries["revenue"] / total_rev * 100.0) if total_rev > 0 else 0.0
    return countries.head(int(top_n))


def compute_top_customers(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Return highest-value customers ranked by cumulative spend."""
    work = _ensure_df(df)
    customers = (
        work.groupby("customer_id", as_index=False)
        .agg(
            country=("country", "first"),
            orders=("invoice_no", "nunique"),
            units=("quantity", "sum"),
            total_spend=("total_price", "sum"),
            avg_order_value=("total_price", "sum"),
            last_purchase=("invoice_date", "max"),
        )
        .sort_values("total_spend", ascending=False)
        .head(int(top_n))
        .reset_index(drop=True)
    )
    customers["avg_order_value"] = np.where(
        customers["orders"] > 0, customers["total_spend"] / customers["orders"], 0.0
    )
    return customers


def compute_order_day_hour_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Compute distinct order counts by day-of-week and hour-of-day."""
    work = _ensure_df(df)
    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    work["day_name"] = work["invoice_date"].dt.day_name()
    work["hour"] = work["invoice_date"].dt.hour
    pivot = (
        work.groupby(["day_name", "hour"])["invoice_no"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=day_order, fill_value=0)
    )
    return pivot


def compute_customer_behaviour_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-customer behavioural feature table (orders, spend, lifespan, basket)."""
    work = _ensure_df(df)
    cust = (
        work.groupby("customer_id", as_index=False)
        .agg(
            country=("country", "first"),
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            total_orders=("invoice_no", "nunique"),
            unique_products=("description", "nunique"),
            total_units=("quantity", "sum"),
            total_spend=("total_price", "sum"),
        )
    )
    cust["avg_order_value"] = np.where(
        cust["total_orders"] > 0, cust["total_spend"] / cust["total_orders"], 0.0
    )
    cust["avg_units_per_order"] = np.where(
        cust["total_orders"] > 0, cust["total_units"] / cust["total_orders"], 0.0
    )
    cust["lifespan_days"] = (cust["last_purchase"] - cust["first_purchase"]).dt.days
    return cust.sort_values("total_spend", ascending=False).reset_index(drop=True)
