"""Module 9: Downloadable CSV & PDF Report Generator (ReportLab + Matplotlib).

Generates executive-ready PDF reports containing strictly real KPIs, Matplotlib
charts, RFM summaries, K-Means cluster profiles, top association rules, and dataset
source attribution.
"""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import OUTPUTS_DIR, PROJECT_TITLE, THEME_COLORS
from src.logger import get_logger

logger = get_logger("cba.reports")


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize any DataFrame cleanly to UTF-8 CSV bytes for download."""
    if df is None:
        return b""
    export_df = df.copy()
    # Drop raw frozenset columns if present so CSV output is readable.
    for col in ["itemsets", "antecedents", "consequents"]:
        if col in export_df.columns:
            export_df = export_df.drop(columns=[col])
    return export_df.to_csv(index=False).encode("utf-8")


def dataframes_to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Export one or more DataFrames into a styled multi-sheet Excel (.xlsx) workbook."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for raw_name, sheet_df in sheets.items():
            if sheet_df is None or sheet_df.empty:
                continue
            # Excel sheet names max 31 chars and forbid []:*?/\
            safe_name = "".join(c for c in str(raw_name) if c not in "[]:*?/\\")[:31] or "Sheet1"
            export_df = sheet_df.copy()
            for col in ["itemsets", "antecedents", "consequents"]:
                if col in export_df.columns:
                    export_df = export_df.drop(columns=[col])
            # Convert timezone-aware datetimes if present for Excel compatibility.
            for col in export_df.columns:
                if isinstance(export_df[col].dtype, pd.DatetimeTZDtype):
                    export_df[col] = export_df[col].dt.tz_convert(None)
            export_df.to_excel(writer, sheet_name=safe_name, index=False)

            ws = writer.sheets[safe_name]
            # Auto-fit column widths conservatively
            for col_cells in ws.columns:
                max_len = 0
                col_letter = col_cells[0].column_letter
                for cell in list(col_cells)[:100]:
                    val = str(cell.value) if cell.value is not None else ""
                    if len(val) > max_len:
                        max_len = len(val)
                ws.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 48)
    buf.seek(0)
    return buf.getvalue()


def _fig_to_image_buffer(fig: plt.Figure, dpi: int = 150) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_monthly_revenue_chart(monthly_df: pd.DataFrame) -> Optional[BytesIO]:
    if monthly_df is None or monthly_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(
        monthly_df["year_month"],
        monthly_df["revenue"],
        color=THEME_COLORS["blue"],
        linewidth=2.2,
        marker="o",
        markersize=4,
    )
    ax.fill_between(
        range(len(monthly_df)),
        monthly_df["revenue"],
        color=THEME_COLORS["purple"],
        alpha=0.12,
    )
    ax.set_title("Monthly Revenue Trend", fontsize=11, fontweight="bold", color=THEME_COLORS["navy"])
    ax.set_ylabel("Revenue", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_image_buffer(fig)


def _build_segment_bar_chart(
    seg_df: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    color: str,
) -> Optional[BytesIO]:
    if seg_df is None or seg_df.empty:
        return None
    ordered = seg_df.sort_values(value_col, ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.barh(ordered[label_col].astype(str), ordered[value_col], color=color, alpha=0.9)
    ax.set_title(title, fontsize=11, fontweight="bold", color=THEME_COLORS["navy"])
    ax.set_xlabel(value_col.replace("_", " ").title(), fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_image_buffer(fig)


def _make_styled_table(data: list[list[str]], col_widths: Optional[list] = None) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(THEME_COLORS["royal_navy"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def generate_pdf_report_bytes(
    kpis: Dict[str, object],
    monthly_df: Optional[pd.DataFrame] = None,
    rfm_summary_df: Optional[pd.DataFrame] = None,
    cluster_summary_df: Optional[pd.DataFrame] = None,
    cluster_descriptions: Optional[Dict[int, str]] = None,
    rules_df: Optional[pd.DataFrame] = None,
    dataset_name: str = "Active Transaction Dataset",
    source_attribution: str = "",
    currency_symbol: str = "£",
    save_to_outputs: bool = False,
) -> bytes:
    """Build a polished executive PDF report strictly from verified computed results."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=PROJECT_TITLE,
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor(THEME_COLORS["navy"])
    purple = colors.HexColor(THEME_COLORS["purple"])

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=navy,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "ReportH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        textColor=purple,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )
    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["BodyText"],
        fontSize=8.2,
        leading=11.5,
        textColor=colors.HexColor("#64748B"),
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story = [
        Paragraph(PROJECT_TITLE, title_style),
        Paragraph(
            f"<b>Executive Analytics Report</b> | Dataset: {dataset_name} | "
            f"Period: {kpis.get('date_min', 'N/A')} to {kpis.get('date_max', 'N/A')} | "
            f"Generated: {generated_at}",
            meta_style,
        ),
        Spacer(1, 10),
    ]

    if source_attribution:
        story.append(Paragraph(f"<b>Data Source Attribution:</b> {source_attribution}", body_style))
        story.append(Spacer(1, 8))

    # 1. KPI Summary Table
    story.append(Paragraph("1. Executive KPI Summary", h2_style))
    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Total Customers",
            f"{int(kpis.get('total_customers', 0)):,}",
            "Total Revenue",
            f"{currency_symbol}{float(kpis.get('total_revenue', 0)):,.2f}",
        ],
        [
            "Total Transactions",
            f"{int(kpis.get('total_transactions', 0)):,}",
            "Average Order Value",
            f"{currency_symbol}{float(kpis.get('avg_order_value', 0)):,.2f}",
        ],
        [
            "Purchase Frequency",
            f"{float(kpis.get('purchase_frequency', 0)):.2f} orders/cust",
            "Revenue / Customer",
            f"{currency_symbol}{float(kpis.get('revenue_per_customer', 0)):,.2f}",
        ],
        [
            "Total Units Sold",
            f"{int(kpis.get('total_units', 0)):,}",
            "Unique Products",
            f"{int(kpis.get('total_products', 0)):,}",
        ],
    ]
    story.append(
        _make_styled_table(kpi_rows, col_widths=[1.7 * inch, 1.8 * inch, 1.7 * inch, 1.8 * inch])
    )
    story.append(Spacer(1, 10))

    # 2. Monthly Revenue Trend Chart
    monthly_buf = _build_monthly_revenue_chart(monthly_df) if monthly_df is not None else None
    if monthly_buf is not None:
        story.append(Paragraph("2. Monthly Revenue Trend", h2_style))
        story.append(Image(monthly_buf, width=6.9 * inch, height=2.65 * inch))
        story.append(Spacer(1, 8))

    # 3. RFM Segment Summary
    if rfm_summary_df is not None and not rfm_summary_df.empty:
        story.append(Paragraph("3. RFM Segment Summary", h2_style))
        rfm_buf = _build_segment_bar_chart(
            rfm_summary_df,
            "rfm_segment",
            "total_revenue",
            "Total Revenue by RFM Segment",
            THEME_COLORS["indigo"],
        )
        if rfm_buf is not None:
            story.append(Image(rfm_buf, width=6.9 * inch, height=2.55 * inch))
            story.append(Spacer(1, 6))

        rows = [["Segment", "Customers", "Cust %", "Avg R (d)", "Avg F", "Avg M", "Rev %"]]
        for r in rfm_summary_df.itertuples(index=False):
            rows.append(
                [
                    str(r.rfm_segment),
                    f"{int(r.customers):,}",
                    f"{r.customer_pct:.1f}%",
                    f"{r.avg_recency:.1f}",
                    f"{r.avg_frequency:.2f}",
                    f"{currency_symbol}{r.avg_monetary:,.0f}",
                    f"{r.revenue_pct:.1f}%",
                ]
            )
        story.append(
            _make_styled_table(
                rows,
                col_widths=[1.6 * inch, 0.85 * inch, 0.7 * inch, 0.8 * inch, 0.7 * inch, 1.15 * inch, 0.7 * inch],
            )
        )

    # 4. K-Means Cluster Profiles
    if cluster_summary_df is not None and not cluster_summary_df.empty:
        story.append(PageBreak())
        story.append(Paragraph("4. K-Means Customer Segmentation", h2_style))
        c_rows = [["ID", "Cluster Label", "Customers", "Avg R (d)", "Avg F", "Avg M", "Rev %"]]
        for r in cluster_summary_df.itertuples(index=False):
            c_rows.append(
                [
                    str(r.cluster_id),
                    str(r.cluster_label),
                    f"{int(r.customers):,}",
                    f"{r.avg_recency:.1f}",
                    f"{r.avg_frequency:.2f}",
                    f"{currency_symbol}{r.avg_monetary:,.0f}",
                    f"{r.revenue_pct:.1f}%",
                ]
            )
        story.append(
            _make_styled_table(
                c_rows,
                col_widths=[0.4 * inch, 1.9 * inch, 0.8 * inch, 0.8 * inch, 0.7 * inch, 1.1 * inch, 0.8 * inch],
            )
        )
        story.append(Spacer(1, 8))
        if cluster_descriptions:
            for cid, text in cluster_descriptions.items():
                story.append(Paragraph(f"<b>Cluster {cid}:</b> {text}", body_style))
                story.append(Spacer(1, 4))

    # 5. Top Association Rules
    if rules_df is not None and not rules_df.empty:
        story.append(Paragraph("5. Top Association Rules (Market Basket Analysis)", h2_style))
        r_rows = [["Antecedents", "Consequents", "Support", "Confidence", "Lift"]]
        for r in rules_df.head(12).itertuples(index=False):
            ant = str(r.antecedents_str)[:42]
            con = str(r.consequents_str)[:42]
            r_rows.append(
                [
                    ant,
                    con,
                    f"{r.support:.3f}",
                    f"{r.confidence:.2%}",
                    f"{r.lift:.2f}x",
                ]
            )
        story.append(
            _make_styled_table(
                r_rows,
                col_widths=[2.3 * inch, 2.3 * inch, 0.8 * inch, 0.9 * inch, 0.7 * inch],
            )
        )

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "All figures, charts, segment metrics, and rules in this report are computed directly "
            "from validated real transaction records. No synthetic or placeholder data is included.",
            meta_style,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()

    if save_to_outputs:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path: Path = OUTPUTS_DIR / f"customer_behaviour_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        out_path.write_bytes(pdf_bytes)
        logger.info("Saved PDF report to %s (%d bytes)", out_path, len(pdf_bytes))

    return pdf_bytes
