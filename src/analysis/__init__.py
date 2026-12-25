"""Customer analytics, RFM, Cohort, Anomaly Detection & BI Assistant modules."""

from src.analysis.anomaly_detection import (
    AnomalyDetectionResult,
    detect_revenue_and_transaction_anomalies,
)
from src.analysis.bi_assistant import (
    PRESET_QUESTIONS,
    answer_business_question,
)
from src.analysis.cohort_analysis import (
    CohortAnalysisResult,
    compute_cohort_analysis,
)
from src.analysis.customer_analytics import (
    compute_country_revenue,
    compute_customer_behaviour_summary,
    compute_kpis,
    compute_monthly_trends,
    compute_order_day_hour_heatmap,
    compute_purchase_frequency_distribution,
    compute_repeat_vs_onetime,
    compute_top_customers,
    compute_top_products,
)
from src.analysis.rfm_analysis import (
    RFM_SEGMENT_COLORS,
    compute_loyalty_metrics,
    compute_rfm,
    compute_rfm_segment_summary,
)

__all__ = [
    "AnomalyDetectionResult",
    "CohortAnalysisResult",
    "PRESET_QUESTIONS",
    "RFM_SEGMENT_COLORS",
    "answer_business_question",
    "compute_cohort_analysis",
    "compute_country_revenue",
    "compute_customer_behaviour_summary",
    "compute_kpis",
    "compute_loyalty_metrics",
    "compute_monthly_trends",
    "compute_order_day_hour_heatmap",
    "compute_purchase_frequency_distribution",
    "compute_repeat_vs_onetime",
    "compute_rfm",
    "compute_rfm_segment_summary",
    "compute_top_customers",
    "compute_top_products",
    "detect_revenue_and_transaction_anomalies",
]
