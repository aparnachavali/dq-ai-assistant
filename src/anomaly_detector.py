"""
Statistical anomaly detection.

Uses IQR-based outlier detection for numeric columns and unusual-category
detection for categorical columns.
"""
from __future__ import annotations

import pandas as pd
from typing import Any


def _numeric_outliers_iqr(series: pd.Series) -> dict[str, Any]:
    """Detect outliers using the IQR (Tukey) method."""
    non_null = series.dropna()
    if len(non_null) < 4:
        return {"outlier_count": 0, "outlier_pct": 0.0}

    q1 = non_null.quantile(0.25)
    q3 = non_null.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = non_null[(non_null < lower_bound) | (non_null > upper_bound)]

    return {
        "outlier_count": int(len(outliers)),
        "outlier_pct": round(float(len(outliers) / len(non_null) * 100), 2),
        "lower_bound": round(float(lower_bound), 4),
        "upper_bound": round(float(upper_bound), 4),
        "q1": round(float(q1), 4),
        "q3": round(float(q3), 4),
        "sample_outliers": [float(x) for x in outliers.head(5).tolist()],
    }


def _categorical_rare_values(series: pd.Series, rare_threshold: float = 0.01) -> dict[str, Any]:
    """Flag categorical values that appear in fewer than rare_threshold of rows."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return {"rare_count": 0}

    value_counts = non_null.value_counts(normalize=True)
    rare = value_counts[value_counts < rare_threshold]

    return {
        "rare_count": int(len(rare)),
        "rare_values_sample": rare.head(5).to_dict(),
    }


def detect_anomalies(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """
    Run anomaly detection across all columns.

    Returns { column_name: anomaly_stats }.
    """
    results: dict[str, dict[str, Any]] = {}

    for col in df.columns:
        series = df[col]

        if pd.api.types.is_numeric_dtype(series):
            results[col] = {
                "type": "numeric",
                **_numeric_outliers_iqr(series),
            }
        elif pd.api.types.is_object_dtype(series):
            # Only treat as categorical if cardinality is reasonable.
            if series.nunique(dropna=True) <= max(50, len(series) // 100):
                results[col] = {
                    "type": "categorical",
                    **_categorical_rare_values(series),
                }

    return results
