"""
Dataset profiler.

Generates a compact statistical profile of a DataFrame that can be sent
to an LLM as context for rule generation.
"""
from __future__ import annotations

import pandas as pd
from typing import Any


def profile_dataframe(df: pd.DataFrame, sample_rows: int = 5) -> dict[str, Any]:
    """
    Build a JSON-serializable profile of the dataframe.

    Keeps the payload small enough to fit in an LLM prompt while still
    conveying the shape of the data (types, null rates, ranges, cardinality,
    a few sample values).
    """
    profile: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": {},
        "sample_rows": df.head(sample_rows).to_dict(orient="records"),
    }

    for col in df.columns:
        series = df[col]
        col_profile: dict[str, Any] = {
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "null_pct": round(float(series.isna().mean() * 100), 2),
            "unique_count": int(series.nunique(dropna=True)),
        }

        # Numeric stats
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                col_profile.update({
                    "min": float(non_null.min()),
                    "max": float(non_null.max()),
                    "mean": round(float(non_null.mean()), 4),
                    "median": float(non_null.median()),
                    "std": round(float(non_null.std()), 4) if len(non_null) > 1 else 0.0,
                })

        # String stats (length, top values)
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna().astype(str)
            if len(non_null) > 0:
                lengths = non_null.str.len()
                col_profile.update({
                    "min_length": int(lengths.min()),
                    "max_length": int(lengths.max()),
                    "top_values": non_null.value_counts().head(5).to_dict(),
                })

        # Datetime
        elif pd.api.types.is_datetime64_any_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                col_profile.update({
                    "min_date": str(non_null.min()),
                    "max_date": str(non_null.max()),
                })

        profile["columns"][col] = col_profile

    return profile
