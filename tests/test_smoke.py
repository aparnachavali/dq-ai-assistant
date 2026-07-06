"""Basic smoke tests for the profiler."""
from __future__ import annotations

import pandas as pd
import pytest

from src.profiler import profile_dataframe
from src.pii_detector import detect_pii_phi
from src.anomaly_detector import detect_anomalies


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id": range(100),
        "email": [f"user{i}@example.com" for i in range(100)],
        "score": [i * 1.5 for i in range(100)] + [],
        "category": ["A", "B", "C"] * 33 + ["A"],
    })


def test_profiler_returns_expected_shape(sample_df: pd.DataFrame) -> None:
    profile = profile_dataframe(sample_df)
    assert profile["row_count"] == 100
    assert profile["column_count"] == 4
    assert set(profile["columns"].keys()) == {"id", "email", "score", "category"}


def test_profiler_computes_numeric_stats(sample_df: pd.DataFrame) -> None:
    profile = profile_dataframe(sample_df)
    score_col = profile["columns"]["score"]
    assert "min" in score_col
    assert "max" in score_col
    assert score_col["min"] == 0.0


def test_pii_detector_flags_email(sample_df: pd.DataFrame) -> None:
    findings = detect_pii_phi(sample_df)
    categories = {f["category"] for f in findings if f["column"] == "email"}
    assert "EMAIL" in categories


def test_anomaly_detector_runs(sample_df: pd.DataFrame) -> None:
    result = detect_anomalies(sample_df)
    assert "score" in result
    assert result["score"]["type"] == "numeric"
