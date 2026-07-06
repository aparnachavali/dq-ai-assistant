"""
PII / PHI risk detection.

Combines column-name heuristics with regex pattern matching on sample values
to flag columns likely to contain sensitive personal or health information.
"""
from __future__ import annotations

import re
import pandas as pd
from typing import Any


# Column-name patterns that commonly indicate sensitive data.
COLUMN_NAME_PATTERNS: dict[str, list[str]] = {
    "SSN": [r"\bssn\b", r"social.?security"],
    "EMAIL": [r"\bemail\b", r"e.?mail"],
    "PHONE": [r"\bphone\b", r"mobile", r"telephone"],
    "NAME": [r"\bfirst.?name\b", r"\blast.?name\b", r"\bfull.?name\b", r"^name$"],
    "DOB": [r"\bdob\b", r"date.?of.?birth", r"birth.?date"],
    "ADDRESS": [r"\baddress\b", r"street", r"\bzip\b", r"postal"],
    "MRN": [r"\bmrn\b", r"medical.?record", r"patient.?id", r"member.?id"],
    "DIAGNOSIS": [r"diagnosis", r"icd", r"condition"],
    "CREDIT_CARD": [r"credit.?card", r"cc.?number", r"\bccn\b"],
    "IP_ADDRESS": [r"ip.?address", r"^ip$"],
}

# Regex patterns to match sensitive values inside cells.
VALUE_PATTERNS: dict[str, re.Pattern[str]] = {
    "SSN":         re.compile(r"^\d{3}-\d{2}-\d{4}$"),
    "EMAIL":       re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$"),
    "PHONE":       re.compile(r"^(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$"),
    "CREDIT_CARD": re.compile(r"^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$"),
    "IP_ADDRESS":  re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$"),
    "ZIP":         re.compile(r"^\d{5}(-\d{4})?$"),
}


def _match_column_name(col: str) -> list[str]:
    """Return the PII categories a column name suggests."""
    # Normalize: lowercase and replace underscores/dashes with spaces so
    # word-boundary regex works on names like "member_ssn" or "first-name".
    col_normalized = re.sub(r"[_\-]+", " ", col.lower())
    matched: list[str] = []
    for category, patterns in COLUMN_NAME_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, col_normalized):
                matched.append(category)
                break
    return matched


def _match_value_patterns(series: pd.Series, sample_size: int = 100) -> dict[str, float]:
    """
    Check what fraction of non-null values in a sample match sensitive patterns.

    Returns { category: match_rate } for categories with any matches.
    """
    non_null = series.dropna().astype(str)
    if len(non_null) == 0:
        return {}

    sample = non_null.sample(min(sample_size, len(non_null)), random_state=42)
    total = len(sample)
    results: dict[str, float] = {}

    for category, pattern in VALUE_PATTERNS.items():
        matches = sample.apply(lambda x: bool(pattern.match(x))).sum()
        rate = matches / total
        if rate > 0.5:  # More than half the sample matches the pattern.
            results[category] = round(rate, 2)

    return results


def detect_pii_phi(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Scan a dataframe for PII/PHI risk indicators.

    Returns a list of findings, each with column, category, confidence,
    and the reason it was flagged.
    """
    findings: list[dict[str, Any]] = []

    for col in df.columns:
        name_matches = _match_column_name(col)
        value_matches = _match_value_patterns(df[col])

        # Column-name match is high confidence.
        for category in name_matches:
            findings.append({
                "column": col,
                "category": category,
                "confidence": "high",
                "reason": f"Column name matches {category.lower()} pattern",
            })

        # Value-pattern match is medium confidence unless the name also matched.
        for category, rate in value_matches.items():
            already_flagged = any(
                f["column"] == col and f["category"] == category for f in findings
            )
            if not already_flagged:
                findings.append({
                    "column": col,
                    "category": category,
                    "confidence": "medium",
                    "reason": f"{int(rate * 100)}% of sampled values match {category.lower()} format",
                })

    return findings
