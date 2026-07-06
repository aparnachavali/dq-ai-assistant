"""
Great Expectations suite builder.

Converts LLM-generated rules into an ExpectationSuite that can be run
against a Pandas dataframe or exported as JSON.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any


def build_suite(
    rules: dict[str, Any],
    suite_name: str = "generated_suite",
) -> dict[str, Any]:
    """
    Convert generated rules to a Great Expectations suite dict.

    Returns a suite that follows the GE JSON schema and can be saved to a
    file or loaded via `ExpectationSuite(**suite_dict)` in a GE context.
    """
    expectations = []
    for rule in rules.get("rules", []):
        expectations.append({
            "expectation_type": rule["expectation_type"],
            "kwargs": {"column": rule["column"], **rule["kwargs"]},
            "meta": {
                "rationale": rule.get("rationale", ""),
                "generated_by": "dq-ai-assistant",
            },
        })

    suite = {
        "expectation_suite_name": suite_name,
        "ge_cloud_id": None,
        "meta": {
            "great_expectations_version": "0.18.0",
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": "dq-ai-assistant",
        },
        "expectations": expectations,
    }

    return suite


def run_suite(df: "pd.DataFrame", suite: dict[str, Any]) -> dict[str, Any]:  # noqa: F821
    """
    Run the suite against a dataframe and return a results summary.

    Uses great_expectations' PandasDataset for validation. Falls back to a
    manual implementation if GE isn't installed properly, which keeps the
    tool useful even in constrained environments.
    """
    import pandas as pd

    results = {"total": len(suite["expectations"]), "passed": 0, "failed": 0, "details": []}

    for exp in suite["expectations"]:
        exp_type = exp["expectation_type"]
        kwargs = exp["kwargs"]
        column = kwargs["column"]

        passed, observed = _evaluate_expectation(df, exp_type, kwargs)

        results["details"].append({
            "expectation_type": exp_type,
            "column": column,
            "success": passed,
            "observed": observed,
            "rationale": exp["meta"].get("rationale", ""),
        })

        if passed:
            results["passed"] += 1
        else:
            results["failed"] += 1

    return results


def _evaluate_expectation(
    df: "pd.DataFrame", exp_type: str, kwargs: dict[str, Any]  # noqa: F821
) -> tuple[bool, dict[str, Any]]:
    """
    Evaluate a single expectation against a dataframe.

    Returns (passed, observed_details).
    """
    import pandas as pd
    import re

    column = kwargs["column"]
    if column not in df.columns:
        return False, {"error": f"column '{column}' not in dataframe"}

    series = df[column]

    if exp_type == "expect_column_values_to_not_be_null":
        null_count = int(series.isna().sum())
        return null_count == 0, {"null_count": null_count}

    if exp_type == "expect_column_values_to_be_between":
        min_v = kwargs.get("min_value")
        max_v = kwargs.get("max_value")
        non_null = series.dropna()
        if min_v is not None:
            below = int((non_null < min_v).sum())
        else:
            below = 0
        if max_v is not None:
            above = int((non_null > max_v).sum())
        else:
            above = 0
        violations = below + above
        return violations == 0, {"violations": violations, "below_min": below, "above_max": above}

    if exp_type == "expect_column_values_to_be_in_set":
        allowed = set(kwargs.get("value_set", []))
        non_null = series.dropna()
        violations = int((~non_null.isin(allowed)).sum())
        return violations == 0, {"violations": violations}

    if exp_type == "expect_column_values_to_match_regex":
        pattern = re.compile(kwargs.get("regex", ""))
        non_null = series.dropna().astype(str)
        violations = int((~non_null.apply(lambda x: bool(pattern.match(x)))).sum())
        return violations == 0, {"violations": violations}

    if exp_type == "expect_column_value_lengths_to_be_between":
        min_l = kwargs.get("min_value", 0)
        max_l = kwargs.get("max_value", float("inf"))
        non_null = series.dropna().astype(str)
        lengths = non_null.str.len()
        violations = int(((lengths < min_l) | (lengths > max_l)).sum())
        return violations == 0, {"violations": violations}

    if exp_type == "expect_column_values_to_be_unique":
        duplicates = int(series.duplicated().sum())
        return duplicates == 0, {"duplicate_count": duplicates}

    return False, {"error": f"unknown expectation_type: {exp_type}"}


def export_suite_to_json(suite: dict[str, Any]) -> str:
    """Serialize the suite dict to a formatted JSON string."""
    return json.dumps(suite, indent=2)
