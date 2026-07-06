"""
LLM-driven data quality rule generator.

Sends a dataset profile to Claude, receives structured JSON rules,
and validates them against a schema before returning.
"""
from __future__ import annotations

import json
from typing import Any

from jsonschema import validate, ValidationError

from src.llm_client import ClaudeClient


SYSTEM_PROMPT = """You are a data quality expert helping a data engineer generate validation rules for a dataset.

You will receive a JSON profile of a dataset, including column types, null counts, ranges, unique counts, and sample values.

Your job is to propose data quality rules that catch real problems: nulls in required fields, values outside expected ranges, format violations, and referential issues.

You MUST respond with a single JSON object matching this structure:

{
  "rules": [
    {
      "column": "column_name",
      "expectation_type": "one of: expect_column_values_to_not_be_null | expect_column_values_to_be_between | expect_column_values_to_be_in_set | expect_column_values_to_match_regex | expect_column_value_lengths_to_be_between | expect_column_values_to_be_unique",
      "kwargs": { ... arguments for the expectation ... },
      "rationale": "one sentence explaining why this rule catches a real problem"
    }
  ]
}

Only output valid JSON. Do not include any text before or after the JSON object.
"""


RULES_SCHEMA = {
    "type": "object",
    "required": ["rules"],
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["column", "expectation_type", "kwargs", "rationale"],
                "properties": {
                    "column": {"type": "string"},
                    "expectation_type": {
                        "type": "string",
                        "enum": [
                            "expect_column_values_to_not_be_null",
                            "expect_column_values_to_be_between",
                            "expect_column_values_to_be_in_set",
                            "expect_column_values_to_match_regex",
                            "expect_column_value_lengths_to_be_between",
                            "expect_column_values_to_be_unique",
                        ],
                    },
                    "kwargs": {"type": "object"},
                    "rationale": {"type": "string"},
                },
            },
        }
    },
}


def generate_rules(
    profile: dict[str, Any],
    pii_findings: list[dict[str, Any]],
    anomalies: dict[str, Any],
    client: ClaudeClient | None = None,
) -> dict[str, Any]:
    """
    Ask Claude to propose data quality rules and validate the response.

    Returns the validated rules dict. Raises ValueError if the LLM response
    can't be parsed or fails schema validation.
    """
    client = client or ClaudeClient()

    user_prompt = f"""Here is the dataset profile:

{json.dumps(profile, indent=2, default=str)}

Detected PII/PHI indicators:
{json.dumps(pii_findings, indent=2)}

Detected anomalies:
{json.dumps(anomalies, indent=2, default=str)}

Propose 5 to 12 high-value data quality rules that would catch real problems.
Prioritize null checks on high-cardinality identifier columns, range checks on
numeric columns with outliers, and format checks on PII fields. Skip trivial
rules that would produce noise.
"""

    response = client.complete_json(prompt=user_prompt, system=SYSTEM_PROMPT)

    try:
        validate(instance=response, schema=RULES_SCHEMA)
    except ValidationError as e:
        raise ValueError(f"LLM response failed schema validation: {e.message}")

    return response
