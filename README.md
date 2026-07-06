> Built by Aparna Chavali
# Data Quality AI Assistant

A GenAI-powered data validation tool that profiles a dataset, flags PII/PHI risks, detects statistical anomalies, and uses Anthropic's Claude API to generate a validated Great Expectations suite you can run in-place or export.

Built to reduce the manual effort of authoring data quality rules by hand: upload a CSV, get a ready-to-run expectation suite in under a minute.

---

## What it does

Given a raw CSV, the tool runs a five-step pipeline:

1. **Profile** — pandas-based statistical profile of every column (dtype, nulls, ranges, cardinality, top values, sample rows)
2. **PII/PHI scan** — regex and column-name heuristics flag columns that look like SSN, email, phone, MRN, diagnosis codes, credit cards, and addresses
3. **Anomaly detection** — IQR-based outlier detection for numeric columns, rare-value detection for categorical columns
4. **AI rule generation** — sends the profile + findings to Claude via a structured prompt, receives a JSON-schema-validated set of Great Expectations rules with a rationale for each
5. **Validation** — runs the generated suite against the source data and reports pass/fail counts, plus a downloadable GE-format JSON suite

All wrapped in a Streamlit UI.

---

## Why the design looks like this

A few decisions worth calling out:

- **JSON schema validation on the LLM response.** The `generate_rules()` function validates Claude's output against a `jsonschema` schema before returning. If the LLM produces malformed JSON or an unknown expectation type, the caller gets a `ValueError` instead of a broken suite. This keeps LLM output from silently corrupting downstream pipelines.
- **Separate PII detection from LLM.** PII/PHI detection runs deterministically before Claude sees the data profile. The LLM gets *findings* to consider when writing rules, not raw sensitive values — reducing prompt-based data leakage risk.
- **In-tool validation runner.** The tool doesn't just export a GE suite; it runs it against the source data too. This gives immediate feedback on which rules are too strict (fail on the training data itself) vs. useful.
- **Domain-agnostic core, domain-aware examples.** The pipeline works on any tabular CSV, but the sample datasets are healthcare claims and retail transactions — the two most common data engineering domains where DQ tooling gets built.

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/dq-ai-assistant.git
cd dq-ai-assistant

# 2. Install
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Add your Anthropic API key
cp .env.example .env
# Then edit .env and paste your key

# 4. Run the app
streamlit run app.py
```

Open http://localhost:8501, pick a sample dataset (or upload your own CSV), and click through the pipeline.

Get an Anthropic API key at [console.anthropic.com](https://console.anthropic.com).

---

## Project structure

```
dq-ai-assistant/
├── app.py                     # Streamlit UI
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── profiler.py            # Pandas dataset profiling
│   ├── pii_detector.py        # PII/PHI detection (column names + value regex)
│   ├── anomaly_detector.py    # IQR outlier + rare-category detection
│   ├── llm_client.py          # Anthropic Claude API wrapper with JSON extraction
│   ├── rule_generator.py      # Structured prompt + JSON schema validation
│   └── ge_builder.py          # Great Expectations suite builder and runner
├── data/
│   ├── sample_claims.csv      # 500-row synthetic healthcare claims
│   └── sample_transactions.csv # 500-row synthetic retail transactions
└── tests/
    └── test_smoke.py          # Basic pytest smoke tests
```

---

## Supported expectations

The LLM is constrained to propose rules from this closed set (the schema rejects anything else):

| Expectation type | Use case |
|---|---|
| `expect_column_values_to_not_be_null` | Required fields |
| `expect_column_values_to_be_between` | Numeric ranges |
| `expect_column_values_to_be_in_set` | Controlled vocabularies |
| `expect_column_values_to_match_regex` | Format checks (IDs, codes) |
| `expect_column_value_lengths_to_be_between` | String length bounds |
| `expect_column_values_to_be_unique` | Primary key constraints |

Adding a new expectation type is a two-line change: extend the enum in `rule_generator.RULES_SCHEMA` and add an evaluation branch in `ge_builder._evaluate_expectation`.

---

## Sample walkthrough

Running the tool on `data/sample_claims.csv` (synthetic healthcare claims):

- Profile detects 500 rows, 13 columns, ~5 nulls in `member_id`, ~10 outliers in `claim_amount`
- PII scan flags 6 columns: `member_id` (MRN), `diagnosis_code`, `member_first_name`, `member_last_name`, `member_email`, `member_ssn`
- Anomaly detector flags outliers in `claim_amount` and `paid_amount`
- Claude proposes rules like:
  - `claim_id` not null AND unique
  - `member_id` not null (catches the 5 injected nulls)
  - `claim_amount` between 0 and 10,000 (catches the 10 injected outliers)
  - `status` in {approved, denied, pending}
  - `member_email` matches email regex
- Validation runs the suite and reports pass/fail counts

---

## What I'd add next

- **Referential integrity rules** — currently single-column only; adding foreign-key style checks (`member_id` in claims must exist in a members table) would require passing multiple dataframes to the LLM
- **Rule versioning** — each generated suite is standalone; committing them to a git-tracked directory with diff history would let teams review LLM-proposed changes over time
- **Prompt caching** — for the same schema, re-generating rules costs the full prompt every time; Claude's prompt caching would cut cost ~90% on repeat runs
- **Confidence thresholds on PII findings** — currently binary high/medium; a scored output would let downstream masking pipelines make smarter decisions
- **Alternate LLM backends** — the `llm_client.py` interface is small enough that OpenAI, Gemini, or Bedrock adapters would each be ~50 lines

---

## Tech stack

Python 3.10+ · Anthropic Claude API · pandas · Great Expectations · jsonschema · Streamlit

---

## License

MIT
