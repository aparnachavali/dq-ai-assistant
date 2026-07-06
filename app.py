"""
Streamlit UI for the Data Quality AI Assistant.

Upload a CSV, get a profile + PII findings + anomaly detection + LLM-generated
Great Expectations rules, then run those rules against the data.
"""
from __future__ import annotations

import os
import json
import pandas as pd
import streamlit as st

from src.profiler import profile_dataframe
from src.pii_detector import detect_pii_phi
from src.anomaly_detector import detect_anomalies
from src.rule_generator import generate_rules
from src.ge_builder import build_suite, run_suite, export_suite_to_json
from src.llm_client import ClaudeClient


st.set_page_config(page_title="Data Quality AI Assistant", page_icon="📊", layout="wide")

st.title("📊 Data Quality AI Assistant")
st.caption(
    "Upload a CSV and get a profile, PII/PHI risk scan, anomaly detection, "
    "and an LLM-generated Great Expectations suite you can run in-place or export."
)

# ---------- Sidebar: API key + sample data ----------
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Anthropic API key",
        type="password",
        value=os.getenv("ANTHROPIC_API_KEY", ""),
        help="Get one at console.anthropic.com. Not stored anywhere.",
    )

    st.divider()
    st.header("Try a sample")
    sample_choice = st.selectbox(
        "Sample dataset",
        options=["-- none --", "Healthcare claims", "Retail transactions"],
    )

# ---------- Load data ----------
df: pd.DataFrame | None = None

if sample_choice == "Healthcare claims":
    df = pd.read_csv("data/sample_claims.csv")
    st.info("Loaded sample: synthetic healthcare claims (500 rows)")
elif sample_choice == "Retail transactions":
    df = pd.read_csv("data/sample_transactions.csv")
    st.info("Loaded sample: synthetic retail transactions (500 rows)")
else:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)

if df is None:
    st.stop()

st.subheader("Preview")
st.dataframe(df.head(10), use_container_width=True)

# ---------- Step 1: Profile ----------
st.subheader("1. Dataset Profile")
with st.spinner("Profiling..."):
    profile = profile_dataframe(df)

col1, col2, col3 = st.columns(3)
col1.metric("Rows", f"{profile['row_count']:,}")
col2.metric("Columns", profile["column_count"])
total_nulls = sum(c["null_count"] for c in profile["columns"].values())
col3.metric("Total nulls", f"{total_nulls:,}")

with st.expander("Full profile (JSON)"):
    st.json(profile)

# ---------- Step 2: PII/PHI ----------
st.subheader("2. PII/PHI Risk Scan")
with st.spinner("Scanning for sensitive data patterns..."):
    pii_findings = detect_pii_phi(df)

if pii_findings:
    pii_df = pd.DataFrame(pii_findings)
    st.dataframe(pii_df, use_container_width=True)
    st.warning(
        f"Found {len(pii_findings)} PII/PHI indicators. "
        "Consider masking or excluding these columns before sharing downstream."
    )
else:
    st.success("No obvious PII/PHI patterns detected.")

# ---------- Step 3: Anomalies ----------
st.subheader("3. Statistical Anomalies")
with st.spinner("Detecting outliers and rare values..."):
    anomalies = detect_anomalies(df)

anomaly_rows = []
for col, info in anomalies.items():
    if info.get("type") == "numeric" and info.get("outlier_count", 0) > 0:
        anomaly_rows.append({
            "column": col,
            "type": "numeric outliers",
            "count": info["outlier_count"],
            "pct": f"{info['outlier_pct']}%",
            "detail": f"Outside [{info['lower_bound']}, {info['upper_bound']}]",
        })
    elif info.get("type") == "categorical" and info.get("rare_count", 0) > 0:
        anomaly_rows.append({
            "column": col,
            "type": "rare categories",
            "count": info["rare_count"],
            "pct": "-",
            "detail": f"{info['rare_count']} rare values",
        })

if anomaly_rows:
    st.dataframe(pd.DataFrame(anomaly_rows), use_container_width=True)
else:
    st.success("No significant statistical anomalies.")

# ---------- Step 4: LLM-generated rules ----------
st.subheader("4. AI-Generated Data Quality Rules")

if not api_key:
    st.info("Enter your Anthropic API key in the sidebar to generate rules.")
    st.stop()

if st.button("🤖 Generate rules with Claude", type="primary"):
    try:
        with st.spinner("Asking Claude to propose rules..."):
            client = ClaudeClient(api_key=api_key)
            rules = generate_rules(profile, pii_findings, anomalies, client=client)
        st.session_state["rules"] = rules
        st.success(f"Generated {len(rules['rules'])} rules.")
    except Exception as e:
        st.error(f"Rule generation failed: {e}")

if "rules" in st.session_state:
    rules = st.session_state["rules"]
    st.dataframe(
        pd.DataFrame([{
            "column": r["column"],
            "expectation": r["expectation_type"].replace("expect_column_", ""),
            "kwargs": json.dumps(r["kwargs"]),
            "why": r["rationale"],
        } for r in rules["rules"]]),
        use_container_width=True,
    )

    # ---------- Step 5: Build + run GE suite ----------
    st.subheader("5. Great Expectations Suite")
    suite = build_suite(rules, suite_name="ai_generated_suite")

    tab1, tab2 = st.tabs(["Run against data", "Export suite"])

    with tab1:
        if st.button("▶️ Run validation"):
            with st.spinner("Running expectations..."):
                results = run_suite(df, suite)

            m1, m2, m3 = st.columns(3)
            m1.metric("Expectations", results["total"])
            m2.metric("Passed", results["passed"])
            m3.metric("Failed", results["failed"])

            results_df = pd.DataFrame([{
                "expectation": r["expectation_type"].replace("expect_column_", ""),
                "column": r["column"],
                "status": "✅ pass" if r["success"] else "❌ fail",
                "observed": json.dumps(r["observed"]),
                "rationale": r["rationale"],
            } for r in results["details"]])

            st.dataframe(results_df, use_container_width=True)

    with tab2:
        suite_json = export_suite_to_json(suite)
        st.code(suite_json, language="json")
        st.download_button(
            "Download suite JSON",
            data=suite_json,
            file_name=f"{suite['expectation_suite_name']}.json",
            mime="application/json",
        )
