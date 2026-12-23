import sys
from pathlib import Path

import streamlit as st

# Allow importing agent from src/
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent import AuditReport, audit_file  # noqa: E402

TMP_DIR = PROJECT_ROOT / ".tmp_uploads"
SCORECARD_PATH = PROJECT_ROOT / "evals" / "scorecard.md"

BUILTIN_EXAMPLES = {
    "Multi-Bug Fraud Pipeline (Recommended Demo)": "examples/leaky_fraud_model.py",
    "Scaler Before Split (Code Leakage)": "examples/leaky_scaler.py",
    "Clean scikit-learn Pipeline (No Leakage)": "examples/clean_pipeline.py",
}

st.set_page_config(
    page_title="LeakCheck Agent — ML Data Leakage Auditor",
    page_icon="🔍",
    layout="wide",
)

st.title("LeakCheck Agent")
st.caption(
    "Evidence-first ML Data Leakage Auditor — AST + CSV scanning, sandboxed execution, "
    "and automated fix verification."
)


def render_verdict_banner(verdict: str, fix_verified: bool) -> None:
    if verdict == "Confirmed Leakage":
        msg = "Verdict: **Confirmed Leakage**"
        if fix_verified:
            msg += " — automated fix verified in sandbox."
        st.error(msg)
    elif verdict == "Evaluation Warning":
        msg = (
            "Verdict: **Evaluation Warning** — no data leakage detected, "
            "but accuracy alone can be misleading for this imbalanced target."
        )
        if fix_verified:
            msg += " Updated metrics check passed."
        st.warning(msg)
    elif verdict == "Suspected":
        st.warning("Verdict: **Suspected Leakage** — human review recommended for flagged columns.")
    elif verdict == "Clean":
        st.success("Verdict: **Clean** — no code or dataset leakage detected.")
    else:
        st.info("Verdict: **Cannot Verify** — script is missing, invalid, or not an ML pipeline.")


def render_report(report: AuditReport) -> None:
    render_verdict_banner(report.verdict, report.fix_verified)

    st.subheader("Executive Summary")
    st.write(report.summary)
    st.caption(f"Tools used: `{'`, `'.join(report.tools_used)}`")

    # Side-by-side Before vs. After metrics
    if report.before_metrics or report.after_metrics:
        st.subheader("Before vs. After Sandboxed Metrics")
        col_before, col_after = st.columns(2)

        with col_before:
            st.markdown("**Original Script (Before)**")
            if report.before_metrics:
                for m in report.before_metrics:
                    st.metric(label=m.name, value=f"{m.value:.4f}")
            else:
                st.caption("No numeric metrics captured.")

        with col_after:
            st.markdown("**Verified Fixed Script (After)**")
            if report.after_metrics:
                before_map = {m.name: m.value for m in report.before_metrics}
                for m in report.after_metrics:
                    delta = None
                    if m.name in before_map:
                        delta = f"{m.value - before_map[m.name]:+.4f}"
                    st.metric(label=m.name, value=f"{m.value:.4f}", delta=delta)
            else:
                st.caption("No fix needed or no after metrics.")

    # Itemized Findings
    st.subheader(f"Findings ({len(report.findings)})")
    if not report.findings:
        st.write("No leakage or evaluation issues found.")
    else:
        for idx, finding in enumerate(report.findings, start=1):
            badge = "Confirmed" if finding.confidence == "Confirmed" else "Suspected"
            with st.expander(
                f"{idx}. [{badge}] `{finding.issue_type}` — {finding.location}",
                expanded=True,
            ):
                st.markdown(f"**Evidence:** {finding.evidence}")
                st.markdown(f"**Fix Suggestion:** {finding.fix_suggestion}")

    # Verified Fixed Code + Download
    if report.fix_verified and report.fixed_code:
        st.subheader("Verified Fixed Python Script")
        st.code(report.fixed_code, language="python")
        stem = Path(report.file).stem
        st.download_button(
            label="Download Fixed Script (.py)",
            data=report.fixed_code,
            file_name=f"{stem}_fixed.py",
            mime="text/x-python",
        )


tab_audit, tab_eval = st.tabs(["Live Auditor", "Benchmark Scorecard"])

with tab_audit:
    mode = st.radio(
        "Choose input source:",
        ["Built-in Example Script", "Upload Custom Script (.py + optional .csv)"],
        horizontal=True,
    )

    target_script_path: str | None = None

    if mode == "Built-in Example Script":
        choice = st.selectbox("Select an example:", list(BUILTIN_EXAMPLES.keys()))
        target_script_path = BUILTIN_EXAMPLES[choice]
        script_file = PROJECT_ROOT / target_script_path
        if script_file.is_file():
            with st.expander(f"Preview source: `{target_script_path}`", expanded=False):
                st.code(script_file.read_text(encoding="utf-8"), language="python")
    else:
        col_py, col_csv = st.columns(2)
        with col_py:
            uploaded_py = st.file_uploader("Upload Python ML script (.py)", type=["py"])
        with col_csv:
            uploaded_csv = st.file_uploader("Optional dataset (.csv)", type=["csv"])

        if uploaded_py is not None:
            TMP_DIR.mkdir(exist_ok=True)
            code_text = uploaded_py.getvalue().decode("utf-8")

            if uploaded_csv is not None:
                csv_dest = TMP_DIR / Path(uploaded_csv.name).name
                csv_dest.write_bytes(uploaded_csv.getvalue())
                rel_csv = str(csv_dest.relative_to(PROJECT_ROOT))
                if rel_csv not in code_text:
                    code_text = code_text.replace(uploaded_csv.name, rel_csv)

            py_dest = TMP_DIR / Path(uploaded_py.name).name
            py_dest.write_text(code_text, encoding="utf-8")
            target_script_path = str(py_dest.relative_to(PROJECT_ROOT))

            with st.expander(f"Preview uploaded script: `{uploaded_py.name}`", expanded=False):
                st.code(code_text, language="python")

    run_clicked = st.button(
        "Run Full Leakage Audit",
        type="primary",
        disabled=target_script_path is None,
    )

    if run_clicked and target_script_path is not None:
        with st.spinner(
            f"Auditing `{target_script_path}` (AST scan -> CSV scan -> sandboxed fix verification)..."
        ):
            try:
                report = audit_file(target_script_path)
                st.session_state["last_report"] = report
            except Exception as exc:
                st.error(f"Audit failed: {exc}")

    if "last_report" in st.session_state:
        st.divider()
        render_report(st.session_state["last_report"])

with tab_eval:
    if SCORECARD_PATH.is_file():
        st.markdown(SCORECARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("No scorecard found yet. Run `python evals/eval_compare.py` to generate one.")