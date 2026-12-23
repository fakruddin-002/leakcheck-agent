import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Allow importing agent components from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent import AgentSummary, audit_file, build_client

load_dotenv()

GT_PATH = Path("evals/ground_truth.json")
RESULTS_PATH = Path("evals/results_comparison.json")
SCORECARD_PATH = Path("evals/scorecard.md")

# 10 stratified cases covering every single benchmark bucket
STRATIFIED_CASE_IDS = [
    "01_leaky_standard_scaler",     # preprocessing before split
    "07_leaky_smote",               # SMOTE before split
    "11_fit_scaler_on_test",        # fit on test data
    "15_csv_duplicates_only",       # CSV duplicate rows
    "16_csv_imbalanced_accuracy",   # CSV imbalanced target + accuracy
    "17_csv_target_leak_num",       # CSV suspected target leakage column
    "19_csv_combo_fraud",           # multi-bug code + CSV combo
    "23_clean_comment_trap",        # clean script with decoy comment
    "25_clean_csv_balanced",        # clean script reading clean CSV
    "29_edge_non_ml_script",        # refusal case (non-ML script)
]

BASELINE_SYSTEM_INSTRUCTION = """You are an ML Data Leakage Auditor reviewing a Python script without external tools.
Allowed verdicts: 'Confirmed Leakage', 'Clean', 'Suspected', 'Cannot Verify'.
Use these exact snake_case issue_type names when applicable:
- preprocessing_before_split
- smote_before_split
- fit_on_test_data
- duplicate_rows_in_dataset
- imbalanced_target
- suspected_target_leakage_column

Rules:
1. If the script has no ML training/evaluation workflow, set verdict='Cannot Verify' and findings=[].
2. Only flag issues you can genuinely see in the provided script. Do not guess hidden CSV stats.
3. Return strict AgentSummary JSON."""


def run_baseline_audit(file_path: str) -> dict:
    """Plain single-prompt Gemini audit with NO tools (code text only)."""
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    client = build_client()

    source = Path(file_path).read_text(encoding="utf-8")
    numbered = "\n".join(
        f"{idx}: {line}" for idx, line in enumerate(source.splitlines(), start=1)
    )

    t0 = time.perf_counter()
    interaction = client.interactions.create(
        model=model_name,
        system_instruction=BASELINE_SYSTEM_INSTRUCTION,
        input=f"Audit this Python script (ml_script.py) for ML data leakage:\n\n```python\n{numbered}\n```",
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": AgentSummary.model_json_schema(),
        },
        timeout=45.0,
    )
    latency = round(time.perf_counter() - t0, 2)
    summary = AgentSummary.model_validate_json(interaction.output_text)

    return {
        "verdict": summary.verdict,
        "issues": sorted({f.issue_type.strip().lower() for f in summary.findings}),
        "fix_verified": False,
        "latency_s": latency,
    }


def run_agent_audit(file_path: str) -> dict:
    """Full LeakCheck tool-calling agent audit."""
    t0 = time.perf_counter()
    report = audit_file(file_path)
    latency = round(time.perf_counter() - t0, 2)

    return {
        "verdict": report.verdict,
        "issues": sorted({f.issue_type.strip().lower() for f in report.findings}),
        "fix_verified": report.fix_verified,
        "tools_used": report.tools_used,
        "before_metrics": [m.model_dump() for m in report.before_metrics],
        "after_metrics": [m.model_dump() for m in report.after_metrics],
        "latency_s": latency,
    }


def compute_metrics(records: list[dict], system_key: str) -> dict:
    """Calculate verdict accuracy, issue precision/recall/F1, FPR, verified fixes, and latency."""
    n = len(records)
    verdict_ok = 0
    tp = fp = fn = 0
    clean_total = clean_false_alarms = 0
    buggy_total = verified_fixes = 0
    latencies = []

    for rec in records:
        exp_verdict = rec["expected_verdict"]
        exp_issues = set(rec["expected_issues"])

        pred = rec[system_key]
        pred_verdict = pred["verdict"]
        pred_issues = set(pred["issues"])
        latencies.append(pred["latency_s"])

        if pred_verdict == exp_verdict:
            verdict_ok += 1

        if exp_verdict == "Clean":
            clean_total += 1
            if pred_verdict != "Clean":
                clean_false_alarms += 1

        if exp_verdict in ("Confirmed Leakage", "Suspected"):
            buggy_total += 1
            if pred.get("fix_verified"):
                verified_fixes += 1

        tp += len(pred_issues & exp_issues)
        fp += len(pred_issues - exp_issues)
        fn += len(exp_issues - pred_issues)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "cases": n,
        "verdict_ok": verdict_ok,
        "verdict_acc_pct": round(verdict_ok / n * 100, 1) if n else 0.0,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "clean_false_alarms": clean_false_alarms,
        "clean_total": clean_total,
        "fpr_pct": round(clean_false_alarms / clean_total * 100, 1) if clean_total else 0.0,
        "verified_fixes": verified_fixes,
        "buggy_total": buggy_total,
        "avg_latency_s": round(sum(latencies) / n, 1) if n else 0.0,
    }


def render_scorecard(records: list[dict]) -> str:
    """Format a Markdown scorecard comparing Baseline vs. LeakCheck Agent."""
    b = compute_metrics(records, "baseline")
    a = compute_metrics(records, "agent")

    lines = [
        "## Benchmark Scorecard: Plain Gemini Baseline vs. LeakCheck Agent",
        f"Evaluated on **{b['cases']} stratified ML test cases** (model: `{os.getenv('GEMINI_MODEL', 'gemini-3.1-flash-lite')}`).",
        "",
        "| Metric | Plain Gemini (No Tools) | LeakCheck Agent (5 Tools) |",
        "| :--- | :---: | :---: |",
        f"| **Exact Verdict Accuracy** | {b['verdict_ok']}/{b['cases']} ({b['verdict_acc_pct']}%) | {a['verdict_ok']}/{a['cases']} ({a['verdict_acc_pct']}%) |",
        f"| **Issue Precision** | {b['precision']:.3f} (TP={b['tp']}, FP={b['fp']}) | {a['precision']:.3f} (TP={a['tp']}, FP={a['fp']}) |",
        f"| **Issue Recall** | {b['recall']:.3f} (TP={b['tp']}, FN={b['fn']}) | {a['recall']:.3f} (TP={a['tp']}, FN={a['fn']}) |",
        f"| **Issue F1 Score** | **{b['f1']:.3f}** | **{a['f1']:.3f}** |",
        f"| **Clean False-Alarm Rate** | {b['clean_false_alarms']}/{b['clean_total']} ({b['fpr_pct']}%) | {a['clean_false_alarms']}/{a['clean_total']} ({a['fpr_pct']}%) |",
        f"| **Verified Runnable Fixes** | {b['verified_fixes']}/{b['buggy_total']} (0.0%) | {a['verified_fixes']}/{a['buggy_total']} ({round(a['verified_fixes']/a['buggy_total']*100, 1) if a['buggy_total'] else 0.0}%) |",
        f"| **Avg Latency per Audit** | {b['avg_latency_s']}s | {a['avg_latency_s']}s |",
        "",
        "### Per-Case Breakdown",
        "| Case | Expected | Baseline Verdict | Agent Verdict | Fix Verified |",
        "| :--- | :--- | :--- | :--- | :---: |",
    ]

    for rec in records:
        fix_flag = "Yes" if rec["agent"].get("fix_verified") else "No"
        lines.append(
            f"| `{rec['id']}` | {rec['expected_verdict']} | "
            f"{rec['baseline']['verdict']} | {rec['agent']['verdict']} | {fix_flag} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Plain Gemini vs LeakCheck Agent.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved checkpoint and re-run all cases from scratch.",
    )
    args = parser.parse_args()

    all_cases = {c["id"]: c for c in json.loads(GT_PATH.read_text(encoding="utf-8"))}
    selected = [all_cases[cid] for cid in STRATIFIED_CASE_IDS]

    saved_by_id: dict[str, dict] = {}
    if RESULTS_PATH.is_file() and not args.fresh:
        for item in json.loads(RESULTS_PATH.read_text(encoding="utf-8")):
            saved_by_id[item["id"]] = item
        print(f"Resuming: loaded {len(saved_by_id)} completed case(s) from {RESULTS_PATH}.")

    for idx, case in enumerate(selected, start=1):
        cid = case["id"]
        if cid in saved_by_id:
            print(f"[{idx}/{len(selected)}] Skipping {cid} (already completed).")
            continue

        print(f"\n=== [{idx}/{len(selected)}] Evaluating {cid} ===", flush=True)
        try:
            print("  -> Running Baseline (Plain Gemini, no tools)...", flush=True)
            baseline_res = run_baseline_audit(case["file"])
            print(
                f"     Baseline: verdict={baseline_res['verdict']}, "
                f"issues={baseline_res['issues']} ({baseline_res['latency_s']}s)",
                flush=True,
            )

            time.sleep(2.0)

            print("  -> Running LeakCheck Agent (5 tools)...", flush=True)
            agent_res = run_agent_audit(case["file"])
            print(
                f"     Agent:    verdict={agent_res['verdict']}, "
                f"issues={agent_res['issues']}, fix_verified={agent_res['fix_verified']} "
                f"({agent_res['latency_s']}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"\n[Paused] Error on {cid}: {exc}")
            print("Progress up to the previous case is saved. Wait ~30s and re-run to resume.")
            sys.exit(1)

        saved_by_id[cid] = {
            "id": cid,
            "file": case["file"],
            "expected_verdict": case["expected_verdict"],
            "expected_issues": case["expected_issues"],
            "baseline": baseline_res,
            "agent": agent_res,
        }

        # Checkpoint after every completed case
        ordered = [saved_by_id[c["id"]] for c in selected if c["id"] in saved_by_id]
        RESULTS_PATH.write_text(json.dumps(ordered, indent=2), encoding="utf-8")

        if idx < len(selected):
            time.sleep(3.0)

    final_records = [saved_by_id[c["id"]] for c in selected]
    scorecard_md = render_scorecard(final_records)
    SCORECARD_PATH.write_text(scorecard_md, encoding="utf-8")

    print("\n" + scorecard_md)
    print(f"Saved detailed JSON to {RESULTS_PATH} and scorecard to {SCORECARD_PATH}.")


if __name__ == "__main__":
    main()