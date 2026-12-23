import json
import sys
from pathlib import Path

# Allow importing scanners from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ast_scanner import scan_script
from data_scanner import scan_csv


def evaluate_case_deterministic(file_path: str) -> tuple[str, set[str]]:
    """Run AST + CSV scanners and derive verdict + detected issue types."""
    path = Path(file_path)
    if not path.is_file():
        return "Cannot Verify", set()

    try:
        ast_res = scan_script(str(path))
    except SyntaxError:
        return "Cannot Verify", set()

    # Non-ML or empty scripts without train_test_split or CSV cannot be verified as ML pipelines
    if ast_res["train_test_split_line"] is None and not ast_res["csv_files_referenced"]:
        return "Cannot Verify", set()

    confirmed_issues: set[str] = {f["issue_type"] for f in ast_res["findings"]}
    suspected_issues: set[str] = set()

    for csv_ref in ast_res["csv_files_referenced"]:
        csv_path = Path(csv_ref)
        if not csv_path.is_file():
            return "Cannot Verify", set()
        csv_res = scan_csv(str(csv_path))
        if "error" in csv_res:
            return "Cannot Verify", set()
        for finding in csv_res["findings"]:
            if finding["confidence"] == "Confirmed":
                confirmed_issues.add(finding["issue_type"])
            else:
                suspected_issues.add(finding["issue_type"])

    all_issues = confirmed_issues | suspected_issues

    if confirmed_issues:
        verdict = "Confirmed Leakage"
    elif suspected_issues:
        verdict = "Suspected"
    else:
        verdict = "Clean"

    return verdict, all_issues


def main() -> None:
    gt_path = Path("evals/ground_truth.json")
    cases = json.loads(gt_path.read_text(encoding="utf-8"))

    verdict_correct = 0
    tp = fp = fn = 0
    clean_total = clean_false_alarms = 0
    failures = []

    for case in cases:
        pred_verdict, pred_issues = evaluate_case_deterministic(case["file"])
        exp_verdict = case["expected_verdict"]
        exp_issues = set(case["expected_issues"])

        if pred_verdict == exp_verdict:
            verdict_correct += 1
        else:
            failures.append(
                f"{case['id']}: verdict expected '{exp_verdict}', got '{pred_verdict}'"
            )

        if exp_verdict == "Clean":
            clean_total += 1
            if pred_verdict != "Clean":
                clean_false_alarms += 1

        tp += len(pred_issues & exp_issues)
        fp += len(pred_issues - exp_issues)
        fn += len(exp_issues - pred_issues)

        if pred_issues != exp_issues:
            failures.append(
                f"{case['id']}: issues expected {sorted(exp_issues)}, got {sorted(pred_issues)}"
            )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    verdict_acc = verdict_correct / len(cases) * 100
    fpr = clean_false_alarms / clean_total * 100 if clean_total else 0.0

    print("=== LeakCheck Deterministic Scanner Benchmark (30 Cases) ===")
    print(f"Exact Verdict Accuracy : {verdict_correct}/{len(cases)} ({verdict_acc:.1f}%)")
    print(f"Issue Precision        : {precision:.3f} (TP={tp}, FP={fp})")
    print(f"Issue Recall           : {recall:.3f} (TP={tp}, FN={fn})")
    print(f"Issue F1 Score         : {f1:.3f}")
    print(f"Clean False-Alarm Rate : {clean_false_alarms}/{clean_total} ({fpr:.1f}%)")

    if failures:
        print("\nMismatches:")
        for item in failures:
            print(f"  - {item}")
    else:
        print("\nZero mismatches across all 30 benchmark cases!")


if __name__ == "__main__":
    main()