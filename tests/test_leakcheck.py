import sys
from pathlib import Path

import pandas as pd
import pytest

# Allow importing project modules from src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent import derive_verdict, resolve_safe_path
from ast_scanner import scan_script
from data_scanner import scan_csv
from script_runner import (
    build_safe_env,
    check_code_safety,
    parse_metrics,
    run_candidate_code,
    run_existing_script,
)


# --- 1. AST Scanner Tests ---
def test_ast_catches_scaler_before_split(tmp_path: Path):
    script = tmp_path / "leaky.py"
    script.write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "scaler = StandardScaler()\n"
        "X_s = scaler.fit_transform(X)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X_s, y)\n",
        encoding="utf-8",
    )
    res = scan_script(str(script))
    assert res["leakage_found"] is True
    assert res["findings"][0]["issue_type"] == "preprocessing_before_split"
    assert res["findings"][0]["line"] == 4
    assert res["findings"][0]["split_line"] == 5


def test_ast_catches_smote_before_split(tmp_path: Path):
    script = tmp_path / "smote.py"
    script.write_text(
        "from imblearn.over_sampling import SMOTE\n"
        "from sklearn.model_selection import train_test_split\n"
        "X_res, y_res = SMOTE().fit_resample(X, y)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res)\n",
        encoding="utf-8",
    )
    res = scan_script(str(script))
    assert res["leakage_found"] is True
    assert res["findings"][0]["issue_type"] == "smote_before_split"


def test_ast_catches_fit_on_test_data(tmp_path: Path):
    script = tmp_path / "fit_test.py"
    script.write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        "scaler = StandardScaler()\n"
        "X_train = scaler.fit_transform(X_train)\n"
        "X_test = scaler.fit_transform(X_test)\n",
        encoding="utf-8",
    )
    res = scan_script(str(script))
    assert res["leakage_found"] is True
    assert res["findings"][0]["issue_type"] == "fit_on_test_data"


def test_ast_ignores_comment_decoy_and_detects_csv(tmp_path: Path):
    script = tmp_path / "clean.py"
    script.write_text(
        "import pandas as pd\n"
        "from sklearn.model_selection import train_test_split\n"
        "df = pd.read_csv('data/sample.csv')\n"
        "# Do NOT call StandardScaler().fit_transform(X) before train_test_split\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n",
        encoding="utf-8",
    )
    res = scan_script(str(script))
    assert res["leakage_found"] is False
    assert res["csv_files_referenced"] == ["data/sample.csv"]


# --- 2. CSV Data Scanner Tests ---
def test_csv_scanner_detects_duplicates_imbalance_and_target_leak(tmp_path: Path):
    csv_file = tmp_path / "bad.csv"
    rows = [{"x": i, "leak": 0, "is_fraud": 0} for i in range(94)]
    rows += [{"x": i + 100, "leak": 100, "is_fraud": 1} for i in range(6)]
    rows.append(rows[0])  # exact duplicate
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    res = scan_csv(str(csv_file))
    issue_types = {f["issue_type"] for f in res["findings"]}
    assert res["issues_found"] is True
    assert res["duplicate_rows"] == 1
    assert res["is_imbalanced"] is True
    assert issue_types == {
        "duplicate_rows_in_dataset",
        "imbalanced_target",
        "suspected_target_leakage_column",
    }
    leak_finding = [
        f for f in res["findings"] if f["issue_type"] == "suspected_target_leakage_column"
    ][0]
    assert leak_finding["confidence"] == "Suspected"


def test_csv_scanner_passes_clean_balanced_data(tmp_path: Path):
    csv_file = tmp_path / "clean.csv"
    df = pd.DataFrame(
        {
            "f1": list(range(20)),
            "f2": [i % 5 for i in range(20)],
            "target": [0, 1] * 10,
        }
    )
    df.to_csv(csv_file, index=False)

    res = scan_csv(str(csv_file))
    assert res["issues_found"] is False
    assert res["findings"] == []


# --- 3. Sandboxed Script Runner & Security Tests ---
def test_safety_gate_blocks_dangerous_imports_and_calls():
    bad_code = (
        "import os\n"
        "import subprocess\n"
        "eval('1+1')\n"
        "open('.env').read()\n"
        "df.to_csv('hacked.csv')\n"
    )
    violations = check_code_safety(bad_code)
    assert len(violations) >= 5


def test_safe_env_strips_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake_secret_key_123")
    env = build_safe_env()
    assert "GEMINI_API_KEY" not in env


def test_parse_metrics_extracts_numeric_scores():
    stdout = "Loading...\nTest Accuracy: 0.9368\nF1 Score: 0.0000\nROC AUC = 0.7812\n"
    parsed = parse_metrics(stdout)
    assert parsed == {
        "Test Accuracy": 0.9368,
        "F1 Score": 0.0,
        "ROC AUC": 0.7812,
    }


def test_runner_blocks_file_outside_project(tmp_path: Path):
    outside = tmp_path / "outside.py"
    outside.write_text("print('hi')\n", encoding="utf-8")
    res = run_existing_script(str(outside))
    assert res["ok"] is False
    assert "outside project folder" in res["error"]


def test_runner_executes_safe_code_and_enforces_timeout():
    ok_res = run_candidate_code("print('Test Accuracy: 0.8500')", timeout=5)
    assert ok_res["ok"] is True
    assert ok_res["parsed_metrics"] == {"Test Accuracy": 0.85}

    timeout_res = run_candidate_code("while True:\n    pass", timeout=1)
    assert timeout_res["ok"] is False
    assert timeout_res["timed_out"] is True


# --- 4. Agent Deterministic Guardrail Tests ---
def test_resolve_safe_path_blocks_env_and_parent_traversal():
    with pytest.raises(ValueError):
        resolve_safe_path(".env", ".py")
    with pytest.raises(ValueError):
        resolve_safe_path("../outside.py", ".py")


def test_derive_verdict_logic():
    # Non-ML script -> Cannot Verify
    assert derive_verdict({"train_test_split_line": None, "csv_files_referenced": [], "findings": []}, []) == "Cannot Verify"
    # Clean script -> Clean
    assert derive_verdict({"train_test_split_line": 10, "csv_files_referenced": [], "findings": []}, []) == "Clean"
    # Suspected CSV column only -> Suspected
    suspected_csv = [{"findings": [{"issue_type": "suspected_target_leakage_column", "confidence": "Suspected"}]}]
    assert derive_verdict({"train_test_split_line": 10, "csv_files_referenced": ["a.csv"], "findings": []}, suspected_csv) == "Suspected"
    # Confirmed AST finding -> Confirmed Leakage
    confirmed_ast = {"train_test_split_line": 10, "csv_files_referenced": [], "findings": [{"issue_type": "preprocessing_before_split"}]}
    assert derive_verdict(confirmed_ast, []) == "Confirmed Leakage"