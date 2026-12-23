import sys
from pathlib import Path

import pandas as pd
import pytest

# Allow importing project modules from src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent import derive_verdict, resolve_safe_path, tool_verify_fixed_code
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

    # --- 5. Fix Verification Tests (Fix 2) ---
def _make_duplicate_bug_script(extra_line: str = "") -> str:
    return (
        "import pandas as pd\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score, f1_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "rows = [{'f1': i % 4, 'f2': i % 2, 'target': i % 2} for i in range(40)]\n"
        "df = pd.DataFrame(rows)\n"
        f"{extra_line}"
        "X = df[['f1', 'f2']]\n"
        "y = df['target']\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)\n"
        "clf = LogisticRegression().fit(X_train, y_train)\n"
        "preds = clf.predict(X_test)\n"
        "print(f'Accuracy Score: {accuracy_score(y_test, preds):.4f}')\n"
        "print(f'F1 Score: {f1_score(y_test, preds):.4f}')\n"
    )


def test_verify_rejects_print_hi():
    res = tool_verify_fixed_code("print('hi')")
    assert res["fix_verified"] is False


def test_verify_rejects_metrics_without_ml_split():
    res = tool_verify_fixed_code("print('Test Accuracy: 0.9900')")
    assert res["fix_verified"] is False


def test_verify_rejects_unchanged_duplicate_bug():
    buggy = _make_duplicate_bug_script()
    csv_results = [
        {
            "findings": [
                {
                    "issue_type": "duplicate_rows_in_dataset",
                    "confidence": "Confirmed",
                    "location": "data.csv",
                }
            ]
        }
    ]
    res = tool_verify_fixed_code(
        buggy,
        original_code=buggy,
        original_csv_results=csv_results,
    )
    assert res["fix_verified"] is False


def test_verify_rejects_unassigned_drop_duplicates():
    orig = _make_duplicate_bug_script()
    fake_fix = _make_duplicate_bug_script("df.drop_duplicates()\n")
    csv_results = [
        {
            "findings": [
                {
                    "issue_type": "duplicate_rows_in_dataset",
                    "confidence": "Confirmed",
                    "location": "data.csv",
                }
            ]
        }
    ]
    res = tool_verify_fixed_code(
        fake_fix,
        original_code=orig,
        original_csv_results=csv_results,
    )
    assert res["fix_verified"] is False


def test_verify_rejects_imbalanced_accuracy_only():
    script = (
        "import pandas as pd\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "rows = [{'f1': i, 'target': 0} for i in range(48)]\n"
        "rows += [{'f1': i + 50, 'target': 1} for i in range(12)]\n"
        "df = pd.DataFrame(rows)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(df[['f1']], df['target'], test_size=0.25, random_state=42)\n"
        "preds = LogisticRegression().fit(X_tr, y_tr).predict(X_te)\n"
        "print(f'Test Accuracy: {accuracy_score(y_te, preds):.4f}')\n"
    )
    csv_results = [
        {
            "findings": [
                {
                    "issue_type": "imbalanced_target",
                    "confidence": "Confirmed",
                    "location": "target",
                }
            ]
        }
    ]
    res = tool_verify_fixed_code(
        script,
        original_code=script + "# original\n",
        original_csv_results=csv_results,
    )
    assert res["fix_verified"] is False


def test_verify_rejects_suspected_column_still_in_features():
    orig = (
        "import pandas as pd\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "rows = [{'f1': i, 'leak_col': i % 2, 'target': i % 2} for i in range(40)]\n"
        "df = pd.DataFrame(rows)\n"
        "X = df[['f1', 'leak_col']]\n"
        "y = df['target']\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)\n"
        "preds = LogisticRegression().fit(X_tr, y_tr).predict(X_te)\n"
        "print(f'Test Accuracy: {accuracy_score(y_te, preds):.4f}')\n"
    )
    tweaked = orig + "# comment only, leak_col still used\n"
    csv_results = [
        {
            "findings": [
                {
                    "issue_type": "suspected_target_leakage_column",
                    "confidence": "Suspected",
                    "column": "leak_col",
                    "location": "leak_col",
                }
            ]
        }
    ]
    res = tool_verify_fixed_code(
        tweaked,
        original_code=orig,
        original_csv_results=csv_results,
    )
    assert res["fix_verified"] is False


def test_verify_accepts_properly_fixed_combo_script():
    orig = (
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "rows = [{'f1': i, 'leak_col': 0, 'target': 0} for i in range(48)]\n"
        "rows += [{'f1': i + 50, 'leak_col': 1, 'target': 1} for i in range(12)]\n"
        "rows += rows[:10]\n"
        "df = pd.DataFrame(rows)\n"
        "X = StandardScaler().fit_transform(df[['f1', 'leak_col']])\n"
        "y = df['target']\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)\n"
        "preds = LogisticRegression().fit(X_tr, y_tr).predict(X_te)\n"
        "print(f'Test Accuracy: {accuracy_score(y_te, preds):.4f}')\n"
    )
    fixed = (
        "import pandas as pd\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score, f1_score, roc_auc_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "rows = [{'f1': i, 'leak_col': 0, 'target': 0} for i in range(48)]\n"
        "rows += [{'f1': i + 50, 'leak_col': 1, 'target': 1} for i in range(12)]\n"
        "rows += rows[:10]\n"
        "df = pd.DataFrame(rows).drop_duplicates()\n"
        "if 'leak_col' in df.columns:\n"
        "    df = df.drop(columns=['leak_col'])\n"
        "X = df[['f1']]\n"
        "y = df['target']\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)\n"
        "pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression())])\n"
        "pipe.fit(X_tr, y_tr)\n"
        "preds = pipe.predict(X_te)\n"
        "probs = pipe.predict_proba(X_te)[:, 1]\n"
        "print(f'Accuracy Score: {accuracy_score(y_te, preds):.4f}')\n"
        "print(f'F1 Score: {f1_score(y_te, preds):.4f}')\n"
        "print(f'ROC AUC Score: {roc_auc_score(y_te, probs):.4f}')\n"
    )
    csv_results = [
        {
            "findings": [
                {"issue_type": "duplicate_rows_in_dataset", "confidence": "Confirmed", "location": "data.csv"},
                {"issue_type": "imbalanced_target", "confidence": "Confirmed", "location": "target"},
                {
                    "issue_type": "suspected_target_leakage_column",
                    "confidence": "Suspected",
                    "column": "leak_col",
                    "location": "leak_col",
                },
            ]
        }
    ]
    res = tool_verify_fixed_code(
        fixed,
        original_code=orig,
        original_csv_results=csv_results,
    )
    assert res["fix_verified"] is True

# --- 6. Verdict & ML Domain Logic Tests (Fix 3) ---
def test_verdict_imbalance_accuracy_only_is_evaluation_warning():
    ast_res = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["accuracy_score"],
        "findings": [],
    }
    csv_res = [
        {
            "findings": [
                {"issue_type": "imbalanced_target", "confidence": "Confirmed"}
            ]
        }
    ]
    assert derive_verdict(ast_res, csv_res) == "Evaluation Warning"


def test_verdict_imbalance_ignored_when_f1_also_used():
    ast_res = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["accuracy_score", "f1_score"],
        "findings": [],
    }
    csv_res = [
        {
            "findings": [
                {"issue_type": "imbalanced_target", "confidence": "Confirmed"}
            ]
        }
    ]
    assert derive_verdict(ast_res, csv_res) == "Clean"


def test_verdict_imbalance_ignored_when_only_non_accuracy_metric_used():
    ast_res = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["f1_score", "roc_auc_score"],
        "findings": [],
    }
    csv_res = [
        {
            "findings": [
                {"issue_type": "imbalanced_target", "confidence": "Confirmed"}
            ]
        }
    ]
    assert derive_verdict(ast_res, csv_res) == "Clean"


def test_verdict_imbalance_ignored_when_no_metrics_used():
    ast_res = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": [],
        "findings": [],
    }
    csv_res = [
        {
            "findings": [
                {"issue_type": "imbalanced_target", "confidence": "Confirmed"}
            ]
        }
    ]
    assert derive_verdict(ast_res, csv_res) == "Clean"


def test_verdict_confirmed_leakage_and_suspected_override_evaluation_warning():
    imbalanced_csv = [
        {
            "findings": [
                {"issue_type": "imbalanced_target", "confidence": "Confirmed"}
            ]
        }
    ]
    leak_ast = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["accuracy_score"],
        "findings": [{"issue_type": "preprocessing_before_split"}],
    }
    assert derive_verdict(leak_ast, imbalanced_csv) == "Confirmed Leakage"

    suspected_csv = [
        {
            "findings": [
                {"issue_type": "imbalanced_target", "confidence": "Confirmed"},
                {
                    "issue_type": "suspected_target_leakage_column",
                    "confidence": "Suspected",
                },
            ]
        }
    ]
    clean_ast = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["accuracy_score"],
        "findings": [],
    }
    assert derive_verdict(clean_ast, suspected_csv) == "Suspected"


def test_verdict_duplicates_ignored_when_deduplicated_before_split():
    ast_res = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["accuracy_score"],
        "deduplicated_before_split": True,
        "findings": [],
    }
    csv_res = [
        {
            "findings": [
                {"issue_type": "duplicate_rows_in_dataset", "confidence": "Confirmed"}
            ]
        }
    ]
    assert derive_verdict(ast_res, csv_res) == "Clean"


def test_verdict_duplicates_still_confirmed_when_not_deduplicated():
    ast_res = {
        "train_test_split_line": 10,
        "csv_files_referenced": ["a.csv"],
        "metrics_used": ["accuracy_score"],
        "deduplicated_before_split": False,
        "findings": [],
    }
    csv_res = [
        {
            "findings": [
                {"issue_type": "duplicate_rows_in_dataset", "confidence": "Confirmed"}
            ]
        }
    ]
    assert derive_verdict(ast_res, csv_res) == "Confirmed Leakage"


def test_ast_detects_assigned_and_inplace_drop_duplicates_before_split(tmp_path):
    cases = [
        (
            "assigned.py",
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "df = pd.read_csv('data.csv')\n"
            "df = df.drop_duplicates()\n"
            "train_test_split(df, test_size=0.2)\n",
            True,
        ),
        (
            "inplace.py",
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "df = pd.read_csv('data.csv')\n"
            "df.drop_duplicates(inplace=True)\n"
            "train_test_split(df, test_size=0.2)\n",
            True,
        ),
        (
            "chained.py",
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "df = pd.read_csv('data.csv').drop_duplicates()\n"
            "train_test_split(df, test_size=0.2)\n",
            True,
        ),
        (
            "unassigned.py",
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "df = pd.read_csv('data.csv')\n"
            "df.drop_duplicates()\n"
            "train_test_split(df, test_size=0.2)\n",
            False,
        ),
        (
            "after_split.py",
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "df = pd.read_csv('data.csv')\n"
            "train_test_split(df, test_size=0.2)\n"
            "df = df.drop_duplicates()\n",
            False,
        ),
    ]
    for name, code, expected in cases:
        script = tmp_path / name
        script.write_text(code, encoding="utf-8")
        res = scan_script(str(script))
        assert res["deduplicated_before_split"] is expected, name