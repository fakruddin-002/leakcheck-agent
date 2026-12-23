import ast
import json
import sys
from pathlib import Path

PREPROCESSOR_CLASSES = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "SimpleImputer",
    "OneHotEncoder",
    "TfidfVectorizer",
    "CountVectorizer",
    "PCA",
}

RESAMPLER_CLASSES = {
    "SMOTE",
    "BorderlineSMOTE",
    "ADASYN",
    "RandomOverSampler",
    "RandomUnderSampler",
    "SMOTETomek",
}

METRIC_FUNCTIONS = {
    "accuracy_score",
    "balanced_accuracy_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "average_precision_score",
    "classification_report",
}

FIT_METHODS = {"fit", "fit_transform", "fit_resample"}


def get_call_name(call_node: ast.Call) -> str:
    """Return the simple name of a function or method call."""
    if isinstance(call_node.func, ast.Name):
        return call_node.func.id
    if isinstance(call_node.func, ast.Attribute):
        return call_node.func.attr
    return ""


def _is_inplace_true(call_node: ast.Call) -> bool:
    """Return True if a call passes inplace=True explicitly."""
    return any(
        kw.arg == "inplace"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in call_node.keywords
    )


def has_pre_split_dedup(tree: ast.AST, first_split_line: int | None) -> bool:
    """Detect effective drop_duplicates() (assigned/chained or inplace=True) before split."""
    if first_split_line is None:
        return False

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", None)
        if lineno is None or lineno >= first_split_line:
            continue

        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for sub in ast.walk(node.value):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "drop_duplicates"
                    and not _is_inplace_true(sub)
                ):
                    return True
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "drop_duplicates"
            and _is_inplace_true(node.value)
        ):
            return True

    return False


def scan_script(file_path: str) -> dict:
    """Scan a Python ML script for code-level leakage and evaluation issues."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    split_lines: list[int] = []
    tracked_vars: dict[str, str] = {}
    metrics_used: set[str] = set()
    csv_files: list[str] = []

    all_transformers = PREPROCESSOR_CLASSES | RESAMPLER_CLASSES

    # Pass 1: Collect split lines, transformer variables, metrics, and CSV paths
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_name = get_call_name(node)

            if call_name == "train_test_split":
                split_lines.append(node.lineno)

            if call_name in METRIC_FUNCTIONS:
                metrics_used.add(call_name)

            if call_name == "read_csv":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    csv_files.append(node.args[0].value)
                else:
                    for kw in node.keywords:
                        if (
                            kw.arg == "filepath_or_buffer"
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                        ):
                            csv_files.append(kw.value.value)

        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            called_class = get_call_name(node.value)
            if called_class in all_transformers:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        tracked_vars[target.id] = called_class

    first_split_line = min(split_lines) if split_lines else None
    deduplicated_before_split = has_pre_split_dedup(tree, first_split_line)
    findings: list[dict] = []

    # Pass 2: Detect pre-split fitting and fitting directly on test variables
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in FIT_METHODS:
            continue

        owner = node.func.value
        class_name = None

        if isinstance(owner, ast.Name) and owner.id in tracked_vars:
            class_name = tracked_vars[owner.id]
        elif isinstance(owner, ast.Call) and get_call_name(owner) in all_transformers:
            class_name = get_call_name(owner)

        if not class_name:
            continue

        # Check A: Resampler (SMOTE) or preprocessor fitted before train_test_split
        if first_split_line is not None and node.lineno < first_split_line:
            issue_type = (
                "smote_before_split"
                if class_name in RESAMPLER_CLASSES
                else "preprocessing_before_split"
            )
            findings.append(
                {
                    "issue_type": issue_type,
                    "tool": class_name,
                    "method": node.func.attr,
                    "line": node.lineno,
                    "split_line": first_split_line,
                    "evidence": (
                        f"{class_name}.{node.func.attr}() is called on line {node.lineno}, "
                        f"before train_test_split() on line {first_split_line}."
                    ),
                }
            )

        # Check B: Calling .fit() or .fit_transform() directly on a test variable
        if node.args and isinstance(node.args[0], ast.Name):
            arg_name = node.args[0].id
            if "test" in arg_name.lower():
                findings.append(
                    {
                        "issue_type": "fit_on_test_data",
                        "tool": class_name,
                        "method": node.func.attr,
                        "line": node.lineno,
                        "split_line": first_split_line,
                        "evidence": (
                            f"{class_name}.{node.func.attr}({arg_name}) is called on line "
                            f"{node.lineno}; preprocessors must only call .transform() on test data."
                        ),
                    }
                )

    findings.sort(key=lambda item: item["line"])

    return {
        "file": str(path),
        "train_test_split_line": first_split_line,
        "deduplicated_before_split": deduplicated_before_split,
        "metrics_used": sorted(metrics_used),
        "csv_files_referenced": csv_files,
        "leakage_found": len(findings) > 0,
        "findings": findings,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/ast_scanner.py <path_to_script.py>")
        sys.exit(1)

    report = scan_script(sys.argv[1])
    print(json.dumps(report, indent=2))