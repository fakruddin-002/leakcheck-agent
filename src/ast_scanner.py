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
    "SMOTE",
}

FIT_METHODS = {"fit", "fit_transform", "fit_resample"}


def get_call_name(call_node: ast.Call) -> str:
    """Return the simple name of a function or method call."""
    if isinstance(call_node.func, ast.Name):
        return call_node.func.id
    if isinstance(call_node.func, ast.Attribute):
        return call_node.func.attr
    return ""


def scan_script(file_path: str) -> dict:
    """Scan a Python ML script for preprocessing fitted before train_test_split."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    split_lines: list[int] = []
    preprocessor_vars: dict[str, str] = {}

    # Pass 1: Find train_test_split lines and variables holding preprocessors
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and get_call_name(node) == "train_test_split":
            split_lines.append(node.lineno)

        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            called_class = get_call_name(node.value)
            if called_class in PREPROCESSOR_CLASSES:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        preprocessor_vars[target.id] = called_class

    first_split_line = min(split_lines) if split_lines else None
    findings: list[dict] = []

    # Pass 2: Flag any preprocessor .fit* call that runs before train_test_split
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in FIT_METHODS:
            continue

        owner = node.func.value
        class_name = None

        # Example: scaler.fit_transform(X)
        if isinstance(owner, ast.Name) and owner.id in preprocessor_vars:
            class_name = preprocessor_vars[owner.id]
        # Example: StandardScaler().fit_transform(X)
        elif isinstance(owner, ast.Call) and get_call_name(owner) in PREPROCESSOR_CLASSES:
            class_name = get_call_name(owner)

        if class_name and first_split_line is not None and node.lineno < first_split_line:
            findings.append(
                {
                    "issue_type": "preprocessing_before_split",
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

    findings.sort(key=lambda item: item["line"])

    return {
        "file": str(path),
        "train_test_split_line": first_split_line,
        "leakage_found": len(findings) > 0,
        "findings": findings,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/ast_scanner.py <path_to_script.py>")
        sys.exit(1)

    report = scan_script(sys.argv[1])
    print(json.dumps(report, indent=2))